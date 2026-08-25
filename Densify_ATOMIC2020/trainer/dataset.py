from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from config import DEFAULT_LABELS

ATOMIC2020_EDGE_COUNTS: dict[str, int] = {
    "ObjectUse": 165590,
    "AtLocation": 20221,
    "MadeUpOf": 3345,
    "HasProperty": 5617,
    "CapableOf": 7968,
    "Desires": 2737,
    "NotDesires": 2838,
    "IsAfter": 22453,
    "HasSubEvent": 12845,
    "IsBefore": 23208,
    "HinderedBy": 106658,
    "Causes": 376,
    "xReason": 334,
    "isFilledBy": 33266,
    "xNeed": 128955,
    "xAttr": 148194,
    "xEffect": 115124,
    "xReact": 81397,
    "xWant": 135360,
    "xIntent": 72677,
    "oEffect": 80166,
    "oReact": 67236,
    "oWant": 94548,
}

def parse_label_list(value: str | Iterable[str] | None) -> list[str]:
    """Parse comma/pipe separated labels while preserving order."""
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = value.replace("|", ",").split(",")
    else:
        raw_items = list(value)

    seen: set[str] = set()
    labels: list[str] = []
    for item in raw_items:
        label = str(item).strip()
        if label and label not in seen:
            seen.add(label)
            labels.append(label)
    return labels

def load_label_map(path: str | Path | None = None) -> dict[str, int]:
    if path and Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "label_to_id" in data:
            data = data["label_to_id"]
        return {str(k): int(v) for k, v in data.items()}
    return {label: i for i, label in enumerate(DEFAULT_LABELS)}

def filter_and_reindex_label_map(label_to_id: Mapping[str, int], exclude_labels: Iterable[str] | None = None) -> dict[str, int]:
    """Remove isolated labels, then reindex labels to contiguous ids."""
    exclude = set(parse_label_list(exclude_labels))
    ordered = [label for label, _ in sorted(label_to_id.items(), key=lambda kv: int(kv[1])) if label not in exclude]
    return {label: i for i, label in enumerate(ordered)}

def save_label_map(label_to_id: dict[str, int], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    id_to_label = {str(v): k for k, v in label_to_id.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"label_to_id": label_to_id, "id_to_label": id_to_label}, f, ensure_ascii=False, indent=2)

def _remove_excluded_from_pipe_labels(raw: object, exclude: set[str]) -> str:
    if raw is None or pd.isna(raw):
        return ""
    kept = []
    for item in str(raw).split("|"):
        label = item.strip()
        if label and label not in exclude:
            kept.append(label)
    return "|".join(kept)

def _cap_sample_dataframe(
    df: pd.DataFrame,
    *,
    label_col: str,
    no_link_label: str,
    relation_cap: int | None,
    no_link_to_positive_ratio: float | None,
    seed: int,
    relation_floor: int | None = None,
) -> pd.DataFrame:
    """Downsample frequent labels without replacement; optionally floor rare labels.

    Positive relations are capped independently. Rare relations below the cap are kept.
    relation_floor (v3): positive relations with fewer rows than the floor are UPSAMPLED
    with replacement to the floor, so every epoch (and, with shuffling, most batches)
    sees enough same-class examples — the PK-sampler requirement of SupCon.
    NoLink is sampled after positives, using a ratio relative to sampled positive rows.
    """
    if relation_cap is None or relation_cap <= 0:
        relation_cap = None
    if relation_floor is None or relation_floor <= 0:
        relation_floor = None

    parts: list[pd.DataFrame] = []
    positive_total = 0

    for label, group in df.groupby(label_col, sort=False):
        if label == no_link_label:
            continue
        if relation_cap is not None and len(group) > relation_cap:
            sampled = group.sample(n=int(relation_cap), random_state=seed)
        elif relation_floor is not None and 0 < len(group) < relation_floor:
            extra = group.sample(n=int(relation_floor) - len(group), replace=True, random_state=seed)
            sampled = pd.concat([group, extra], axis=0)
        else:
            sampled = group
        parts.append(sampled)
        positive_total += len(sampled)

    no_link_group = df[df[label_col] == no_link_label]
    if len(no_link_group) > 0:
        if no_link_to_positive_ratio is None or no_link_to_positive_ratio <= 0 or positive_total <= 0:
            no_link_n = len(no_link_group)
        else:
            no_link_n = min(len(no_link_group), int(round(positive_total * float(no_link_to_positive_ratio))))
        parts.append(no_link_group.sample(n=no_link_n, random_state=seed) if no_link_n < len(no_link_group) else no_link_group)

    if not parts:
        return df.iloc[0:0].copy()
    out = pd.concat(parts, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out

class PairScoringDataset(Dataset):
    """Dataset for unified pair-based relation scoring.

    Expected columns from data/predictor/*.csv:
        head, tail, label

    Optional columns:
        labels: pipe-separated multi-label annotations for the same (head, tail)
        negative_type, source_relation, source_row_id

    Training target:
        - CE: one label id.
        - BCE: a multi-hot vector over the active label map. If `labels` exists and
          `use_multilabel=True`, excluded labels are removed before target creation.
    """

    def __init__(
        self,
        csv_file: str | Path,
        label_to_id: dict[str, int],
        subset_ratio: float = 1.0,
        seed: int = 42,
        use_multilabel: bool = True,
        exclude_labels: Iterable[str] | str | None = None,
        relation_cap: int | None = None,
        relation_floor: int | None = None,
        no_link_to_positive_ratio: float | None = None,
        no_link_label: str = "NoLink",
        graph_context: bool = False,
        external_profiles: tuple | None = None,
    ):
        self.csv_file = str(csv_file)
        self.label_to_id = dict(label_to_id)
        self.id_to_label = {v: k for k, v in self.label_to_id.items()}
        self.num_labels = len(self.label_to_id)
        self.use_multilabel = use_multilabel
        self.exclude_labels = parse_label_list(exclude_labels)
        self.no_link_label = str(no_link_label)
        self.relation_cap = relation_cap
        self.relation_floor = relation_floor
        self.no_link_to_positive_ratio = no_link_to_positive_ratio

        df = pd.read_csv(csv_file)
        required = {"head", "tail", "label"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{csv_file} missing required columns: {sorted(missing)}. Found: {list(df.columns)}")

        self.raw_rows = int(len(df))
        self.raw_label_counts = Counter(df["label"].fillna("").astype(str).str.strip().tolist())

        df = df.copy()
        df["head"] = df["head"].fillna("").astype(str).str.strip()
        df["tail"] = df["tail"].fillna("").astype(str).str.strip()
        df["label"] = df["label"].fillna("").astype(str).str.strip()
        df = df[(df["head"] != "") & (df["tail"] != "") & (df["label"] != "")].copy()

        exclude = set(self.exclude_labels)
        if exclude:
            df = df[~df["label"].isin(exclude)].copy()
            if "labels" in df.columns:
                df["labels"] = df["labels"].apply(lambda x: _remove_excluded_from_pipe_labels(x, exclude))

        self.rows_after_exclusion = int(len(df))
        self.label_counts_after_exclusion = Counter(df["label"].tolist())

        unknown = sorted(set(df["label"]) - set(self.label_to_id))
        if unknown:
            raise ValueError(f"Unknown labels in {csv_file}: {unknown}")

        if relation_cap is not None or no_link_to_positive_ratio is not None or relation_floor is not None:
            df = _cap_sample_dataframe(
                df,
                label_col="label",
                no_link_label=self.no_link_label,
                relation_cap=relation_cap,
                no_link_to_positive_ratio=no_link_to_positive_ratio,
                seed=seed,
                relation_floor=relation_floor,
            )

        self.rows_after_cap_sampling = int(len(df))
        self.label_counts_after_cap_sampling = Counter(df["label"].tolist())

        if subset_ratio < 1.0:
            df = df.sample(frac=float(subset_ratio), random_state=seed).reset_index(drop=True)

        self.df = df.reset_index(drop=True)
        self.heads = self.df["head"].tolist()
        self.tails = self.df["tail"].tolist()
        self.labels = self.df["label"].tolist()
        self.label_ids = [self.label_to_id[x] for x in self.labels]

        has_labels_col = "labels" in self.df.columns
        self.multi_label_ids: list[list[int]] = []
        for _, row in self.df.iterrows():
            ids = {self.label_to_id[str(row["label"]).strip()]}
            if use_multilabel and has_labels_col and pd.notna(row.get("labels")):
                raw = str(row.get("labels", "")).strip()
                if raw:
                    for item in raw.split("|"):
                        item = item.strip()
                        if item:
                            if item not in self.label_to_id:
                                raise ValueError(f"Unknown label in labels column after filtering: {item}")
                            ids.add(self.label_to_id[item])
            self.multi_label_ids.append(sorted(ids))

        self.graph_context = bool(graph_context)
        self.leave_one_out = bool(graph_context) and (external_profiles is None)
        if self.graph_context:
            self._build_graph_profiles(external_profiles)

    def _build_graph_profiles(self, external_profiles):
        """head/tail -> relation-count vector (over the positive graph). Order = sorted
        relation label ids (matches model.relation_label_ids)."""
        import numpy as np
        self.no_link_id = self.label_to_id.get(self.no_link_label, 0)
        rel_ids_sorted = sorted(lid for lid in self.label_to_id.values() if lid != self.no_link_id)
        self.rel_id_to_col = {int(r): i for i, r in enumerate(rel_ids_sorted)}
        self.num_rel = len(rel_ids_sorted)
        if external_profiles is not None:
            self.head_profile, self.tail_profile = external_profiles
            return
        head_profile: dict[str, np.ndarray] = {}
        tail_profile: dict[str, np.ndarray] = {}
        for h, t, ids in zip(self.heads, self.tails, self.multi_label_ids):
            for lid in ids:
                if int(lid) == int(self.no_link_id):
                    continue
                col = self.rel_id_to_col[int(lid)]
                if h not in head_profile:
                    head_profile[h] = np.zeros(self.num_rel, dtype=np.float32)
                if t not in tail_profile:
                    tail_profile[t] = np.zeros(self.num_rel, dtype=np.float32)
                head_profile[h][col] += 1.0
                tail_profile[t][col] += 1.0
        self.head_profile, self.tail_profile = head_profile, tail_profile

    def export_profiles(self):
        return (self.head_profile, self.tail_profile)

    def _profile_vector(self, idx):
        import numpy as np
        h, t = self.heads[idx], self.tails[idx]
        hp = self.head_profile.get(h)
        tp = self.tail_profile.get(t)
        hp = np.zeros(self.num_rel, dtype=np.float32) if hp is None else hp.copy()
        tp = np.zeros(self.num_rel, dtype=np.float32) if tp is None else tp.copy()
        if self.leave_one_out:
            for lid in self.multi_label_ids[idx]:
                if int(lid) == int(self.no_link_id):
                    continue
                col = self.rel_id_to_col[int(lid)]
                hp[col] = max(hp[col] - 1.0, 0.0)
                tp[col] = max(tp[col] - 1.0, 0.0)
        return np.concatenate([np.log1p(hp), np.log1p(tp)])

    def __len__(self):
        return len(self.heads)

    def __getitem__(self, idx: int):
        target = torch.zeros(self.num_labels, dtype=torch.float)
        target[self.multi_label_ids[idx]] = 1.0
        item = {
            "head": self.heads[idx],
            "tail": self.tails[idx],
            "label_id": torch.tensor(self.label_ids[idx], dtype=torch.long),
            "target": target,
        }
        if getattr(self, "graph_context", False):
            item["graph_profile"] = torch.from_numpy(self._profile_vector(idx)).float()
        return item

    def label_counts(self) -> Counter:
        return Counter(self.label_ids)

    def positive_counts_for_bce(self) -> torch.Tensor:
        counts = torch.zeros(self.num_labels, dtype=torch.float)
        for ids in self.multi_label_ids:
            for label_id in ids:
                counts[label_id] += 1
        return counts

    def sampling_report(self) -> dict[str, object]:
        return {
            "raw_rows": int(self.raw_rows),
            "rows_after_exclusion": int(self.rows_after_exclusion),
            "rows_after_cap_sampling": int(self.rows_after_cap_sampling),
            "final_rows": int(len(self)),
            "excluded_labels": list(self.exclude_labels),
            "relation_cap": self.relation_cap,
            "no_link_to_positive_ratio": self.no_link_to_positive_ratio,
        }

def build_pair_collate_fn(tokenizer, max_length: int):
    def collate(batch):
        heads = [x["head"] for x in batch]
        tails = [x["tail"] for x in batch]
        enc = tokenizer(
            heads,
            tails,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        out = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label_id": torch.stack([x["label_id"] for x in batch]),
            "target": torch.stack([x["target"] for x in batch]),
        }
        if "graph_profile" in batch[0]:
            out["graph_profile"] = torch.stack([x["graph_profile"] for x in batch])
        return out
    return collate

def build_balanced_sampler(dataset: PairScoringDataset, num_samples: int | None = None):
    counts = dataset.label_counts()
    weights = []
    for label_id in dataset.label_ids:
        weights.append(1.0 / max(counts[label_id], 1))
    weights = torch.DoubleTensor(weights)
    if num_samples is None:
        num_samples = len(weights)
    return WeightedRandomSampler(weights, num_samples=int(num_samples), replacement=True)

def compute_bce_pos_weight(dataset: PairScoringDataset, max_pos_weight: float = 20.0) -> torch.Tensor:
    """Legacy inverse-frequency BCE pos_weight, capped."""
    positives = dataset.positive_counts_for_bce()
    total = float(len(dataset))
    negatives = torch.clamp(torch.tensor(total) - positives, min=1.0)
    positives = torch.clamp(positives, min=1.0)
    pos_weight = negatives / positives
    return torch.clamp(pos_weight, min=1.0, max=float(max_pos_weight))

def compute_relation_aware_pos_weight(
    dataset: PairScoringDataset,
    label_to_id: Mapping[str, int],
    *,
    no_link_label: str = "NoLink",
    atomic_edge_counts: Mapping[str, int] | None = None,
    base_pos_weight: float = 3.0,
    alpha: float = 0.35,
    min_weight: float = 1.5,
    max_weight: float = 8.0,
) -> torch.Tensor:
    """Conservative relation-aware BCE pos_weight for precision-oriented KGC.

    support_r = sqrt(train_count_r * atomic_edge_count_r) when ATOMIC counts are known;
    raw_r = (median_support / support_r) ** alpha;
    final weights are mean-normalized then clipped.

    This avoids the failure mode of pure inverse frequency where rare relations receive
    extreme weights and cause false positives.
    """
    atomic_edge_counts = atomic_edge_counts or ATOMIC2020_EDGE_COUNTS
    id_to_label = {int(v): str(k) for k, v in label_to_id.items()}
    positive_counts = dataset.positive_counts_for_bce()

    positive_labels = [label for label, _ in sorted(label_to_id.items(), key=lambda kv: int(kv[1])) if label != no_link_label]
    if not positive_labels:
        return torch.ones(len(label_to_id), dtype=torch.float)

    supports: dict[str, float] = {}
    for label in positive_labels:
        label_id = int(label_to_id[label])
        train_n = max(1.0, float(positive_counts[label_id].item()))
        if label in atomic_edge_counts:
            support = math.sqrt(train_n * max(1.0, float(atomic_edge_counts[label])))
        else:
            support = train_n
        supports[label] = support

    median_support = statistics.median(supports.values())
    raw = {label: (median_support / supports[label]) ** float(alpha) for label in positive_labels}
    mean_raw = sum(raw.values()) / max(len(raw), 1)

    weights = torch.ones(len(label_to_id), dtype=torch.float)
    for label in positive_labels:
        label_id = int(label_to_id[label])
        value = float(base_pos_weight) * raw[label] / max(mean_raw, 1e-12)
        value = max(float(min_weight), min(float(max_weight), value))
        weights[label_id] = value

    if no_link_label in label_to_id:
        weights[int(label_to_id[no_link_label])] = 1.0
    return weights

def compute_open_set_relation_class_weight(
    dataset: PairScoringDataset,
    label_to_id: Mapping[str, int],
    *,
    no_link_label: str = "NoLink",
    atomic_edge_counts: Mapping[str, int] | None = None,
    base_pos_weight: float = 3.0,
    alpha: float = 0.35,
    min_weight: float = 1.0,
    max_weight: float = 6.0,
) -> torch.Tensor:
    """Return CE class weights for open-set positive relation logits only.

    The output length is number_of_positive_relations, in the same order as active
    label ids excluding NoLink. This reuses the conservative relation-aware weighting
    idea, but does not treat NoLink as a class.
    """
    full_weights = compute_relation_aware_pos_weight(
        dataset,
        label_to_id,
        no_link_label=no_link_label,
        atomic_edge_counts=atomic_edge_counts,
        base_pos_weight=base_pos_weight,
        alpha=alpha,
        min_weight=min_weight,
        max_weight=max_weight,
    )
    relation_label_ids = [
        int(label_id)
        for label, label_id in sorted(label_to_id.items(), key=lambda kv: int(kv[1]))
        if label != no_link_label
    ]
    if not relation_label_ids:
        return torch.ones(0, dtype=torch.float)
    return full_weights[torch.tensor(relation_label_ids, dtype=torch.long)].float()

