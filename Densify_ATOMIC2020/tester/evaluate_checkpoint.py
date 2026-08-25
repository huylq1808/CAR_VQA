from __future__ import annotations
import argparse
import csv
import inspect
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

try:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except Exception as exc:
    raise RuntimeError(
        "This evaluator requires scikit-learn. Install with: pip install scikit-learn"
    ) from exc

try:
    import matplotlib.pyplot as plt
except Exception as exc:
    raise RuntimeError(
        "This evaluator requires matplotlib. Install with: pip install matplotlib"
    ) from exc

def parse_label_list(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = value.replace("|", ",").split(",")
    else:
        raw_items = list(value)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        label = str(item).strip()
        if label and label not in seen:
            out.append(label)
            seen.add(label)
    return out

def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def json_float(x: Any) -> Any:
    """Convert numpy/torch scalar values into JSON-safe Python values."""
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, torch.Tensor):
        if x.numel() == 1:
            return x.item()
        return x.detach().cpu().tolist()
    if isinstance(x, dict):
        return {str(k): json_float(v) for k, v in x.items()}
    if isinstance(x, list):
        return [json_float(v) for v in x]
    if isinstance(x, tuple):
        return [json_float(v) for v in x]
    return x

def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))

def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)

def add_project_to_path(project_root: str | Path | None) -> Path:
    if project_root is None:
        project_root = Path(__file__).resolve().parents[1]
    project_root = Path(project_root).resolve()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    return project_root

def load_training_config(checkpoint_dir: Path, override_test_file: str | None = None) -> SimpleNamespace:
    cfg_path = checkpoint_dir / "training_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Cannot find training_config.json in {checkpoint_dir}")
    cfg_dict = read_json(cfg_path)
    if override_test_file is not None:
        cfg_dict["test_file"] = override_test_file
    defaults = {
        "model_name": None,
        "model_size": "base",
        "max_length": 128,
        "pooling": "cls",
        "dropout": 0.1,
        "scoring_dim": None,
        "normalize_pair_embedding": False,
        "trust_remote_code": False,
        "gradient_checkpointing": False,
        "loss_type": "bce",
        "label_smoothing": 0.0,
        "no_link_label": "NoLink",
        "seed": 42,
        "val_batch_size": 256,
        "num_workers": 4,
        "exclude_labels": "",
        "val_file": None,
        "test_file": None,
    }
    for key, value in defaults.items():
        cfg_dict.setdefault(key, value)
    if cfg_dict.get("model_name") is None:
        model_size = cfg_dict.get("model_size", "base")
        cfg_dict["model_name"] = {
            "base": "answerdotai/ModernBERT-base",
            "large": "answerdotai/ModernBERT-large",
        }.get(model_size, "answerdotai/ModernBERT-base")
    return SimpleNamespace(**cfg_dict)

def load_label_map_from_checkpoint(checkpoint_dir: Path) -> tuple[dict[str, int], dict[int, str]]:
    label_map_path = checkpoint_dir / "label_map.json"
    if not label_map_path.exists():
        raise FileNotFoundError(f"Cannot find label_map.json in {checkpoint_dir}")
    data = read_json(label_map_path)
    if "label_to_id" in data:
        label_to_id = {str(k): int(v) for k, v in data["label_to_id"].items()}
    else:
        label_to_id = {str(k): int(v) for k, v in data.items()}
    id_to_label = {int(v): str(k) for k, v in label_to_id.items()}
    expected = list(range(len(label_to_id)))
    observed = sorted(id_to_label)
    if observed != expected:
        raise ValueError(f"label_map ids must be contiguous 0..K-1. Observed: {observed[:10]} ...")
    return label_to_id, id_to_label

def load_pos_weight_if_available(checkpoint_dir: Path, label_to_id: dict[str, int]) -> torch.Tensor | None:
    path = checkpoint_dir / "bce_pos_weight.json"
    if not path.exists():
        return None
    data = read_json(path)
    values = []
    for label, _ in sorted(label_to_id.items(), key=lambda kv: int(kv[1])):
        values.append(float(data.get(label, 1.0)))
    return torch.tensor(values, dtype=torch.float32)

def load_relation_class_weight_if_available(checkpoint_dir: Path, label_to_id: dict[str, int], no_link_label: str) -> torch.Tensor | None:
    """Load open-set CE relation weights if they were saved during training.

    The tensor order must match positive relation labels sorted by active label id,
    excluding NoLink. If the file does not exist, return None so models trained
    without relation weights keep the same architecture state.
    """
    path = checkpoint_dir / "open_set_relation_class_weight.json"
    if not path.exists():
        return None
    data = read_json(path)
    values = []
    for label, _ in sorted(label_to_id.items(), key=lambda kv: int(kv[1])):
        if label == no_link_label:
            continue
        values.append(float(data.get(label, 1.0)))
    if not values:
        return None
    return torch.tensor(values, dtype=torch.float32)

def find_checkpoint(checkpoint_dir: Path, ckpt: str) -> Path:
    if ckpt not in {"auto", "best", "last"}:
        path = Path(ckpt)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
        return path

    if ckpt in {"auto", "best"}:
        best_candidates = sorted(
            checkpoint_dir.glob("best-*.ckpt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if best_candidates:
            return best_candidates[0]
        if ckpt == "best":
            raise FileNotFoundError(f"No best-*.ckpt found in {checkpoint_dir}")

    last_path = checkpoint_dir / "last.ckpt"
    if last_path.exists():
        return last_path

    any_candidates = sorted(
        checkpoint_dir.glob("*.ckpt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if any_candidates:
        return any_candidates[0]
    raise FileNotFoundError(f"No .ckpt file found in {checkpoint_dir}")

def load_state_dict_from_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError(f"Unsupported checkpoint format: {type(ckpt)}")

def build_dataset(
    PairScoringDataset: Any,
    csv_file: str,
    label_to_id: dict[str, int],
    cfg: SimpleNamespace,
    subset_ratio: float,
    seed: int,
) -> Any:
    """Build PairScoringDataset, while remaining compatible with older signatures."""
    sig = inspect.signature(PairScoringDataset.__init__)
    kwargs: dict[str, Any] = {
        "csv_file": csv_file,
        "label_to_id": label_to_id,
        "subset_ratio": subset_ratio,
        "seed": seed,
        "use_multilabel": False,
    }
    optional = {
        "exclude_labels": getattr(cfg, "exclude_labels", ""),
        "relation_cap": None,
        "no_link_to_positive_ratio": None,
        "no_link_label": getattr(cfg, "no_link_label", "NoLink"),
    }
    for key, value in optional.items():
        if key in sig.parameters:
            kwargs[key] = value
    return PairScoringDataset(**kwargs)

@dataclass
class InferenceOutput:
    y_true: np.ndarray
    logits: np.ndarray
    loss: float | None
    dataframe: pd.DataFrame

def run_inference(
    *,
    model: torch.nn.Module,
    dataset: Any,
    tokenizer: Any,
    collate_fn_builder: Any,
    cfg: SimpleNamespace,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    pos_weight: torch.Tensor | None,
    show_progress: bool = True,
) -> InferenceOutput:
    collate_fn = collate_fn_builder(tokenizer, max_length=int(getattr(cfg, "max_length", 128)))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
    )

    model.to(device)
    model.eval()

    all_logits: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    total_loss = 0.0
    total_batches = 0
    total_examples = 0

    iterator = tqdm(loader, desc="Inference", disable=not show_progress)
    with torch.inference_mode():
        for batch in iterator:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            label_id = batch["label_id"].to(device).long()
            target = batch["target"].to(device).float()
            logits = model(input_ids=input_ids, attention_mask=attention_mask)

            if hasattr(model, "_loss"):
                loss = model._loss(logits, target, label_id)
            else:
                loss_type = str(getattr(cfg, "loss_type", "bce")).lower()
                if loss_type == "ce":
                    loss = F.cross_entropy(logits, label_id, reduction="mean")
                else:
                    pw = pos_weight.to(device) if pos_weight is not None else None
                    loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="mean")
            bs = int(label_id.size(0))
            total_loss += float(loss.detach().cpu().item()) * bs
            total_examples += bs
            total_batches += 1

            all_logits.append(logits.detach().cpu())
            all_y.append(label_id.detach().cpu())

    logits_np = torch.cat(all_logits, dim=0).numpy()
    y_np = torch.cat(all_y, dim=0).numpy().astype(int)
    avg_loss = total_loss / max(total_examples, 1)

    if hasattr(dataset, "df"):
        df = dataset.df.reset_index(drop=True).copy()
    else:
        df = pd.DataFrame({"label_id": y_np})
    return InferenceOutput(y_true=y_np, logits=logits_np, loss=avg_loss, dataframe=df)

def prf_dict(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int], average: str) -> dict[str, float]:
    p, r, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=average,
        zero_division=0,
    )
    out = {"precision": float(p), "recall": float(r), "f1": float(f1)}
    if support is not None and not isinstance(support, np.ndarray):
        out["support"] = float(support)
    return out

def compute_all_metrics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    logits: np.ndarray,
    id_to_label: dict[int, str],
    no_link_label: str,
    loss: float | None = None,
    is_open_set: bool = False,
) -> dict[str, Any]:
    label_ids = sorted(id_to_label)
    label_names = [id_to_label[i] for i in label_ids]
    no_link_id = next((i for i, x in id_to_label.items() if x == no_link_label), 0)
    positive_ids = [i for i in label_ids if i != no_link_id]

    metrics: dict[str, Any] = {
        "num_examples": int(len(y_true)),
        "num_labels": int(len(label_ids)),
        "no_link_label": no_link_label,
        "no_link_id": int(no_link_id),
        "is_open_set": bool(is_open_set),
        "open_set_note": ("NoLink is an artificial reject label, not a learned relation prototype." if is_open_set else None),
        "loss": None if loss is None else float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "all_labels": {
            "micro": prf_dict(y_true, y_pred, label_ids, "micro"),
            "macro": prf_dict(y_true, y_pred, label_ids, "macro"),
            "weighted": prf_dict(y_true, y_pred, label_ids, "weighted"),
        },
    }

    metrics["positive_relations_all_samples"] = {
        "micro": prf_dict(y_true, y_pred, positive_ids, "micro"),
        "macro": prf_dict(y_true, y_pred, positive_ids, "macro"),
        "weighted": prf_dict(y_true, y_pred, positive_ids, "weighted"),
    }

    pos_mask = y_true != no_link_id
    if pos_mask.any():
        metrics["positive_target_subset"] = {
            "num_examples": int(pos_mask.sum()),
            "accuracy": float(accuracy_score(y_true[pos_mask], y_pred[pos_mask])),
            "micro": prf_dict(y_true[pos_mask], y_pred[pos_mask], positive_ids, "micro"),
            "macro": prf_dict(y_true[pos_mask], y_pred[pos_mask], positive_ids, "macro"),
            "weighted": prf_dict(y_true[pos_mask], y_pred[pos_mask], positive_ids, "weighted"),
        }
    else:
        metrics["positive_target_subset"] = {"num_examples": 0}

    link_true = (y_true != no_link_id).astype(int)
    link_pred = (y_pred != no_link_id).astype(int)
    link_p, link_r, link_f1, _ = precision_recall_fscore_support(
        link_true,
        link_pred,
        labels=[0, 1],
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    no_link_p, no_link_r, no_link_f1, _ = precision_recall_fscore_support(
        link_true,
        link_pred,
        labels=[0, 1],
        average="binary",
        pos_label=0,
        zero_division=0,
    )
    metrics["link_detection"] = {
        "accuracy": float(accuracy_score(link_true, link_pred)),
        "link_precision": float(link_p),
        "link_recall": float(link_r),
        "link_f1": float(link_f1),
        "no_link_precision": float(no_link_p),
        "no_link_recall": float(no_link_r),
        "no_link_f1": float(no_link_f1),
    }

    sigmoid_scores = sigmoid_np(logits)
    max_positive_score = sigmoid_scores[:, positive_ids].max(axis=1) if positive_ids else np.zeros(len(y_true))
    no_link_score = sigmoid_scores[:, no_link_id]
    try:
        metrics["link_detection"]["auroc_max_positive_sigmoid"] = float(roc_auc_score(link_true, max_positive_score))
    except Exception:
        metrics["link_detection"]["auroc_max_positive_sigmoid"] = None
    try:
        metrics["link_detection"]["aupr_max_positive_sigmoid"] = float(average_precision_score(link_true, max_positive_score))
    except Exception:
        metrics["link_detection"]["aupr_max_positive_sigmoid"] = None
    if is_open_set:
        metrics["link_detection"]["auroc_inverse_nolink_sigmoid"] = None
        metrics["link_detection"]["auroc_inverse_nolink_sigmoid_note"] = "Skipped for open_set because NoLink is an artificial reject label."
    else:
        try:
            metrics["link_detection"]["auroc_inverse_nolink_sigmoid"] = float(roc_auc_score(link_true, 1.0 - no_link_score))
        except Exception:
            metrics["link_detection"]["auroc_inverse_nolink_sigmoid"] = None

    top_order = np.argsort(-logits, axis=1)
    metrics["topk"] = {}
    for k in [1, 2, 3, 5]:
        kk = min(k, logits.shape[1])
        topk = top_order[:, :kk]
        hit = np.array([y_true[i] in set(topk[i].tolist()) for i in range(len(y_true))])
        metrics["topk"][f"top_{kk}_accuracy_all"] = float(hit.mean())
        if pos_mask.any():
            metrics["topk"][f"top_{kk}_accuracy_positive_targets"] = float(hit[pos_mask].mean())

    if positive_ids:
        relation_logits = logits[:, positive_ids]
        relation_order_local = np.argsort(-relation_logits, axis=1)
        relation_order_global = np.array(positive_ids, dtype=int)[relation_order_local]
        metrics["relation_only_topk"] = {}
        for k in [1, 2, 3, 5]:
            kk = min(k, len(positive_ids))
            topk_rel = relation_order_global[:, :kk]
            hit_rel = np.array([y_true[i] in set(topk_rel[i].tolist()) for i in range(len(y_true))])
            metrics["relation_only_topk"][f"top_{kk}_accuracy_all"] = float(hit_rel.mean())
            if pos_mask.any():
                metrics["relation_only_topk"][f"top_{kk}_accuracy_positive_targets"] = float(hit_rel[pos_mask].mean())

    margin = logits[np.arange(len(y_true)), top_order[:, 0]] - logits[np.arange(len(y_true)), top_order[:, 1]]
    metrics["score_margin"] = {
        "top1_minus_top2_mean": float(np.mean(margin)),
        "top1_minus_top2_median": float(np.median(margin)),
        "top1_minus_top2_p10": float(np.quantile(margin, 0.10)),
        "top1_minus_top2_p90": float(np.quantile(margin, 0.90)),
    }

    if positive_ids:
        max_pos_logit = logits[:, positive_ids].max(axis=1)
        metrics["positive_score_diagnostics"] = {
            "max_positive_logit_mean_all": float(np.mean(max_pos_logit)),
            "max_positive_logit_median_all": float(np.median(max_pos_logit)),
            "max_positive_logit_p10_all": float(np.quantile(max_pos_logit, 0.10)),
            "max_positive_logit_p90_all": float(np.quantile(max_pos_logit, 0.90)),
            "max_positive_logit_mean_nolink_targets": float(np.mean(max_pos_logit[y_true == no_link_id])) if (y_true == no_link_id).any() else None,
            "max_positive_logit_mean_positive_targets": float(np.mean(max_pos_logit[pos_mask])) if pos_mask.any() else None,
        }

    report = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    metrics["classification_report"] = report
    return json_float(metrics)

def classification_report_to_csv(metrics: dict[str, Any], path: Path) -> pd.DataFrame:
    report = metrics["classification_report"]
    rows = []
    for label, values in report.items():
        if isinstance(values, dict):
            row = {"label": label}
            row.update(values)
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df

def save_confusion_artifacts(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_to_label: dict[int, str],
    out_dir: Path,
    prefix: str,
) -> None:
    label_ids = sorted(id_to_label)
    label_names = [id_to_label[i] for i in label_ids]
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    cm_df.to_csv(out_dir / f"{prefix}_confusion_matrix_counts.csv")

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    cm_norm_df = pd.DataFrame(cm_norm, index=label_names, columns=label_names)
    cm_norm_df.to_csv(out_dir / f"{prefix}_confusion_matrix_row_normalized.csv")

    fig_w = max(12, 0.55 * len(label_names))
    fig_h = max(10, 0.50 * len(label_names))
    plt.figure(figsize=(fig_w, fig_h))
    plt.imshow(np.log1p(cm), aspect="auto")
    plt.title(f"{prefix} confusion matrix counts (log1p scale)")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(range(len(label_names)), label_names, rotation=90, fontsize=8)
    plt.yticks(range(len(label_names)), label_names, fontsize=8)
    plt.colorbar(label="log1p(count)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_confusion_matrix_counts_log.png", dpi=220)
    plt.close()

    plt.figure(figsize=(fig_w, fig_h))
    plt.imshow(cm_norm, aspect="auto", vmin=0.0, vmax=1.0)
    plt.title(f"{prefix} confusion matrix row-normalized")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(range(len(label_names)), label_names, rotation=90, fontsize=8)
    plt.yticks(range(len(label_names)), label_names, fontsize=8)
    plt.colorbar(label="row-normalized rate")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_confusion_matrix_row_normalized.png", dpi=220)
    plt.close()

    rows = []
    for i, true_label in enumerate(label_names):
        support = int(cm[i].sum())
        for j, pred_label in enumerate(label_names):
            if i == j:
                continue
            count = int(cm[i, j])
            if count > 0:
                rows.append(
                    {
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "count": count,
                        "true_support": support,
                        "row_rate": float(count / max(support, 1)),
                    }
                )
    pd.DataFrame(rows).sort_values(["count", "row_rate"], ascending=False).to_csv(
        out_dir / f"{prefix}_top_confusions.csv",
        index=False,
    )

def save_prediction_csv(
    *,
    output: InferenceOutput,
    y_pred: np.ndarray,
    id_to_label: dict[int, str],
    out_path: Path,
    top_k: int = 5,
    save_full_scores: bool = False,
    no_link_label: str = "NoLink",
    is_open_set: bool = False,
) -> None:
    label_ids = sorted(id_to_label)
    label_names = [id_to_label[i] for i in label_ids]
    logits = output.logits
    sigmoid_scores = sigmoid_np(logits)
    softmax_scores = softmax_np(logits)
    top_order = np.argsort(-logits, axis=1)
    k = min(top_k, logits.shape[1])

    df = output.dataframe.copy()
    df["true_label_id"] = output.y_true
    df["true_label"] = [id_to_label[int(i)] for i in output.y_true]
    df["pred_label_id"] = y_pred
    df["pred_label"] = [id_to_label[int(i)] for i in y_pred]
    df["correct"] = df["true_label_id"] == df["pred_label_id"]

    for rank in range(k):
        ids = top_order[:, rank]
        df[f"top{rank + 1}_label_id"] = ids
        df[f"top{rank + 1}_label"] = [id_to_label[int(i)] for i in ids]
        df[f"top{rank + 1}_logit"] = logits[np.arange(len(logits)), ids]
        df[f"top{rank + 1}_sigmoid"] = sigmoid_scores[np.arange(len(logits)), ids]
        df[f"top{rank + 1}_softmax"] = softmax_scores[np.arange(len(logits)), ids]

    if logits.shape[1] >= 2:
        df["top1_minus_top2_logit"] = df["top1_logit"] - df["top2_logit"]
        df["top1_minus_top2_sigmoid"] = df["top1_sigmoid"] - df["top2_sigmoid"]

    no_link_id = next((i for i, x in id_to_label.items() if x == no_link_label), 0)
    positive_ids = [i for i in label_ids if i != no_link_id]
    if positive_ids:
        pos_logits = logits[:, positive_ids]
        pos_order_local = np.argsort(-pos_logits, axis=1)
        pos_order_global = np.array(positive_ids, dtype=int)[pos_order_local]
        best_pos = pos_order_global[:, 0]
        second_pos = pos_order_global[:, 1] if len(positive_ids) > 1 else best_pos
        df["best_positive_label_id"] = best_pos
        df["best_positive_label"] = [id_to_label[int(i)] for i in best_pos]
        df["best_positive_logit"] = logits[np.arange(len(logits)), best_pos]
        df["best_positive_sigmoid"] = sigmoid_scores[np.arange(len(logits)), best_pos]
        df["best_positive_minus_second_positive_logit"] = logits[np.arange(len(logits)), best_pos] - logits[np.arange(len(logits)), second_pos]
        df["best_positive_minus_second_positive_sigmoid"] = sigmoid_scores[np.arange(len(logits)), best_pos] - sigmoid_scores[np.arange(len(logits)), second_pos]
        df["is_open_set_eval"] = bool(is_open_set)

    if save_full_scores:
        for label_id, label_name in zip(label_ids, label_names):
            safe = re.sub(r"[^A-Za-z0-9_]+", "_", label_name)
            df[f"logit_{safe}"] = logits[:, label_id]
            df[f"sigmoid_{safe}"] = sigmoid_scores[:, label_id]
            df[f"softmax_{safe}"] = softmax_scores[:, label_id]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

def save_score_diagnostics(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    logits: np.ndarray,
    id_to_label: dict[int, str],
    no_link_label: str,
    out_path: Path,
    is_open_set: bool = False,
) -> pd.DataFrame:
    rows = []
    sigmoid_scores = sigmoid_np(logits)
    no_link_id = next((i for i, x in id_to_label.items() if x == no_link_label), 0)
    for label_id in sorted(id_to_label):
        label = id_to_label[label_id]
        true_mask = y_true == label_id
        pred_mask = y_pred == label_id
        scores = sigmoid_scores[:, label_id]
        row = {
            "label": label,
            "label_id": int(label_id),
            "true_support": int(true_mask.sum()),
            "predicted_count": int(pred_mask.sum()),
            "open_set_artificial_nolink_score": bool(is_open_set and label_id == no_link_id),
            "true_score_mean": float(scores[true_mask].mean()) if true_mask.any() else None,
            "true_score_median": float(np.median(scores[true_mask])) if true_mask.any() else None,
            "true_score_p10": float(np.quantile(scores[true_mask], 0.10)) if true_mask.any() else None,
            "true_score_p90": float(np.quantile(scores[true_mask], 0.90)) if true_mask.any() else None,
            "false_positive_score_mean": float(scores[(~true_mask) & pred_mask].mean()) if ((~true_mask) & pred_mask).any() else None,
        }
        if label_id != no_link_id:
            no_link_true = y_true == no_link_id
            row["nolink_score_mean_for_relation"] = float(scores[no_link_true].mean()) if no_link_true.any() else None
            row["nolink_score_p99_for_relation"] = float(np.quantile(scores[no_link_true], 0.99)) if no_link_true.any() else None
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df

def choose_threshold_for_target_precision(
    scores: np.ndarray,
    true_binary: np.ndarray,
    *,
    target_precision: float,
    min_tp: int,
    fallback_threshold: float = 1.01,
) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=float)
    true_binary = np.asarray(true_binary, dtype=int)
    total_pos = int(true_binary.sum())
    if len(scores) == 0 or total_pos == 0:
        return {
            "threshold": float(fallback_threshold),
            "target_precision": float(target_precision),
            "achieved_precision": None,
            "achieved_recall": 0.0,
            "tp": 0,
            "fp": 0,
            "predicted_positive": 0,
            "support": total_pos,
            "status": "no_positive_support",
        }

    order = np.argsort(-scores)
    sorted_scores = scores[order]
    sorted_true = true_binary[order]
    tp = np.cumsum(sorted_true)
    pred = np.arange(1, len(scores) + 1)
    fp = pred - tp
    precision = tp / np.maximum(pred, 1)
    recall = tp / max(total_pos, 1)

    valid = (precision >= target_precision) & (tp >= min_tp)
    if not valid.any():
        return {
            "threshold": float(fallback_threshold),
            "target_precision": float(target_precision),
            "achieved_precision": None,
            "achieved_recall": 0.0,
            "tp": 0,
            "fp": 0,
            "predicted_positive": 0,
            "support": total_pos,
            "status": "target_not_reached",
            "best_precision_observed": float(np.max(precision)) if len(precision) else None,
        }

    idx = int(np.where(valid)[0][-1])
    return {
        "threshold": float(sorted_scores[idx]),
        "target_precision": float(target_precision),
        "achieved_precision": float(precision[idx]),
        "achieved_recall": float(recall[idx]),
        "tp": int(tp[idx]),
        "fp": int(fp[idx]),
        "predicted_positive": int(pred[idx]),
        "support": total_pos,
        "status": "ok",
    }

def _threshold_scores_from_logits(logits: np.ndarray, score_space: str) -> np.ndarray:
    if score_space == "logit":
        return logits.astype(float)
    if score_space == "sigmoid":
        return sigmoid_np(logits)
    raise ValueError(f"Unsupported score_space: {score_space}")

def calibrate_relation_thresholds(
    *,
    calib_y_true: np.ndarray,
    calib_logits: np.ndarray,
    id_to_label: dict[int, str],
    no_link_label: str,
    target_precision: float,
    min_tp: int,
    score_space: str = "sigmoid",
) -> pd.DataFrame:
    no_link_id = next((i for i, x in id_to_label.items() if x == no_link_label), 0)
    threshold_scores = _threshold_scores_from_logits(calib_logits, score_space)
    fallback_threshold = 1.01 if score_space == "sigmoid" else 1.0e9
    rows = []
    for label_id in sorted(id_to_label):
        if label_id == no_link_id:
            continue
        label = id_to_label[label_id]
        result = choose_threshold_for_target_precision(
            threshold_scores[:, label_id],
            (calib_y_true == label_id).astype(int),
            target_precision=target_precision,
            min_tp=min_tp,
            fallback_threshold=fallback_threshold,
        )
        result["label"] = label
        result["label_id"] = int(label_id)
        result["score_space"] = score_space
        rows.append(result)
    return pd.DataFrame(rows)

def apply_relation_thresholds(
    *,
    logits: np.ndarray,
    id_to_label: dict[int, str],
    no_link_label: str,
    thresholds_df: pd.DataFrame,
    min_top1_top2_gap: float,
    policy: str,
    threshold_score_space: str = "sigmoid",
    gap_space: str = "sigmoid",
) -> np.ndarray:
    no_link_id = next((i for i, x in id_to_label.items() if x == no_link_label), 0)
    thresholds = {int(row["label_id"]): float(row["threshold"]) for _, row in thresholds_df.iterrows()}
    threshold_scores = _threshold_scores_from_logits(logits, threshold_score_space)
    gap_scores = _threshold_scores_from_logits(logits, gap_space)
    top_order = np.argsort(-logits, axis=1)
    pred = top_order[:, 0].copy()
    positive_ids = [x for x in sorted(id_to_label) if x != no_link_id]
    fallback_threshold = 1.01 if threshold_score_space == "sigmoid" else 1.0e9

    out = np.full(shape=(len(logits),), fill_value=no_link_id, dtype=int)
    for i in range(len(logits)):
        if policy == "positive_score_only":
            candidate = max(positive_ids, key=lambda j: logits[i, j])
            sorted_positive = sorted(positive_ids, key=lambda j: logits[i, j], reverse=True)
            second = sorted_positive[1] if len(sorted_positive) > 1 else candidate
        else:
            candidate = int(pred[i])
            second = int(top_order[i, 1]) if logits.shape[1] > 1 else candidate
            if candidate == no_link_id:
                continue

        threshold = thresholds.get(candidate, fallback_threshold)
        gap = float(gap_scores[i, candidate] - gap_scores[i, second])
        if float(threshold_scores[i, candidate]) >= threshold and gap >= min_top1_top2_gap:
            out[i] = candidate
    return out

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved Dense-ATOMIC2020 relation scoring checkpoint.")
    parser.add_argument("--checkpoint_dir", required=True, help="Directory containing training_config.json, label_map.json, and .ckpt files.")
    parser.add_argument("--project_root", default=None, help="Project root containing config.py, dataset.py, model.py. Default: parent of this script.")
    parser.add_argument("--ckpt", default="best", help="best, last, auto, or explicit .ckpt path. Default: best.")
    parser.add_argument("--output_dir", default=None, help="Where evaluation artifacts are written. Default: checkpoint_dir/evaluation_test.")
    parser.add_argument("--test_file", default=None, help="Override test_file from training_config.json.")
    parser.add_argument("--test_fraction", type=float, default=1.0, help="Optional fraction of the test set for quick evaluation.")
    parser.add_argument("--batch_size", type=int, default=None, help="Eval batch size. Default: training_config val_batch_size.")
    parser.add_argument("--num_workers", type=int, default=None, help="Dataloader workers. Default: training_config num_workers.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"], help="Inference device.")
    parser.add_argument("--top_k", type=int, default=5, help="Top-k labels to save in predictions.csv.")
    parser.add_argument("--save_full_scores", action="store_true", help="Save logits/sigmoid/softmax for every label. This makes predictions.csv much larger.")
    parser.add_argument("--no_predictions_csv", action="store_true", help="Skip predictions.csv if disk space is limited.")

    parser.add_argument("--calibration_file", default="auto", help="auto uses val_file from config; pass path, or 'none' to skip threshold calibration.")
    parser.add_argument("--calibration_fraction", type=float, default=1.0, help="Fraction of calibration file to use.")
    parser.add_argument("--target_precisions", default="0.90,0.95", help="Comma-separated target precision values for threshold calibration.")
    parser.add_argument("--min_tp_for_threshold", type=int, default=10, help="Minimum calibration true positives required for a usable relation threshold.")
    parser.add_argument("--min_top1_top2_gap", type=float, default=0.0, help="Optional score gap required between accepted top1 and top2.")
    parser.add_argument(
        "--threshold_policy",
        choices=["auto", "relation_top_only", "positive_score_only"],
        default="auto",
        help="auto uses positive_score_only for open_set and relation_top_only for closed-set.",
    )
    parser.add_argument(
        "--threshold_score_space",
        choices=["auto", "sigmoid", "logit"],
        default="auto",
        help="Score space used to calibrate/apply thresholds. auto = logit for open_set, sigmoid for closed-set.",
    )
    parser.add_argument(
        "--gap_space",
        choices=["auto", "sigmoid", "logit"],
        default="auto",
        help="Score space used for top1-top2 gap filtering. auto = logit for open_set, sigmoid for closed-set.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    output_dir = ensure_dir(args.output_dir or (checkpoint_dir / "evaluation_test"))
    project_root = add_project_to_path(args.project_root)

    from transformers import AutoTokenizer
    import sys
    from pathlib import Path as _Path

    _project_root = _Path(args.project_root).resolve() if args.project_root else _Path.cwd().resolve()
    _trainer_dir = _project_root / "trainer"

    if not (_trainer_dir / "dataset.py").exists():
        raise FileNotFoundError(f"Cannot find trainer/dataset.py at: {_trainer_dir / 'dataset.py'}")

    for _p in [str(_trainer_dir), str(_project_root)]:
        if _p in sys.path:
            sys.path.remove(_p)
        sys.path.insert(0, _p)

    print("[PATH FIX] project_root =", _project_root)
    print("[PATH FIX] trainer_dir  =", _trainer_dir)
    print("[PATH FIX] sys.path[:5] =", sys.path[:5])

    from dataset import PairScoringDataset, build_pair_collate_fn
    from model import PairRelationScoringModel

    cfg = load_training_config(checkpoint_dir, override_test_file=args.test_file)
    label_to_id, id_to_label = load_label_map_from_checkpoint(checkpoint_dir)
    labels = [id_to_label[i] for i in sorted(id_to_label)]
    no_link_label = str(getattr(cfg, "no_link_label", "NoLink"))
    no_link_id = next((i for i, x in id_to_label.items() if x == no_link_label), 0)
    is_open_set = str(getattr(cfg, "loss_type", "bce")).lower() == "open_set"

    threshold_policy = args.threshold_policy
    if threshold_policy == "auto":
        threshold_policy = "positive_score_only" if is_open_set else "relation_top_only"
    threshold_score_space = args.threshold_score_space
    if threshold_score_space == "auto":
        threshold_score_space = "logit" if is_open_set else "sigmoid"
    gap_space = args.gap_space
    if gap_space == "auto":
        gap_space = "logit" if is_open_set else "sigmoid"

    ckpt_path = find_checkpoint(checkpoint_dir, args.ckpt)
    pos_weight = load_pos_weight_if_available(checkpoint_dir, label_to_id)
    relation_class_weight = load_relation_class_weight_if_available(checkpoint_dir, label_to_id, no_link_label)
    state_dict = load_state_dict_from_checkpoint(ckpt_path)
    if relation_class_weight is None and "relation_class_weight" in state_dict:
        relation_class_weight = torch.ones_like(state_dict["relation_class_weight"], dtype=torch.float32)

    print(f"[PATH] project_root={project_root}")
    print(f"[PATH] checkpoint_dir={checkpoint_dir}")
    print(f"[PATH] checkpoint={ckpt_path}")
    print(f"[PATH] output_dir={output_dir}")
    print(f"[LABELS] num_labels={len(labels)} no_link={no_link_label} excluded={getattr(cfg, 'exclude_labels', '')}")
    print(f"[MODE] loss_type={getattr(cfg, 'loss_type', 'bce')} is_open_set={is_open_set}")
    print(f"[THRESHOLD] policy={threshold_policy} threshold_score_space={threshold_score_space} gap_space={gap_space}")

    model_kwargs = {"label_to_id": label_to_id, "pos_weight": pos_weight}
    if "relation_class_weight" in inspect.signature(PairRelationScoringModel.__init__).parameters:
        model_kwargs["relation_class_weight"] = relation_class_weight
    model = PairRelationScoringModel(cfg, **model_kwargs)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    load_report = {
        "checkpoint": str(ckpt_path),
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }
    write_json(load_report, output_dir / "checkpoint_load_report.json")
    if missing or unexpected:
        print(f"[CKPT] Loaded with missing={len(missing)} unexpected={len(unexpected)}. See checkpoint_load_report.json")
    else:
        print("[CKPT] Loaded checkpoint with no missing/unexpected keys.")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"[DEVICE] {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name,
        use_fast=True,
        trust_remote_code=bool(getattr(cfg, "trust_remote_code", False)),
    )

    if not getattr(cfg, "test_file", None):
        raise ValueError("No test_file found. Pass --test_file or set test_file in training_config.json.")
    test_dataset = build_dataset(
        PairScoringDataset,
        csv_file=str(cfg.test_file),
        label_to_id=label_to_id,
        cfg=cfg,
        subset_ratio=float(args.test_fraction),
        seed=int(getattr(cfg, "seed", 42)),
    )
    batch_size = int(args.batch_size or getattr(cfg, "val_batch_size", 256))
    num_workers = int(args.num_workers if args.num_workers is not None else getattr(cfg, "num_workers", 4))

    test_output = run_inference(
        model=model,
        dataset=test_dataset,
        tokenizer=tokenizer,
        collate_fn_builder=build_pair_collate_fn,
        cfg=cfg,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        pos_weight=pos_weight,
        show_progress=not args.quiet,
    )

    y_true = test_output.y_true
    logits = test_output.logits
    y_pred = logits.argmax(axis=1).astype(int)

    run_metadata = {
        "project_root": str(project_root),
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint": str(ckpt_path),
        "output_dir": str(output_dir),
        "test_file": str(cfg.test_file),
        "test_fraction": float(args.test_fraction),
        "batch_size": batch_size,
        "num_workers": num_workers,
        "device": str(device),
        "labels": labels,
        "no_link_label": no_link_label,
        "is_open_set": bool(is_open_set),
        "threshold_policy_resolved": threshold_policy,
        "threshold_score_space_resolved": threshold_score_space,
        "gap_space_resolved": gap_space,
        "training_config": vars(cfg),
    }
    write_json(json_float(run_metadata), output_dir / "run_metadata.json")

    metrics = compute_all_metrics(
        y_true=y_true,
        y_pred=y_pred,
        logits=logits,
        id_to_label=id_to_label,
        no_link_label=no_link_label,
        loss=test_output.loss,
        is_open_set=is_open_set,
    )
    write_json(metrics, output_dir / "test_metrics_summary.json")
    report_df = classification_report_to_csv(metrics, output_dir / "test_classification_report.csv")

    report_df[report_df["label"] != no_link_label].to_csv(output_dir / "test_per_relation_metrics_positive_only.csv", index=False)

    save_confusion_artifacts(
        y_true=y_true,
        y_pred=y_pred,
        id_to_label=id_to_label,
        out_dir=output_dir,
        prefix="test_argmax",
    )

    save_score_diagnostics(
        y_true=y_true,
        y_pred=y_pred,
        logits=logits,
        id_to_label=id_to_label,
        no_link_label=no_link_label,
        out_path=output_dir / "test_score_diagnostics_by_label.csv",
        is_open_set=is_open_set,
    )

    if not args.no_predictions_csv:
        save_prediction_csv(
            output=test_output,
            y_pred=y_pred,
            id_to_label=id_to_label,
            out_path=output_dir / "test_predictions.csv",
            top_k=int(args.top_k),
            save_full_scores=bool(args.save_full_scores),
            no_link_label=no_link_label,
            is_open_set=is_open_set,
        )

    threshold_dir = ensure_dir(output_dir / "thresholds")
    target_precisions = [float(x.strip()) for x in args.target_precisions.split(",") if x.strip()]
    if args.calibration_file.lower() != "none" and target_precisions:
        if args.calibration_file == "auto":
            calibration_file = getattr(cfg, "val_file", None)
        else:
            calibration_file = args.calibration_file
        if calibration_file and Path(str(calibration_file)).exists():
            print(f"[THRESHOLD] Calibrating thresholds on {calibration_file}")
            calib_dataset = build_dataset(
                PairScoringDataset,
                csv_file=str(calibration_file),
                label_to_id=label_to_id,
                cfg=cfg,
                subset_ratio=float(args.calibration_fraction),
                seed=int(getattr(cfg, "seed", 42)),
            )
            calib_output = run_inference(
                model=model,
                dataset=calib_dataset,
                tokenizer=tokenizer,
                collate_fn_builder=build_pair_collate_fn,
                cfg=cfg,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
                pos_weight=pos_weight,
                show_progress=not args.quiet,
            )
            for target_p in target_precisions:
                thresholds_df = calibrate_relation_thresholds(
                    calib_y_true=calib_output.y_true,
                    calib_logits=calib_output.logits,
                    id_to_label=id_to_label,
                    no_link_label=no_link_label,
                    target_precision=target_p,
                    min_tp=int(args.min_tp_for_threshold),
                    score_space=threshold_score_space,
                )
                tag = f"targetP{int(round(target_p * 100))}"
                thresholds_df.to_csv(threshold_dir / f"relation_thresholds_{tag}.csv", index=False)
                write_json(thresholds_df.to_dict(orient="records"), threshold_dir / f"relation_thresholds_{tag}.json")

                y_pred_thr = apply_relation_thresholds(
                    logits=logits,
                    id_to_label=id_to_label,
                    no_link_label=no_link_label,
                    thresholds_df=thresholds_df,
                    min_top1_top2_gap=float(args.min_top1_top2_gap),
                    policy=threshold_policy,
                    threshold_score_space=threshold_score_space,
                    gap_space=gap_space,
                )
                thr_metrics = compute_all_metrics(
                    y_true=y_true,
                    y_pred=y_pred_thr,
                    logits=logits,
                    id_to_label=id_to_label,
                    no_link_label=no_link_label,
                    loss=None,
                    is_open_set=is_open_set,
                )
                thr_metrics["threshold_policy"] = threshold_policy
                thr_metrics["threshold_score_space"] = threshold_score_space
                thr_metrics["gap_space"] = gap_space
                thr_metrics["target_precision"] = float(target_p)
                thr_metrics["min_tp_for_threshold"] = int(args.min_tp_for_threshold)
                thr_metrics["min_top1_top2_gap"] = float(args.min_top1_top2_gap)
                write_json(thr_metrics, threshold_dir / f"test_metrics_thresholded_{tag}.json")

                thr_report_df = classification_report_to_csv(
                    thr_metrics,
                    threshold_dir / f"test_classification_report_thresholded_{tag}.csv",
                )
                thr_report_df[thr_report_df["label"] != no_link_label].to_csv(
                    threshold_dir / f"test_per_relation_metrics_thresholded_{tag}.csv",
                    index=False,
                )
                save_confusion_artifacts(
                    y_true=y_true,
                    y_pred=y_pred_thr,
                    id_to_label=id_to_label,
                    out_dir=threshold_dir,
                    prefix=f"test_thresholded_{tag}",
                )
        else:
            write_json(
                {
                    "status": "skipped",
                    "reason": "calibration_file_not_found",
                    "calibration_file": str(calibration_file),
                },
                threshold_dir / "threshold_calibration_status.json",
            )
            print(f"[THRESHOLD] Skipped: calibration file not found: {calibration_file}")
    else:
        write_json({"status": "skipped", "reason": "disabled_by_args"}, threshold_dir / "threshold_calibration_status.json")
        print("[THRESHOLD] Skipped.")

    summary_lines = [
        "# Dense-ATOMIC2020 Checkpoint Evaluation Summary",
        "",
        f"- Checkpoint directory: `{checkpoint_dir}`",
        f"- Checkpoint file: `{ckpt_path}`",
        f"- Test file: `{cfg.test_file}`",
        f"- Number of examples: **{metrics['num_examples']}**",
        f"- Number of labels: **{metrics['num_labels']}**",
        f"- NoLink label: `{no_link_label}`",
        f"- Loss type: `{getattr(cfg, 'loss_type', 'bce')}`",
        f"- Open-set mode: **{is_open_set}**",
        f"- Threshold policy: `{threshold_policy}`",
        f"- Threshold score space: `{threshold_score_space}`",
        f"- Gap space: `{gap_space}`",
        "",
        ("Note: in open-set mode, `NoLink` is an artificial reject label, not a learned relation prototype." if is_open_set else ""),
        "",
        "## Argmax metrics",
        "",
        f"- Accuracy: **{metrics['accuracy']:.6f}**",
        f"- Balanced accuracy: **{metrics['balanced_accuracy']:.6f}**",
        f"- Loss: **{metrics['loss']:.6f}**" if metrics.get("loss") is not None else "- Loss: not computed",
        f"- All-label macro F1: **{metrics['all_labels']['macro']['f1']:.6f}**",
        f"- All-label micro F1: **{metrics['all_labels']['micro']['f1']:.6f}**",
        f"- All-label weighted F1: **{metrics['all_labels']['weighted']['f1']:.6f}**",
        f"- Positive-relation macro F1, all samples: **{metrics['positive_relations_all_samples']['macro']['f1']:.6f}**",
        f"- Positive-target subset accuracy: **{metrics['positive_target_subset'].get('accuracy', 0.0):.6f}**",
        f"- Relation-only top-1 positive-target accuracy: **{metrics.get('relation_only_topk', {}).get('top_1_accuracy_positive_targets', 0.0):.6f}**",
        f"- Relation-only top-2 positive-target accuracy: **{metrics.get('relation_only_topk', {}).get('top_2_accuracy_positive_targets', 0.0):.6f}**",
        f"- Link precision: **{metrics['link_detection']['link_precision']:.6f}**",
        f"- Link recall: **{metrics['link_detection']['link_recall']:.6f}**",
        f"- Link F1: **{metrics['link_detection']['link_f1']:.6f}**",
        "",
        "## Saved artifacts",
        "",
        "- `test_metrics_summary.json`",
        "- `test_classification_report.csv`",
        "- `test_per_relation_metrics_positive_only.csv`",
        "- `test_argmax_confusion_matrix_counts.csv`",
        "- `test_argmax_confusion_matrix_row_normalized.csv`",
        "- `test_argmax_confusion_matrix_counts_log.png`",
        "- `test_argmax_confusion_matrix_row_normalized.png`",
        "- `test_argmax_top_confusions.csv`",
        "- `test_score_diagnostics_by_label.csv`",
        "- `test_predictions.csv` unless `--no_predictions_csv` was used",
        "- `thresholds/` if calibration was enabled",
        "",
        "Note: threshold metrics are exploratory if calibrated and evaluated on overlapping data. By default this script calibrates on `val_file` and evaluates on `test_file`.",
        "For open-set checkpoints, prefer `positive_score_only` + logit thresholds/gaps because `NoLink` is a rejection decision.",
        "",
    ]
    (output_dir / "EVALUATION_SUMMARY.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print("[DONE] Evaluation artifacts written to:", output_dir)
    print(f"[METRIC] acc={metrics['accuracy']:.6f} macro_f1={metrics['all_labels']['macro']['f1']:.6f} pos_macro_f1_all={metrics['positive_relations_all_samples']['macro']['f1']:.6f} link_f1={metrics['link_detection']['link_f1']:.6f}")

if __name__ == "__main__":
    main()

