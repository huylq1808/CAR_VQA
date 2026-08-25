from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import random
import re
import functools
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from tqdm import tqdm

ATOMIC2020_RELATIONS = [
    "ObjectUse", "AtLocation", "MadeUpOf", "HasProperty",
    "Desires", "NotDesires", "CapableOf", "isFilledBy",
    "IsAfter", "HasSubEvent", "IsBefore", "HinderedBy",
    "Causes", "xReason",
    "xNeed", "xAttr", "xEffect", "xReact",
    "xWant", "xIntent", "oEffect", "oReact", "oWant",
]

RELATION_ALIASES = {
    "isAfter": "IsAfter",
    "isBefore": "IsBefore",
    "isfilledby": "isFilledBy",
    "IsFilledBy": "isFilledBy",
}

NO_LINK = "NoLink"

PHYSICAL_RELATIONS = {
    "ObjectUse", "AtLocation", "MadeUpOf", "HasProperty",
    "Desires", "NotDesires", "CapableOf", "isFilledBy",
}
SOCIAL_X_RELATIONS = {"xNeed", "xAttr", "xEffect", "xReact", "xWant", "xIntent", "xReason"}
SOCIAL_O_RELATIONS = {"oEffect", "oReact", "oWant"}
TEMPORAL_EVENT_RELATIONS = {"IsAfter", "HasSubEvent", "IsBefore", "HinderedBy", "Causes"}
SOCIAL_EVENT_RELATIONS = SOCIAL_X_RELATIONS | SOCIAL_O_RELATIONS | TEMPORAL_EVENT_RELATIONS

RELATION_GROUPS: Dict[str, str] = {
    "ObjectUse": "physical_function",
    "CapableOf": "physical_function",
    "AtLocation": "physical_location",
    "MadeUpOf": "physical_composition",
    "HasProperty": "physical_property",
    "Desires": "physical_desire",
    "NotDesires": "physical_desire",
    "isFilledBy": "physical_filler",

    "IsBefore": "event_temporal_causal",
    "IsAfter": "event_temporal_causal",
    "HasSubEvent": "event_temporal_causal",
    "HinderedBy": "event_temporal_causal",
    "Causes": "event_temporal_causal",
    "xReason": "event_reason_intent",

    "xNeed": "x_precondition_intent",
    "xIntent": "x_precondition_intent",
    "xWant": "x_after_want_effect",
    "xEffect": "x_after_want_effect",
    "xReact": "x_state_attribute",
    "xAttr": "x_state_attribute",

    "oEffect": "o_after_want_effect",
    "oWant": "o_after_want_effect",
    "oReact": "o_state_reaction",
}

CONFUSION_NEIGHBORS: Dict[str, List[str]] = {
    "xWant": ["xIntent", "xEffect", "xReact"],
    "xIntent": ["xWant", "xNeed", "xReason"],
    "xNeed": ["xIntent", "IsBefore", "HasSubEvent"],
    "xEffect": ["xWant", "xReact", "oEffect"],
    "xReact": ["xAttr", "xEffect"],
    "xAttr": ["xReact", "xEffect"],
    "oEffect": ["oReact", "oWant", "xEffect"],
    "oWant": ["oEffect", "oReact"],
    "oReact": ["oEffect", "oWant"],
    "IsBefore": ["IsAfter", "HasSubEvent", "xNeed"],
    "IsAfter": ["IsBefore", "HasSubEvent"],
    "HasSubEvent": ["IsBefore", "IsAfter", "xNeed"],
    "HinderedBy": ["xNeed", "Causes"],
    "ObjectUse": ["CapableOf", "HasProperty"],
    "CapableOf": ["ObjectUse", "HasProperty"],
    "AtLocation": ["HasProperty", "MadeUpOf"],
    "MadeUpOf": ["HasProperty", "AtLocation"],
    "HasProperty": ["MadeUpOf", "AtLocation", "CapableOf"],
    "Desires": ["NotDesires", "ObjectUse"],
    "NotDesires": ["Desires"],
    "isFilledBy": ["ObjectUse", "HasProperty"],
    "Causes": ["IsBefore", "xEffect", "oEffect", "HinderedBy"],
    "xReason": ["xIntent", "xNeed", "Causes"],
}

CONFUSION_NEIGHBORS_IN_INVENTORY: Dict[str, List[str]] = {
    rel: [r for r in neighbors if r in ATOMIC2020_RELATIONS]
    for rel, neighbors in CONFUSION_NEIGHBORS.items()
}

RELATION_INDEX: Dict[str, int] = {rel: i for i, rel in enumerate(ATOMIC2020_RELATIONS)}

SPLIT_FILES = {
    "train": "train.csv",
    "val": "dev.csv",
    "test": "test.csv",
}

OUTPUT_FIELDS = [
    "split", "head", "tail", "label", "labels", "negative_type", "source_relation", "source_row_id",
    "candidate_relation", "candidate_source", "candidate_strategy", "path_relations", "intermediate",
    "schema_status", "relation_group", "hardness", "tail_similarity", "notes",
]

@dataclass(frozen=True)
class PositiveTriple:
    split: str
    row_id: str
    head: str
    relation: str
    tail: str

_WS_RE = re.compile(r"\s+")
_PERSON_STRIP_RE = re.compile(r"<personx>|<persony>|<personz>|personx|persony|personz")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EVENT_HEAD_RE = re.compile(r"^(someone|somebody|people|person|he|she|they|we|you|i)\b")
_NON_PHYSICAL_HEAD_RE = re.compile(r"^(to |be |being |having |doing )")
_WANT_TAIL_RE = re.compile(r"\bwants?\b|\bwant to\b|\bdesire\b")
_STATE_TAIL_RE = re.compile(r"\bis\b|\bare\b|\bfeels?\b|\bfelt\b")

def clean_text(value: object) -> str:
    if value is None:
        return ""
    return _WS_RE.sub(" ", str(value).strip())

def normalize_relation(value: object) -> str:
    rel = clean_text(value)
    return RELATION_ALIASES.get(rel, rel)

def relation_group(relation: str) -> str:
    return RELATION_GROUPS.get(relation, "other")

def split_csv_set(value: str) -> Set[str]:
    return {x.strip() for x in value.split(",") if x.strip()}

@functools.lru_cache(maxsize=1000000)
def tokenize_for_similarity(text: str) -> frozenset:
    text = text.lower()
    text = _PERSON_STRIP_RE.sub(" ", text)
    return frozenset(_TOKEN_RE.findall(text))

def jaccard(a: str, b: str) -> float:
    ta = tokenize_for_similarity(a)
    tb = tokenize_for_similarity(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))

_STOPWORDS = {
    "to", "a", "an", "the", "is", "are", "was", "were", "be", "being", "been",
    "of", "in", "on", "at", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "to", "from", "up", "down", 
    "out", "off", "over", "under", "again", "then", "once", "here", "there", 
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", 
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", 
    "so", "than", "too", "very", "can", "will", "just", "don", "should", "now", 
    "and", "or", "it", "this", "that", "he", "she", "they", "we", "you", "i", 
    "his", "her", "their", "my", "your"
}

def stem_light(word: str) -> str:
    """Stemmer cực nhẹ để gom nhóm các dạng từ cơ bản (ing/ed/s)."""
    w = word.lower()
    if len(w) <= 3: return w
    if w.endswith('ing'): return w[:-3]
    if w.endswith('ed'): return w[:-2]
    
    if w.endswith('ies'): return w[:-3] + 'y'
    if w.endswith('es') and not w.endswith('sses'): return w[:-2]
    if w.endswith('s') and not w.endswith('ss'): return w[:-1]
    return w

@functools.lru_cache(maxsize=1000000)
def tokenize_and_stem_content(text: str) -> frozenset:
    """Tokenize, loại bỏ placeholder, stopwords và stem nhẹ."""
    text = text.lower()
    text = _PERSON_STRIP_RE.sub(" ", text)
    tokens = _TOKEN_RE.findall(text)
    return frozenset(stem_light(t) for t in tokens if t not in _STOPWORDS)

@functools.lru_cache(maxsize=2000000)
def is_paraphrase(head: str, tail: str) -> bool:
    """
    Phát hiện tautology (ví dụ: 'climbs the mountain' và 'climb').
    Dựa trên báo cáo: Jaccard >= 0.7 hoặc Containment >= 0.9.
    """
    th = tokenize_and_stem_content(head)
    tt = tokenize_and_stem_content(tail)
    if not th or not tt:
        return False
    
    intersection = len(th & tt)
    if intersection == 0:
        return False
        
    jaccard_sim = intersection / len(th | tt)
    containment = intersection / min(len(th), len(tt))
    
    return jaccard_sim >= 0.7 or containment >= 0.9

@functools.lru_cache(maxsize=1000000)
def has_person_placeholder(text: str) -> bool:
    text = text.lower()
    return "<personx>" in text or "<persony>" in text or "<personz>" in text

@functools.lru_cache(maxsize=1000000)
def has_personx(text: str) -> bool:
    return "<personx>" in text.lower()

@functools.lru_cache(maxsize=1000000)
def has_persony_or_z(text: str) -> bool:
    low = text.lower()
    return "<persony>" in low or "<personz>" in low

@functools.lru_cache(maxsize=1000000)
def is_event_like(text: str) -> bool:
    low = text.lower()
    if has_person_placeholder(low):
        return True
    return bool(_EVENT_HEAD_RE.match(low))

@functools.lru_cache(maxsize=1000000)
def is_physical_like_head(text: str) -> bool:
    if has_person_placeholder(text):
        return False
    low = text.lower().strip()
    if not low:
        return False
    if _NON_PHYSICAL_HEAD_RE.match(low):
        return False
    return True

@functools.lru_cache(maxsize=1000000)
def tail_schema_role(tail: str) -> str:
    low = tail.lower().strip()
    if has_personx(low):
        return "x_person_tail"
    if has_persony_or_z(low):
        return "o_person_tail"
    if _WANT_TAIL_RE.search(low):
        return "want_like_tail"
    if _STATE_TAIL_RE.search(low):
        return "state_like_tail"
    return "entity_or_event_tail"

@functools.lru_cache(maxsize=2000000)
def relation_schema_status(candidate_relation: str, head: str, tail: str) -> str:
    """Heuristic schema check; used only for metadata and negative generation."""
    if candidate_relation in PHYSICAL_RELATIONS:
        if not is_physical_like_head(head):
            return "physical_relation_with_event_head"
        if has_person_placeholder(tail) and candidate_relation not in {"Desires", "NotDesires"}:
            return "physical_relation_with_social_tail"
        return "schema_compatible_physical"

    if candidate_relation in SOCIAL_X_RELATIONS:
        if not is_event_like(head):
            return "x_relation_with_physical_head"
        if has_persony_or_z(tail) and candidate_relation not in {"xEffect"}:
            return "x_relation_with_o_tail"
        return "schema_compatible_x"

    if candidate_relation in SOCIAL_O_RELATIONS:
        if not is_event_like(head):
            return "o_relation_with_physical_head"
        if has_personx(tail):
            return "o_relation_with_x_tail"
        return "schema_compatible_o"

    if candidate_relation in TEMPORAL_EVENT_RELATIONS:
        if not is_event_like(head):
            return "event_relation_with_physical_head"
        return "schema_compatible_event"

    return "schema_unknown"

def is_schema_mismatch(status: str) -> bool:
    return status.startswith("physical_relation_with_") or status.startswith("x_relation_with_") or status.startswith("o_relation_with_") or status.startswith("event_relation_with_")

def read_normalized_split(path: Path, split: str, exclude_relations: Set[str]) -> Tuple[List[PositiveTriple], Counter]:
    stats = Counter()
    triples: List[PositiveTriple] = []
    seen_triples: Set[Tuple[str, str, str]] = set()

    if not path.exists():
        raise FileNotFoundError(f"Missing normalized split file: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        head_col = "head" if "head" in fields else "norm_head" if "norm_head" in fields else None
        tail_col = "tail" if "tail" in fields else "norm_tail" if "norm_tail" in fields else None
        rel_col = "relation" if "relation" in fields else None
        if not head_col or not tail_col or not rel_col:
            raise ValueError(
                f"{path} must contain head/relation/tail or norm_head/relation/norm_tail. Found columns: {reader.fieldnames}"
            )

        for idx, row in enumerate(reader, start=1):
            stats["raw_rows"] += 1
            head = clean_text(row.get(head_col))
            tail = clean_text(row.get(tail_col))
            rel = normalize_relation(row.get(rel_col))
            if not head or not tail or not rel:
                stats["skipped_blank"] += 1
                continue
            if rel not in ATOMIC2020_RELATIONS:
                stats["skipped_unknown_relation"] += 1
                continue
            if rel in exclude_relations:
                stats[f"skipped_excluded_relation_{rel}"] += 1
                continue
            key = (head, rel, tail)
            if key in seen_triples:
                stats["dedup_positive_triples"] += 1
                continue
            seen_triples.add(key)
            triples.append(PositiveTriple(split=split, row_id=f"{split}:{idx}", head=head, relation=rel, tail=tail))

    stats["positive_triples"] = len(triples)
    return triples, stats

def dedup_list(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out

def build_pools(triples: List[PositiveTriple]) -> Dict[str, object]:
    tails_all: List[str] = []
    tails_by_relation: Dict[str, List[str]] = defaultdict(list)
    tails_by_group: Dict[str, List[str]] = defaultdict(list)
    positive_pairs: Set[Tuple[str, str]] = set()
    positive_triples: Set[Tuple[str, str, str]] = set()
    labels_by_pair: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    adjacency: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    social_tails: List[str] = []
    physical_tails: List[str] = []
    event_tails: List[str] = []

    for ex in triples:
        tails_all.append(ex.tail)
        tails_by_relation[ex.relation].append(ex.tail)
        tails_by_group[relation_group(ex.relation)].append(ex.tail)
        positive_pairs.add((ex.head, ex.tail))
        positive_triples.add((ex.head, ex.relation, ex.tail))
        labels_by_pair[(ex.head, ex.tail)].add(ex.relation)
        adjacency[ex.head].append((ex.relation, ex.tail))

        if ex.relation in PHYSICAL_RELATIONS:
            physical_tails.append(ex.tail)
        elif ex.relation in SOCIAL_EVENT_RELATIONS:
            social_tails.append(ex.tail)
            if ex.relation in TEMPORAL_EVENT_RELATIONS:
                event_tails.append(ex.tail)

    tails_by_relation_dedup = {k: dedup_list(v) for k, v in tails_by_relation.items()}

    tails_by_confusion: Dict[str, List[str]] = {}
    for rel, neighbors in CONFUSION_NEIGHBORS.items():
        merged: List[str] = []
        for nb in neighbors:
            merged.extend(tails_by_relation_dedup.get(nb, []))
        tails_by_confusion[rel] = dedup_list(merged)

    return {
        "tails_all": dedup_list(tails_all),
        "tails_by_relation": tails_by_relation_dedup,
        "tails_by_confusion": tails_by_confusion,
        "tails_by_group": {k: dedup_list(v) for k, v in tails_by_group.items()},
        "positive_pairs": positive_pairs,
        "positive_triples": positive_triples,
        "labels_by_pair": labels_by_pair,
        "adjacency": adjacency,
        "social_tails": dedup_list(social_tails),
        "physical_tails": dedup_list(physical_tails),
        "event_tails": dedup_list(event_tails),
    }

def parse_negative_mix(spec: str) -> List[Tuple[str, float]]:
    allowed = {"same_relation", "same_group", "relation_confusion", "schema_mismatch", "graph_path", "random"}
    pairs: List[Tuple[str, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Bad negative mix component: {part}")
        name, value = part.split("=", 1)
        name = name.strip()
        if name not in allowed:
            raise ValueError(f"Unknown negative type: {name}. Allowed: {sorted(allowed)}")
        weight = float(value)
        if weight < 0:
            raise ValueError(f"Negative weight for {name}: {weight}")
        pairs.append((name, weight))
    total = sum(w for _, w in pairs)
    if total <= 0:
        raise ValueError("negative_mix must have positive total weight")
    return [(name, weight / total) for name, weight in pairs]

def weighted_choice(rng: random.Random, weighted: Sequence[Tuple[str, float]]) -> str:
    x = rng.random()
    acc = 0.0
    for name, weight in weighted:
        acc += weight
        if x <= acc:
            return name
    return weighted[-1][0]

@functools.lru_cache(maxsize=None)
def candidate_relations_for_graph_path(r1: str, r2: str, active_relations: Tuple[str, ...]) -> Tuple[str, ...]:
    candidates: List[str] = []
    if r1 == r2:
        candidates.append(r1)
    if r1 in {"IsBefore", "xNeed"} or r2 in {"IsBefore", "xNeed"}:
        candidates.extend(["xNeed", "IsBefore", "HasSubEvent"])
    if r1 in {"IsAfter"} or r2 in {"IsAfter"}:
        candidates.extend(["IsAfter", "HasSubEvent"])
    if r1 in {"HasSubEvent"} or r2 in {"HasSubEvent"}:
        candidates.extend(["HasSubEvent", "IsBefore", "IsAfter", "xNeed"])
    if r1 in {"HinderedBy"} or r2 in {"HinderedBy"}:
        candidates.extend(["HinderedBy", "xNeed"])
    if r1 in SOCIAL_X_RELATIONS or r2 in SOCIAL_X_RELATIONS:
        candidates.extend(["xEffect", "xWant", "xNeed", "xIntent", "xReact", "xAttr"])
    if r1 in SOCIAL_O_RELATIONS or r2 in SOCIAL_O_RELATIONS:
        candidates.extend(["oEffect", "oWant", "oReact"])
    if r1 in PHYSICAL_RELATIONS and r2 in PHYSICAL_RELATIONS:
        candidates.extend(["ObjectUse", "CapableOf", "HasProperty", "AtLocation", "MadeUpOf", "isFilledBy"])

    active = set(active_relations)
    out = []
    seen = set()
    for rel in candidates:
        if rel in active and rel not in seen:
            seen.add(rel)
            out.append(rel)
    return tuple(out)

def build_graph_path_candidates(triples: List[PositiveTriple], active_relations: Sequence[str], max_paths_per_head: int, seed: int) -> Dict[str, List[Tuple[str, str, str, str]]]:
    """Return head -> list[(tail, candidate_relation, path_relations, intermediate)]."""
    rng = random.Random(seed)
    adjacency: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for ex in triples:
        adjacency[ex.head].append((ex.relation, ex.tail))

    active_tuple = tuple(active_relations)
    out: Dict[str, List[Tuple[str, str, str, str]]] = defaultdict(list)
    for h, first_edges in tqdm(adjacency.items(), desc="Building graph paths", leave=False):
        local = []
        for r1, mid in first_edges:
            for r2, t in adjacency.get(mid, []):
                if h == t:
                    continue
                for cand_rel in candidate_relations_for_graph_path(r1, r2, active_tuple):
                    local.append((t, cand_rel, f"{r1}>{r2}", mid))
        rng.shuffle(local)
        out[h] = local[:max_paths_per_head] if max_paths_per_head > 0 else local
    return out

def candidate_tail_pool(negative_type: str, ex: PositiveTriple, pools: Dict[str, object]) -> List[str]:
    if negative_type == "random":
        return pools["tails_all"]
    if negative_type == "same_relation":
        return pools["tails_by_relation"].get(ex.relation, [])
    if negative_type == "same_group":
        return pools["tails_by_group"].get(relation_group(ex.relation), [])
    if negative_type == "relation_confusion":
        return pools["tails_by_confusion"].get(ex.relation, [])
    return []

@functools.lru_cache(maxsize=None)
def _mismatch_physical_rels(active_tuple: Tuple[str, ...]) -> List[str]:
    active = set(active_tuple)
    return [r for r in ["ObjectUse", "CapableOf", "HasProperty", "AtLocation", "MadeUpOf", "isFilledBy"] if r in active]

@functools.lru_cache(maxsize=None)
def _mismatch_social_rels(active_tuple: Tuple[str, ...]) -> List[str]:
    active = set(active_tuple)
    return [r for r in ["xReact", "xAttr", "xWant", "xIntent", "xEffect", "oEffect", "oReact", "oWant", "xNeed", "IsBefore", "HasSubEvent"] if r in active]

def propose_schema_mismatch(
    rng: random.Random,
    ex: PositiveTriple,
    pools: Dict[str, object],
    active_relations: Sequence[str],
) -> Optional[Tuple[str, str, str, str]]:
    """Return tail, candidate_relation, schema_status, notes."""
    active_tuple = tuple(active_relations)
    if ex.relation in SOCIAL_EVENT_RELATIONS:
        physical_rels = _mismatch_physical_rels(active_tuple)
        physical_tails: List[str] = pools["physical_tails"]
        if physical_rels and physical_tails:
            cand_rel = rng.choice(physical_rels)
            tail = rng.choice(physical_tails)
            return tail, cand_rel, relation_schema_status(cand_rel, ex.head, tail), "event_head_physical_relation_negative"
    if ex.relation in PHYSICAL_RELATIONS:
        social_rels = _mismatch_social_rels(active_tuple)
        social_tails: List[str] = pools["social_tails"]
        if social_rels and social_tails:
            cand_rel = rng.choice(social_rels)
            tail = rng.choice(social_tails)
            return tail, cand_rel, relation_schema_status(cand_rel, ex.head, tail), "physical_head_social_relation_negative"
    return None

def sample_corruption_negative(
    rng: random.Random,
    ex: PositiveTriple,
    negative_type: str,
    pools: Dict[str, object],
    used_negative_pairs: Set[Tuple[str, str]],
    max_attempts: int,
    max_tail_similarity: float,
    min_tail_similarity_for_hard: float,
) -> Tuple[Optional[str], str, str, str, float, str]:
    pool = candidate_tail_pool(negative_type, ex, pools)
    if not pool:
        return None, "empty_pool", ex.relation, "", 0.0, ""

    positive_pairs: Set[Tuple[str, str]] = pools["positive_pairs"]

    for _ in range(max_attempts):
        candidate_tail = rng.choice(pool)
        if candidate_tail == ex.tail:
            continue
        if (ex.head, candidate_tail) in positive_pairs:
            continue
        if (ex.head, candidate_tail) in used_negative_pairs:
            continue
            
        if is_paraphrase(ex.head, candidate_tail):
            continue
            
        sim = jaccard(ex.tail, candidate_tail)
        if sim > max_tail_similarity:
            continue
        if negative_type in {"same_relation", "same_group", "relation_confusion"} and sim < min_tail_similarity_for_hard:
            continue
        if negative_type == "relation_confusion":
            cand_candidates = CONFUSION_NEIGHBORS_IN_INVENTORY.get(ex.relation, [])
            candidate_relation = rng.choice(cand_candidates) if cand_candidates else ex.relation
        else:
            candidate_relation = ex.relation
        return candidate_tail, "ok", candidate_relation, relation_schema_status(candidate_relation, ex.head, candidate_tail), sim, ""
    return None, "max_attempts", ex.relation, "", 0.0, ""

def sample_graph_path_negative(
    rng: random.Random,
    ex: PositiveTriple,
    graph_candidates_by_head: Dict[str, List[Tuple[str, str, str, str]]],
    pools: Dict[str, object],
    used_negative_pairs: Set[Tuple[str, str]],
    max_attempts: int,
    schema_policy: str = "mismatch_only",
) -> Tuple[Optional[str], str, str, str, str, str, str]:
    """Sample a 2-hop graph-path hard negative.

    schema_policy:
      - "mismatch_only" (default): only accept a 2-hop composition as NoLink when its
        candidate relation is schema-INCOMPATIBLE with the head/tail roles. A schema-
        compatible 2-hop composition (e.g. <event> --xWant--> <state> --xEffect--> ...)
        is a *plausible missing edge*, i.e. exactly the kind of edge densification wants
        to ADD. Labeling it NoLink teaches the model to reject good completions, so we
        refuse to emit it here (it is routed to the completion-candidate pool instead).
      - "any": legacy behavior, accept the first non-colliding candidate regardless of
        schema status. Not recommended for a densification dataset.
    """
    positive_pairs: Set[Tuple[str, str]] = pools["positive_pairs"]
    candidates = graph_candidates_by_head.get(ex.head, [])
    if not candidates:
        return None, "empty_pool", ex.relation, "", "", "", ""
    for _ in range(max_attempts):
        tail, cand_rel, path_rels, intermediate = rng.choice(candidates)
        if tail == ex.tail:
            continue
        if (ex.head, tail) in positive_pairs:
            continue
        if (ex.head, tail) in used_negative_pairs:
            continue
            
        if is_paraphrase(ex.head, tail):
            continue
            
        status = relation_schema_status(cand_rel, ex.head, tail)
        if schema_policy == "mismatch_only" and not is_schema_mismatch(status):
            continue
        notes = "2hop_schema_mismatch_negative" if is_schema_mismatch(status) else "2hop_graph_candidate"
        return tail, "ok", cand_rel, status, path_rels, intermediate, notes
    reason = "no_schema_mismatch_candidate" if schema_policy == "mismatch_only" else "max_attempts"
    return None, reason, ex.relation, "", "", "", ""

def collect_uncertain_graph_candidates(
    split: str,
    graph_candidates_by_head: Dict[str, List[Tuple[str, str, str, str]]],
    pools: Dict[str, object],
    max_per_split: int,
) -> List[Dict[str, str]]:
    """Schema-COMPATIBLE 2-hop compositions that are not already positive edges.

    These are the densification candidate edges (Dense-ATOMIC style). They are NOT used
    as training negatives. They are written to completion_candidates_<split>.csv so a
    verifier/LLM can later decide which become new positive edges and which become
    confident NoLink negatives.
    """
    positive_pairs: Set[Tuple[str, str]] = pools["positive_pairs"]
    positive_triples: Set[Tuple[str, str, str]] = pools["positive_triples"]
    seen: Set[Tuple[str, str, str]] = set()
    out: List[Dict[str, str]] = []
    for head, cands in graph_candidates_by_head.items():
        for tail, cand_rel, path_rels, intermediate in cands:
            if head == tail:
                continue
            if (head, tail) in positive_pairs:
                continue
            if (head, cand_rel, tail) in positive_triples:
                continue
                
            if is_paraphrase(head, tail):
                continue
                
            status = relation_schema_status(cand_rel, head, tail)
            if is_schema_mismatch(status):
                continue
            key = (head, cand_rel, tail)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "split": split,
                "head": head,
                "candidate_relation": cand_rel,
                "tail": tail,
                "path_relations": path_rels,
                "intermediate": intermediate,
                "schema_status": status,
                "relation_group": relation_group(cand_rel),
                "tail_similarity": "",
                "candidate_source": "split_local_2hop_graph",
                "verification_label": "",
            })
            if max_per_split and len(out) >= max_per_split:
                return out
    return out

def row_positive(split: str, ex: PositiveTriple, labels_by_pair: Dict[Tuple[str, str], Set[str]]) -> Dict[str, str]:
    labels = sorted(labels_by_pair[(ex.head, ex.tail)], key=RELATION_INDEX.__getitem__)
    return {
        "split": split,
        "head": ex.head,
        "tail": ex.tail,
        "label": ex.relation,
        "labels": "|".join(labels),
        "negative_type": "positive",
        "source_relation": ex.relation,
        "source_row_id": ex.row_id,
        "candidate_relation": ex.relation,
        "candidate_source": "gold_positive",
        "candidate_strategy": "gold_positive",
        "path_relations": "",
        "intermediate": "",
        "schema_status": relation_schema_status(ex.relation, ex.head, ex.tail),
        "relation_group": relation_group(ex.relation),
        "hardness": "positive",
        "tail_similarity": "1.000000",
        "notes": "",
    }

def row_negative(
    split: str,
    ex: PositiveTriple,
    tail: str,
    negative_type: str,
    candidate_relation: str,
    candidate_source: str,
    candidate_strategy: str,
    schema_status: str,
    hardness: str,
    tail_similarity: float = 0.0,
    path_relations: str = "",
    intermediate: str = "",
    notes: str = "",
) -> Dict[str, str]:
    return {
        "split": split,
        "head": ex.head,
        "tail": tail,
        "label": NO_LINK,
        "labels": NO_LINK,
        "negative_type": negative_type,
        "source_relation": ex.relation,
        "source_row_id": ex.row_id,
        "candidate_relation": candidate_relation,
        "candidate_source": candidate_source,
        "candidate_strategy": candidate_strategy,
        "path_relations": path_relations,
        "intermediate": intermediate,
        "schema_status": schema_status,
        "relation_group": relation_group(candidate_relation),
        "hardness": hardness,
        "tail_similarity": f"{tail_similarity:.6f}",
        "notes": notes,
    }

def build_split_rows(
    *,
    split: str,
    triples: List[PositiveTriple],
    active_relations: Sequence[str],
    neg_per_positive: int,
    negative_mix: Sequence[Tuple[str, float]],
    seed: int,
    max_attempts: int,
    max_tail_similarity: float,
    min_tail_similarity_for_hard: float,
    graph_max_paths_per_head: int,
    graph_path_schema_policy: str = "mismatch_only",
    max_uncertain_candidates: int = 0,
) -> Tuple[List[Dict[str, str]], Counter, Dict[Tuple[str, str], Set[str]], List[Dict[str, str]]]:
    rng = random.Random(seed)
    stats = Counter()
    pools = build_pools(triples)
    labels_by_pair: Dict[Tuple[str, str], Set[str]] = pools["labels_by_pair"]
    graph_candidates_by_head = build_graph_path_candidates(triples, active_relations, graph_max_paths_per_head, seed=seed + 9000)

    rows: List[Dict[str, str]] = []
    used_negative_pairs: Set[Tuple[str, str]] = set()

    for ex in tqdm(triples, desc=f"[{split}] Adding Positives", leave=False):
        rows.append(row_positive(split, ex, labels_by_pair))
        stats["positive_rows"] += 1

    stats["multi_relation_pairs"] = sum(1 for labels in labels_by_pair.values() if len(labels) > 1)

    for ex in tqdm(triples, desc=f"[{split}] Sampling Negatives", leave=False):
        for _ in range(neg_per_positive):
            negative_type = weighted_choice(rng, negative_mix)

            if negative_type in {"same_relation", "same_group", "relation_confusion", "random"}:
                tail, reason, cand_rel, schema_status, sim, notes = sample_corruption_negative(
                    rng=rng,
                    ex=ex,
                    negative_type=negative_type,
                    pools=pools,
                    used_negative_pairs=used_negative_pairs,
                    max_attempts=max_attempts,
                    max_tail_similarity=max_tail_similarity,
                    min_tail_similarity_for_hard=min_tail_similarity_for_hard,
                )
                if tail is None:
                    stats[f"negative_failed_{negative_type}_{reason}"] += 1
                    continue
                used_negative_pairs.add((ex.head, tail))
                hardness = "easy" if negative_type == "random" else "medium" if negative_type in {"same_relation", "same_group"} else "hard"
                rows.append(row_negative(
                    split, ex, tail,
                    negative_type=negative_type,
                    candidate_relation=cand_rel,
                    candidate_source="tail_corruption",
                    candidate_strategy=negative_type,
                    schema_status=schema_status,
                    hardness=hardness,
                    tail_similarity=sim,
                    notes=notes,
                ))
                stats[f"negative_rows_{negative_type}"] += 1
                stats["negative_rows"] += 1
                continue

            if negative_type == "schema_mismatch":
                proposal = propose_schema_mismatch(rng, ex, pools, active_relations)
                if proposal is None:
                    stats["negative_failed_schema_mismatch_empty_pool"] += 1
                    continue
                tail, cand_rel, schema_status, notes = proposal
                if (ex.head, tail) in pools["positive_pairs"] or (ex.head, tail) in used_negative_pairs:
                    stats["negative_failed_schema_mismatch_collision"] += 1
                    continue
                used_negative_pairs.add((ex.head, tail))
                rows.append(row_negative(
                    split, ex, tail,
                    negative_type="schema_mismatch",
                    candidate_relation=cand_rel,
                    candidate_source="schema_mismatch",
                    candidate_strategy=notes,
                    schema_status=schema_status,
                    hardness="hard",
                    tail_similarity=jaccard(ex.tail, tail),
                    notes=notes,
                ))
                stats["negative_rows_schema_mismatch"] += 1
                stats["negative_rows"] += 1
                continue

            if negative_type == "graph_path":
                tail, reason, cand_rel, schema_status, path_rels, intermediate, notes = sample_graph_path_negative(
                    rng=rng,
                    ex=ex,
                    graph_candidates_by_head=graph_candidates_by_head,
                    pools=pools,
                    used_negative_pairs=used_negative_pairs,
                    max_attempts=max_attempts,
                    schema_policy=graph_path_schema_policy,
                )
                if tail is None:
                    stats[f"negative_failed_graph_path_{reason}"] += 1
                    fb_tail, fb_reason, fb_rel, fb_status, fb_sim, fb_notes = sample_corruption_negative(
                        rng=rng,
                        ex=ex,
                        negative_type="relation_confusion",
                        pools=pools,
                        used_negative_pairs=used_negative_pairs,
                        max_attempts=max_attempts,
                        max_tail_similarity=max_tail_similarity,
                        min_tail_similarity_for_hard=min_tail_similarity_for_hard,
                    )
                    if fb_tail is None:
                        stats["negative_failed_graph_path_fallback_failed"] += 1
                        continue
                    used_negative_pairs.add((ex.head, fb_tail))
                    rows.append(row_negative(
                        split, ex, fb_tail,
                        negative_type="relation_confusion",
                        candidate_relation=fb_rel,
                        candidate_source="tail_corruption",
                        candidate_strategy="relation_confusion_graph_path_fallback",
                        schema_status=fb_status,
                        hardness="hard",
                        tail_similarity=fb_sim,
                        notes="graph_path_fallback",
                    ))
                    stats["negative_rows_relation_confusion"] += 1
                    stats["negative_rows_graph_path_fallback"] += 1
                    stats["negative_rows"] += 1
                    continue
                used_negative_pairs.add((ex.head, tail))
                rows.append(row_negative(
                    split, ex, tail,
                    negative_type="graph_path",
                    candidate_relation=cand_rel,
                    candidate_source="split_local_2hop_graph",
                    candidate_strategy="2hop_graph_path",
                    schema_status=schema_status,
                    hardness="hard",
                    tail_similarity=jaccard(ex.tail, tail),
                    path_relations=path_rels,
                    intermediate=intermediate,
                    notes=notes,
                ))
                stats["negative_rows_graph_path"] += 1
                stats["negative_rows"] += 1
                continue

            raise ValueError(f"Unhandled negative_type: {negative_type}")

    rng.shuffle(rows)
    uncertain_candidates: List[Dict[str, str]] = []
    if max_uncertain_candidates and max_uncertain_candidates > 0:
        uncertain_candidates = collect_uncertain_graph_candidates(
            split=split,
            graph_candidates_by_head=graph_candidates_by_head,
            pools=pools,
            max_per_split=max_uncertain_candidates,
        )
    stats["total_rows"] = len(rows)
    stats["unique_positive_pairs"] = len(labels_by_pair)
    stats["graph_heads_with_2hop_candidates"] = sum(1 for v in graph_candidates_by_head.values() if v)
    stats["graph_2hop_candidates_cached"] = sum(len(v) for v in graph_candidates_by_head.values())
    stats["uncertain_completion_candidates"] = len(uncertain_candidates)
    return rows, stats, labels_by_pair, uncertain_candidates

def cross_split_diagnostics(labels_by_pair_by_split: Dict[str, Dict[Tuple[str, str], Set[str]]]) -> Dict[str, int]:
    diagnostics = Counter()
    splits = list(labels_by_pair_by_split.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            pairs_a = set(labels_by_pair_by_split[a])
            pairs_b = set(labels_by_pair_by_split[b])
            overlap = pairs_a & pairs_b
            diagnostics[f"positive_pair_overlap_{a}_{b}"] = len(overlap)
            relation_conflicts = 0
            for pair in overlap:
                if labels_by_pair_by_split[a][pair] != labels_by_pair_by_split[b][pair]:
                    relation_conflicts += 1
            diagnostics[f"positive_pair_relation_conflict_{a}_{b}"] = relation_conflicts
    return dict(diagnostics)

def write_csv(rows: List[Dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

def sample_human_subset(
    test_rows: List[Dict[str, str]],
    active_relations: Sequence[str],
    per_relation: int,
    per_negative_type: int,
    seed: int,
) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    rows_by_label: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    rows_by_negative_type: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in test_rows:
        rows_by_label[row["label"]].append(row)
        if row["label"] == NO_LINK:
            rows_by_negative_type[row["negative_type"]].append(row)

    subset: List[Dict[str, str]] = []
    for rel in active_relations:
        bucket = list(rows_by_label.get(rel, []))
        rng.shuffle(bucket)
        subset.extend(bucket[:min(per_relation, len(bucket))])

    for neg_type, bucket in rows_by_negative_type.items():
        bucket = list(bucket)
        rng.shuffle(bucket)
        subset.extend(bucket[:min(per_negative_type, len(bucket))])

    rng.shuffle(subset)
    out = []
    for idx, row in enumerate(subset, start=1):
        new_row = dict(row)
        new_row["annotation_id"] = f"completion-v2-{idx:06d}"
        out.append(new_row)
    return out

def write_human_subset(rows: List[Dict[str, str]], path: Path) -> None:
    fields = ["annotation_id"] + OUTPUT_FIELDS
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def count_by(rows: List[Dict[str, str]], field: str) -> Dict[str, int]:
    return dict(Counter(row.get(field, "") for row in rows))

def _build_split_worker(kwargs: Dict[str, object]):
    """OPT: worker top-level (picklable) để chạy build_split_rows cho từng split
    trong process riêng. Mỗi split có RNG seed riêng và dữ liệu độc lập, nên chạy
    song song cho kết quả identical với chạy tuần tự."""
    split = kwargs["split"]
    result = build_split_rows(**kwargs)
    return split, result

def main() -> None:
    parser = argparse.ArgumentParser(description="Build Dense-ATOMIC2020 KG-completion-aware predictor dataset V2.")
    parser.add_argument("--input_dir", type=Path, default=Path("data/normalize"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/predictor_v2_completion"))
    parser.add_argument("--exclude_relations", type=str, default="Causes,xReason", help="Comma-separated relations to exclude from active training labels.")
    parser.add_argument("--neg_per_positive", type=int, default=3)
    parser.add_argument(
        "--negative_mix",
        type=str,
        default="same_relation=0.15,same_group=0.15,relation_confusion=0.25,schema_mismatch=0.25,graph_path=0.20,random=0.00",
        help="Mixture for NoLink generation.",
    )
    parser.add_argument("--max_attempts", type=int, default=80)
    parser.add_argument("--max_tail_similarity", type=float, default=0.90)
    parser.add_argument("--min_tail_similarity_for_hard", type=float, default=0.0)
    parser.add_argument("--graph_max_paths_per_head", type=int, default=50)
    parser.add_argument(
        "--graph_path_schema_policy",
        choices=["mismatch_only", "any"],
        default="mismatch_only",
        help="mismatch_only (default): only schema-incompatible 2-hop compositions become NoLink negatives; schema-compatible ones are treated as uncertain missing edges. any: legacy behavior.",
    )
    parser.add_argument(
        "--max_completion_candidates_per_split",
        type=int,
        default=200000,
        help="Cap on schema-compatible 2-hop densification candidates written to completion_candidates_<split>.csv. Set 0 to disable emitting them.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--jobs", type=int, default=min(3, os.cpu_count() or 1),
        help="Số process chạy song song các split (train/val/test độc lập, seed riêng -> output identical). Đặt 1 để chạy tuần tự như cũ.",
    )
    parser.add_argument("--human_per_relation", type=int, default=150)
    parser.add_argument("--human_per_negative_type", type=int, default=400)
    args = parser.parse_args()

    if args.neg_per_positive < 0:
        raise ValueError("--neg_per_positive must be >= 0")

    exclude_relations = split_csv_set(args.exclude_relations)
    active_relations = [r for r in ATOMIC2020_RELATIONS if r not in exclude_relations]
    negative_mix = parse_negative_mix(args.negative_mix)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    split_triples: Dict[str, List[PositiveTriple]] = {}
    read_report: Dict[str, Dict[str, int]] = {}
    for split, filename in SPLIT_FILES.items():
        normalized_path = args.input_dir / filename
        triples, stats = read_normalized_split(normalized_path, split, exclude_relations=exclude_relations)
        split_triples[split] = triples
        read_report[split] = dict(stats)

    rows_by_split: Dict[str, List[Dict[str, str]]] = {}
    build_report: Dict[str, Dict[str, int]] = {}
    labels_by_pair_by_split: Dict[str, Dict[Tuple[str, str], Set[str]]] = {}
    uncertain_by_split: Dict[str, List[Dict[str, str]]] = {}

    split_kwargs = [
        dict(
            split=split,
            triples=split_triples[split],
            active_relations=active_relations,
            neg_per_positive=args.neg_per_positive,
            negative_mix=negative_mix,
            seed=args.seed + {"train": 0, "val": 1000, "test": 2000}[split],
            max_attempts=args.max_attempts,
            max_tail_similarity=args.max_tail_similarity,
            min_tail_similarity_for_hard=args.min_tail_similarity_for_hard,
            graph_max_paths_per_head=args.graph_max_paths_per_head,
            graph_path_schema_policy=args.graph_path_schema_policy,
            max_uncertain_candidates=args.max_completion_candidates_per_split,
        )
        for split in ["train", "val", "test"]
    ]

    if args.jobs > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.jobs, 3)) as pool:
            for split, (rows, stats, labels_by_pair, uncertain) in pool.map(_build_split_worker, split_kwargs):
                rows_by_split[split] = rows
                build_report[split] = dict(stats)
                labels_by_pair_by_split[split] = labels_by_pair
                uncertain_by_split[split] = uncertain
    else:
        for kwargs in split_kwargs:
            split, (rows, stats, labels_by_pair, uncertain) = _build_split_worker(kwargs)
            rows_by_split[split] = rows
            build_report[split] = dict(stats)
            labels_by_pair_by_split[split] = labels_by_pair
            uncertain_by_split[split] = uncertain

    write_csv(rows_by_split["train"], args.output_dir / "train.csv")
    write_csv(rows_by_split["val"], args.output_dir / "val.csv")
    write_csv(rows_by_split["test"], args.output_dir / "test.csv")

    candidate_calib_counts: Dict[str, object] = {}
    for split in ["val", "test"]:
        cand = [r for r in rows_by_split[split]
                if r.get("label") != NO_LINK or r.get("negative_type") == "graph_path"]
        write_csv(cand, args.output_dir / f"{split}_candidate.csv")
        n_pos = sum(1 for r in cand if r.get("label") != NO_LINK)
        candidate_calib_counts[split] = {"rows": len(cand), "positives": n_pos,
                                         "graph_path_nolink": len(cand) - n_pos}
        print(f"[OK] wrote {args.output_dir / f'{split}_candidate.csv'} "
              f"rows={len(cand):,} (pos={n_pos:,}, graph_path_NoLink={len(cand)-n_pos:,})")

    label_map = {NO_LINK: 0}
    label_map.update({rel: idx + 1 for idx, rel in enumerate(active_relations)})
    with (args.output_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    human_subset = sample_human_subset(
        rows_by_split["test"],
        active_relations=active_relations,
        per_relation=args.human_per_relation,
        per_negative_type=args.human_per_negative_type,
        seed=args.seed + 3000,
    )
    write_human_subset(human_subset, args.output_dir / "test_human_llm_subset.csv")

    completion_candidate_fields = [
        "split", "head", "candidate_relation", "tail", "path_relations", "intermediate",
        "schema_status", "relation_group", "tail_similarity", "candidate_source", "verification_label",
    ]
    completion_candidate_counts: Dict[str, int] = {}
    for split, cand_rows in uncertain_by_split.items():
        path = args.output_dir / f"completion_candidates_{split}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=completion_candidate_fields)
            writer.writeheader()
            writer.writerows(cand_rows)
        completion_candidate_counts[split] = len(cand_rows)
        print(f"[OK] wrote {path} rows={len(cand_rows):,}")

    report = {
        "description": "KG-completion-aware pair-based predictor dataset for <head, tail> -> NoLink or ATOMIC2020 relation.",
        "design_principles": {
            "task": "same as current model: <head, tail> -> NoLink or relation",
            "no_previous_model_predictions": True,
            "split_isolation": "all negatives are generated split-locally",
            "hard_negative_sources": [name for name, _ in negative_mix],
            "candidate_relation_metadata": "included for analysis/routing, not required as model input",
        },
        "args": {
            "input_dir": str(args.input_dir),
            "output_dir": str(args.output_dir),
            "exclude_relations": sorted(exclude_relations),
            "active_relations": active_relations,
            "neg_per_positive": args.neg_per_positive,
            "negative_mix": args.negative_mix,
            "max_attempts": args.max_attempts,
            "max_tail_similarity": args.max_tail_similarity,
            "min_tail_similarity_for_hard": args.min_tail_similarity_for_hard,
            "graph_max_paths_per_head": args.graph_max_paths_per_head,
            "graph_path_schema_policy": args.graph_path_schema_policy,
            "max_completion_candidates_per_split": args.max_completion_candidates_per_split,
            "seed": args.seed,
        },
        "read_report": read_report,
        "build_report": build_report,
        "output_label_counts": {split: count_by(rows, "label") for split, rows in rows_by_split.items()},
        "negative_type_counts": {split: count_by(rows, "negative_type") for split, rows in rows_by_split.items()},
        "candidate_relation_counts": {split: count_by(rows, "candidate_relation") for split, rows in rows_by_split.items()},
        "schema_status_counts": {split: count_by(rows, "schema_status") for split, rows in rows_by_split.items()},
        "cross_split_diagnostics": cross_split_diagnostics(labels_by_pair_by_split),
        "completion_candidate_counts": completion_candidate_counts,
        "candidate_calibration_counts": candidate_calib_counts,
        "label_map": label_map,
        "human_subset": {
            "path": str(args.output_dir / "test_human_llm_subset.csv"),
            "num_rows": len(human_subset),
            "label_counts": dict(Counter(row["label"] for row in human_subset)),
            "negative_type_counts": dict(Counter(row["negative_type"] for row in human_subset if row["label"] == NO_LINK)),
        },
    }
    with (args.output_dir / "report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[OK] active relations: {len(active_relations)} -> {active_relations}")
    print(f"[OK] wrote {args.output_dir / 'train.csv'} rows={len(rows_by_split['train']):,}")
    print(f"[OK] wrote {args.output_dir / 'val.csv'} rows={len(rows_by_split['val']):,}")
    print(f"[OK] wrote {args.output_dir / 'test.csv'} rows={len(rows_by_split['test']):,}")
    print(f"[OK] wrote {args.output_dir / 'test_human_llm_subset.csv'} rows={len(human_subset):,}")
    print(f"[OK] wrote {args.output_dir / 'label_map.json'}")
    print(f"[OK] wrote {args.output_dir / 'report.json'}")

if __name__ == "__main__":
    main()
