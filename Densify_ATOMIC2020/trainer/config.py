from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

DEFAULT_MODEL_BY_SIZE = {
    "base": "answerdotai/ModernBERT-base",
    "large": "answerdotai/ModernBERT-large",
}

DEFAULT_LABELS = [
    "NoLink",
    "ObjectUse", "AtLocation", "MadeUpOf", "HasProperty",
    "Desires", "NotDesires", "CapableOf", "isFilledBy",
    "IsAfter", "HasSubEvent", "IsBefore", "HinderedBy",
    "Causes", "xReason",
    "xNeed", "xAttr", "xEffect", "xReact",
    "xWant", "xIntent", "oEffect", "oReact", "oWant",
]

DEFAULT_ISOLATED_RARE_RELATIONS = "Causes,xReason"

DEFAULT_RELATION_GROUPS = (
    "IsBefore,IsAfter,HasSubEvent,HinderedBy"
    "|xIntent,xWant,xNeed"
    "|xReact,xAttr,xEffect"
    "|oEffect,oWant,oReact"
    "|ObjectUse,AtLocation,MadeUpOf,HasProperty,Desires,NotDesires,CapableOf,isFilledBy"
)

@dataclass
class ScoringTrainingConfig:
    train_file: str = "data/predictor/train.csv"
    val_file: str = "data/predictor/val.csv"
    test_file: str = "data/predictor/test.csv"
    label_map_file: str = "data/predictor/label_map.json"
    checkpoint_dir: str = "checkpoints/scoring_modernbert_base_21rel_open_set"

    model_size: Literal["base", "large"] = "base"
    model_name: str | None = None
    max_length: int = 128
    pooling: Literal["cls", "mean"] = "cls"
    dropout: float = 0.1
    scoring_dim: int | None = None
    normalize_pair_embedding: bool = False
    trust_remote_code: bool = False
    gradient_checkpointing: bool = False

    loss_type: Literal["bce", "ce", "open_set", "hybrid"] = "bce"
    label_smoothing: float = 0.0
    use_pos_weight: bool = False
    max_pos_weight: float = 8.0
    pos_weight_strategy: Literal["inverse", "relation_aware"] = "relation_aware"
    relation_weight_base: float = 3.0
    relation_weight_alpha: float = 0.35
    relation_weight_min: float = 1.5
    relation_weight_max: float = 8.0

    open_set_known_weight: float = 1.0
    open_set_known_margin: float = 1.0
    open_set_unknown_weight: float = 0.25
    open_set_unknown_margin: float = -1.0
    open_set_inference_threshold: float = 0.0
    open_set_score_scale: float = 16.0
    open_set_learnable_scale: bool = True
    open_set_use_relation_weights: bool = False

    hybrid_relation_ce_weight: float = 1.0
    hybrid_gate_weight: float = 1.0
    hybrid_contrastive_weight: float = 0.0
    hybrid_contrastive_temperature: float = 0.1
    hybrid_arcface_margin: float = 0.2
    hybrid_arcface_scale: float = 20.0
    hybrid_learnable_scale: bool = False
    hybrid_gate_threshold: float = 0.5
    hybrid_gate_pos_weight: float = 1.0
    hybrid_gate_hidden: int = 0

    hybrid_ood_mode: Literal["none", "entropy", "margin"] = "none"
    hybrid_ood_weight: float = 0.0
    hybrid_ood_margin: float = 0.1
    hybrid_group_margin_weight: float = 0.0
    hybrid_group_use_arcface: bool = True
    hybrid_proto_sep_weight: float = 0.0
    hybrid_proto_sep_margin: float = 0.0
    hybrid_relation_groups: str = DEFAULT_RELATION_GROUPS
    hybrid_logit_adjust_tau: float = 0.0

    hybrid_margin_warmup_epochs: float = 0.0
    hybrid_supcon_include_nolink: bool = True
    hybrid_unknown_sep_weight: float = 0.0
    hybrid_unknown_sep_margin: float = 0.4

    train_batch_size: int = 32
    val_batch_size: int = 64
    learning_rate: float = 2e-5
    head_learning_rate: float | None = None
    weight_decay: float = 0.01
    max_epochs: int = 5
    warmup_ratio: float = 0.06
    gradient_clip_val: float = 1.0
    gradient_accumulation_steps: int = 1
    num_workers: int = 4
    precision: str = "16-mixed"
    seed: int = 42

    exclude_labels: str = DEFAULT_ISOLATED_RARE_RELATIONS
    no_link_label: str = "NoLink"

    subset_ratio: float = 1.0
    val_subset_ratio: float = 1.0
    balanced_sampling: bool = False
    sampling_mode: Literal["none", "cap"] = "cap"
    relation_cap: int = 50_000
    no_link_to_positive_ratio: float = 1.5

    def finalize(self):
        if self.model_name is None:
            self.model_name = DEFAULT_MODEL_BY_SIZE[self.model_size]
        if self.head_learning_rate is None:
            self.head_learning_rate = self.learning_rate * 5.0
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        return self

