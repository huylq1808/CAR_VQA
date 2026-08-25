from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict
from typing import Any

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import DEFAULT_ISOLATED_RARE_RELATIONS, ScoringTrainingConfig

try:
    torch.serialization.add_safe_globals([ScoringTrainingConfig])
except Exception:
    pass

from dataset import (
    PairScoringDataset,
    build_balanced_sampler,
    build_pair_collate_fn,
    compute_bce_pos_weight,
    compute_relation_aware_pos_weight,
    compute_open_set_relation_class_weight,
    filter_and_reindex_label_map,
    load_label_map,
    parse_label_list,
    save_label_map,
)
from model import PairRelationScoringModel

def _check_fraction(name: str, value: float) -> float:
    value = float(value)
    if not (0.0 < value <= 1.0):
        raise ValueError(f"{name} must be in (0, 1]. Got: {value}")
    return value

def parse_args():
    parser = argparse.ArgumentParser(description="Train Dense-ATOMIC2020 unified pair-relation scoring predictor")
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--val_file", default=None)
    parser.add_argument("--test_file", default=None)
    parser.add_argument("--label_map_file", default=None)
    parser.add_argument("--checkpoint_dir", default=None)

    parser.add_argument("--model_size", choices=["base", "large"], default="base")
    parser.add_argument("--model_name", default=None, help="Overrides --model_size. Example: answerdotai/ModernBERT-large")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--scoring_dim", type=int, default=None)
    parser.add_argument("--normalize_pair_embedding", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")

    parser.add_argument("--loss", choices=["bce", "ce", "open_set", "hybrid"], default="bce", help="open_set = score positive relations only, NoLink by rejection. hybrid = learned BCE link gate + ArcFace cosine relation head (recommended).")
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--use_pos_weight", action="store_true", help="For BCE: enable pos_weight.")
    parser.add_argument("--pos_weight_strategy", choices=["inverse", "relation_aware"], default="relation_aware")
    parser.add_argument("--max_pos_weight", type=float, default=8.0, help="Cap for inverse pos_weight; also kept in config for reporting.")
    parser.add_argument("--relation_weight_base", type=float, default=3.0)
    parser.add_argument("--relation_weight_alpha", type=float, default=0.35)
    parser.add_argument("--relation_weight_min", type=float, default=1.5)
    parser.add_argument("--relation_weight_max", type=float, default=8.0)

    parser.add_argument("--open_set_known_weight", type=float, default=1.0, help="Weight for positive accept-margin loss in open_set mode.")
    parser.add_argument("--open_set_known_margin", type=float, default=1.0, help="Target true-relation score margin for positive samples in open_set mode.")
    parser.add_argument("--open_set_unknown_weight", type=float, default=0.25, help="Weight for NoLink reject loss in open_set mode.")
    parser.add_argument("--open_set_unknown_margin", type=float, default=-1.0, help="Max relation score margin for NoLink samples in open_set mode.")
    parser.add_argument("--open_set_inference_threshold", type=float, default=0.0)
    parser.add_argument("--open_set_score_scale", type=float, default=16.0)
    parser.add_argument("--open_set_fixed_scale", action="store_true", help="Disable learnable score scale in open_set mode.")
    parser.add_argument("--open_set_relation_weights", action="store_true", help="Enable relation-aware CE class weights in open_set mode. Default is off for stability.")
    parser.add_argument("--no_open_set_relation_weights", action="store_true", help="Explicitly disable relation-aware CE class weights in open_set mode.")

    parser.add_argument("--hybrid_relation_ce_weight", type=float, default=1.0)
    parser.add_argument("--hybrid_gate_weight", type=float, default=1.0)
    parser.add_argument("--hybrid_contrastive_weight", type=float, default=0.0, help="SupCon auxiliary weight; 0 = off. Enable (e.g. 0.5) after gate+CE are stable.")
    parser.add_argument("--hybrid_contrastive_temperature", type=float, default=0.1)
    parser.add_argument("--hybrid_arcface_margin", type=float, default=0.2, help="Additive angular margin in radians. 0 = plain cosine CE.")
    parser.add_argument("--hybrid_arcface_scale", type=float, default=20.0, help="Fixed softmax scale for the relation head.")
    parser.add_argument("--hybrid_learnable_scale", action="store_true", help="Allow the relation-head scale to be learned (NOT recommended).")
    parser.add_argument("--hybrid_gate_threshold", type=float, default=0.5, help="Link accepted iff sigmoid(gate) >= threshold. Calibrate on val at eval time.")
    parser.add_argument("--hybrid_gate_pos_weight", type=float, default=1.0, help="BCE pos_weight on the link class; raise >1 to favor link recall.")
    parser.add_argument("--hybrid_gate_hidden", type=int, default=0, help="0 = linear gate; >0 = one hidden layer of this width.")
    parser.add_argument("--hybrid_relation_weights", action="store_true", help="Use relation-aware CE class weights for the ArcFace head (default off).")
    parser.add_argument("--hybrid_ood_mode", choices=["none", "entropy", "margin"], default="none",
                        help="Use NoLink as OOD for the typing head: entropy (uniform-softmax) or margin (cap best cosine).")
    parser.add_argument("--hybrid_ood_weight", type=float, default=0.0)
    parser.add_argument("--hybrid_ood_margin", type=float, default=0.1)
    parser.add_argument("--hybrid_group_margin_weight", type=float, default=0.0,
                        help="Weight of the in-group CE among near-synonym relations.")
    parser.add_argument("--no_hybrid_group_arcface", action="store_true",
                        help="Disable angular margin inside the group CE (use plain scaled cosine).")
    parser.add_argument("--hybrid_proto_sep_weight", type=float, default=0.0,
                        help="Weight of the within-group prototype separation regularizer.")
    parser.add_argument("--hybrid_proto_sep_margin", type=float, default=0.0)
    parser.add_argument("--hybrid_relation_groups", default=None,
                        help="Override relation families (groups '|'-separated, relations ','-separated).")
    parser.add_argument("--hybrid_logit_adjust_tau", type=float, default=0.0,
                        help="Logit adjustment strength for rare relations (Menon et al.); 0=off, ~1.0 standard.")
    parser.add_argument("--hybrid_margin_warmup_epochs", type=float, default=0.0,
                        help="ArcFace margin warmup: ramp margin 0->target over the first N epochs (0=off, legacy).")
    parser.add_argument("--hybrid_supcon_positives_only", action="store_true",
                        help="SupCon on positives only (drop the NoLink bucket). Pair with --hybrid_unknown_sep_weight.")
    parser.add_argument("--hybrid_unknown_sep_weight", type=float, default=0.0,
                        help="One-sided unknown-separation: push NoLink z away from detached positive z. 0=off; try 0.2.")
    parser.add_argument("--hybrid_unknown_sep_margin", type=float, default=0.4,
                        help="Cos margin for unknown-separation. Keep >=0.4 when negative mix has graph-path hard negatives.")
    parser.add_argument("--hybrid_graph_context_weight", type=float, default=0.0,
                        help="Graph-context relation prior weight (C3); 0=off. Disambiguates near-synonyms via head/tail relational profile.")
    parser.add_argument("--hybrid_graph_context_hidden", type=int, default=64)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--precision", default="16-mixed", choices=["16-mixed", "bf16-mixed", "32"])
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--train_fraction", type=float, default=None, help="Fraction of the sampled train set to use. Default 1.0. Use 0.xxx for quick tests.")
    parser.add_argument("--subset", type=float, default=None, help="Deprecated alias for --train_fraction.")
    parser.add_argument("--val_fraction", type=float, default=None, help="Fraction of val.csv after label exclusion. Default 1.0.")
    parser.add_argument("--val_subset", type=float, default=None, help="Deprecated alias for --val_fraction.")
    parser.add_argument("--test_fraction", type=float, default=1.0, help="Fraction of test.csv after label exclusion when --run_test is enabled.")

    parser.add_argument(
        "--exclude_labels",
        default=DEFAULT_ISOLATED_RARE_RELATIONS,
        help="Comma-separated labels removed from this training run. Default: Causes,xReason. Pass '' to train all labels.",
    )

    parser.add_argument("--sampling_mode", choices=["none", "cap"], default="cap", help="cap = downsample frequent relations at CSV-load time.")
    parser.add_argument("--relation_cap", type=int, default=50_000, help="Max rows kept for each positive relation when --sampling_mode cap.")
    parser.add_argument(
        "--no_link_to_positive_ratio",
        type=float,
        default=1.5,
        help="Max NoLink rows after relation capping = sampled_positive_rows * ratio. Use 2.0 for a more precision-conservative run.",
    )
    parser.add_argument("--relation_floor", type=int, default=0,
                        help="v3: upsample (with replacement) each positive relation to at least this many rows per epoch. 0=off.")
    parser.add_argument("--sampler", choices=["none", "balanced"], default="none", help="Optional WeightedRandomSampler ablation. Usually keep none with --sampling_mode cap.")
    parser.add_argument("--balanced_sampling", dest="balanced_sampling_legacy", action="store_true", help="Legacy alias for --sampler balanced.")
    parser.add_argument("--no_balanced_sampling", dest="no_balanced_sampling_legacy", action="store_true", help="Legacy alias for --sampler none.")

    parser.add_argument("--accelerator", default="auto", choices=["auto", "gpu", "cpu", "cuda", "mps"])
    parser.add_argument("--devices", default="1")
    parser.add_argument("--monitor", default="val/kgc_macro_f1", help="Early-stopping/checkpoint metric. Default val/kgc_macro_f1 = harmonic mean of positive_macro_f1 and link_f1, so selection reflects BOTH relation quality and link/NoLink quality. Other options: val/macro_f1, val/link_f1, val/positive_macro_f1.")
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--run_test", action="store_true", help="Run trainer.test on test_file after training.")
    parser.add_argument("--test_ckpt", choices=["none", "best", "last"], default="none", help="Checkpoint used for --run_test.")
    parser.add_argument("--save_full_checkpoint", action="store_true", help="Save full Lightning checkpoint. Default saves weights only.")
    return parser.parse_args()

def _resolve_fraction(primary: float | None, alias: float | None, default: float, name: str) -> float:
    if primary is not None and alias is not None and float(primary) != float(alias):
        raise ValueError(f"Use only one of --{name} and its deprecated alias, or pass the same value.")
    value = primary if primary is not None else alias if alias is not None else default
    return _check_fraction(name, value)

def build_config(args) -> ScoringTrainingConfig:
    cfg = ScoringTrainingConfig()
    for name in ["train_file", "val_file", "test_file", "label_map_file", "checkpoint_dir", "model_name"]:
        val = getattr(args, name, None)
        if val is not None:
            setattr(cfg, name, val)

    cfg.model_size = args.model_size
    cfg.max_length = args.max_length
    cfg.pooling = args.pooling
    cfg.dropout = args.dropout
    cfg.scoring_dim = args.scoring_dim
    cfg.normalize_pair_embedding = args.normalize_pair_embedding
    cfg.trust_remote_code = args.trust_remote_code
    cfg.gradient_checkpointing = args.gradient_checkpointing

    cfg.loss_type = args.loss
    cfg.label_smoothing = args.label_smoothing
    cfg.use_pos_weight = args.use_pos_weight
    cfg.pos_weight_strategy = args.pos_weight_strategy
    cfg.max_pos_weight = args.max_pos_weight
    cfg.relation_weight_base = args.relation_weight_base
    cfg.relation_weight_alpha = args.relation_weight_alpha
    cfg.relation_weight_min = args.relation_weight_min
    cfg.relation_weight_max = args.relation_weight_max
    cfg.open_set_known_weight = args.open_set_known_weight
    cfg.open_set_known_margin = args.open_set_known_margin
    cfg.open_set_unknown_weight = args.open_set_unknown_weight
    cfg.open_set_unknown_margin = args.open_set_unknown_margin
    cfg.open_set_inference_threshold = args.open_set_inference_threshold
    cfg.open_set_score_scale = args.open_set_score_scale
    cfg.open_set_learnable_scale = not bool(args.open_set_fixed_scale)
    if bool(args.open_set_relation_weights) and bool(args.no_open_set_relation_weights):
        raise ValueError("Cannot pass both --open_set_relation_weights and --no_open_set_relation_weights")
    cfg.open_set_use_relation_weights = bool(args.open_set_relation_weights) and not bool(args.no_open_set_relation_weights)

    cfg.hybrid_relation_ce_weight = args.hybrid_relation_ce_weight
    cfg.hybrid_gate_weight = args.hybrid_gate_weight
    cfg.hybrid_contrastive_weight = args.hybrid_contrastive_weight
    cfg.hybrid_contrastive_temperature = args.hybrid_contrastive_temperature
    cfg.hybrid_arcface_margin = args.hybrid_arcface_margin
    cfg.hybrid_arcface_scale = args.hybrid_arcface_scale
    cfg.hybrid_learnable_scale = bool(args.hybrid_learnable_scale)
    cfg.hybrid_gate_threshold = args.hybrid_gate_threshold
    cfg.hybrid_gate_pos_weight = args.hybrid_gate_pos_weight
    cfg.hybrid_gate_hidden = args.hybrid_gate_hidden
    cfg.hybrid_ood_mode = args.hybrid_ood_mode
    cfg.hybrid_ood_weight = args.hybrid_ood_weight
    cfg.hybrid_ood_margin = args.hybrid_ood_margin
    cfg.hybrid_group_margin_weight = args.hybrid_group_margin_weight
    cfg.hybrid_group_use_arcface = not bool(args.no_hybrid_group_arcface)
    cfg.hybrid_proto_sep_weight = args.hybrid_proto_sep_weight
    cfg.hybrid_proto_sep_margin = args.hybrid_proto_sep_margin
    if args.hybrid_relation_groups is not None:
        cfg.hybrid_relation_groups = args.hybrid_relation_groups
    cfg.hybrid_logit_adjust_tau = args.hybrid_logit_adjust_tau
    cfg.hybrid_margin_warmup_epochs = args.hybrid_margin_warmup_epochs
    cfg.hybrid_supcon_include_nolink = not bool(args.hybrid_supcon_positives_only)
    cfg.hybrid_unknown_sep_weight = args.hybrid_unknown_sep_weight
    cfg.hybrid_unknown_sep_margin = args.hybrid_unknown_sep_margin
    cfg.hybrid_graph_context_weight = args.hybrid_graph_context_weight
    cfg.hybrid_graph_context_hidden = args.hybrid_graph_context_hidden

    cfg.train_batch_size = args.batch_size
    cfg.val_batch_size = args.val_batch_size or max(args.batch_size, args.batch_size * 2)
    cfg.learning_rate = args.lr
    cfg.head_learning_rate = args.head_lr if args.head_lr is not None else args.lr * 5.0
    cfg.weight_decay = args.weight_decay
    cfg.max_epochs = args.epochs
    cfg.warmup_ratio = args.warmup_ratio
    cfg.num_workers = args.workers
    cfg.gradient_accumulation_steps = args.accumulate
    cfg.precision = args.precision
    cfg.seed = args.seed

    cfg.subset_ratio = _resolve_fraction(args.train_fraction, args.subset, 1.0, "train_fraction")
    cfg.val_subset_ratio = _resolve_fraction(args.val_fraction, args.val_subset, 1.0, "val_fraction")

    cfg.exclude_labels = args.exclude_labels
    cfg.sampling_mode = args.sampling_mode
    cfg.relation_cap = int(args.relation_cap)
    cfg.no_link_to_positive_ratio = float(args.no_link_to_positive_ratio)

    if args.balanced_sampling_legacy and args.no_balanced_sampling_legacy:
        raise ValueError("Cannot pass both --balanced_sampling and --no_balanced_sampling")
    if args.balanced_sampling_legacy:
        args.sampler = "balanced"
    if args.no_balanced_sampling_legacy:
        args.sampler = "none"
    cfg.balanced_sampling = (args.sampler == "balanced")
    return cfg.finalize()

def _jsonable_counter(counter: Counter, id_to_label: dict[int, str]) -> dict[str, int]:
    return {id_to_label.get(int(k), str(k)): int(v) for k, v in counter.items()}

def _dataset_stats(dataset: PairScoringDataset, id_to_label: dict[int, str]) -> dict[str, Any]:
    counts = dataset.label_counts()
    total = len(dataset)
    no_link_id = next((i for i, label in id_to_label.items() if label == dataset.no_link_label), 0)
    no_link_count = counts.get(no_link_id, 0)
    stats = {
        "rows": int(total),
        "label_counts": _jsonable_counter(counts, id_to_label),
        "no_link_rows": int(no_link_count),
        "positive_relation_rows": int(total - no_link_count),
        "no_link_ratio": float(no_link_count / max(total, 1)),
        "positive_relation_ratio": float((total - no_link_count) / max(total, 1)),
    }
    stats.update(dataset.sampling_report())
    return stats

def _save_json(obj: Any, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def main():
    args = parse_args()
    cfg = build_config(args)
    pl.seed_everything(cfg.seed, workers=True)

    excluded_labels = parse_label_list(cfg.exclude_labels)
    raw_label_to_id = load_label_map(cfg.label_map_file)
    label_to_id = filter_and_reindex_label_map(raw_label_to_id, excluded_labels)
    id_to_label = {v: k for k, v in label_to_id.items()}

    save_label_map(label_to_id, os.path.join(cfg.checkpoint_dir, "label_map.json"))
    _save_json(asdict(cfg), os.path.join(cfg.checkpoint_dir, "training_config.json"))
    _save_json({"excluded_labels": excluded_labels, "active_labels": [id_to_label[i] for i in range(len(id_to_label))]}, os.path.join(cfg.checkpoint_dir, "active_label_inventory.json"))

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True, trust_remote_code=cfg.trust_remote_code)
    collate_fn = build_pair_collate_fn(tokenizer, max_length=cfg.max_length)

    train_relation_cap = cfg.relation_cap if cfg.sampling_mode == "cap" else None
    train_no_link_ratio = cfg.no_link_to_positive_ratio if cfg.sampling_mode == "cap" else None

    use_graph_context = (cfg.loss_type == "hybrid" and float(getattr(cfg, "hybrid_graph_context_weight", 0.0)) > 0.0)
    train_dataset = PairScoringDataset(
        cfg.train_file,
        label_to_id=label_to_id,
        subset_ratio=cfg.subset_ratio,
        seed=cfg.seed,
        use_multilabel=(cfg.loss_type == "bce"),
        exclude_labels=excluded_labels,
        relation_cap=train_relation_cap,
        relation_floor=(int(args.relation_floor) if int(getattr(args, 'relation_floor', 0)) > 0 else None),
        no_link_to_positive_ratio=train_no_link_ratio,
        no_link_label=cfg.no_link_label,
        graph_context=use_graph_context,
    )
    shared_profiles = train_dataset.export_profiles() if use_graph_context else None
    val_dataset = PairScoringDataset(
        cfg.val_file,
        label_to_id=label_to_id,
        subset_ratio=cfg.val_subset_ratio,
        seed=cfg.seed,
        use_multilabel=False,
        exclude_labels=excluded_labels,
        relation_cap=None,
        no_link_to_positive_ratio=None,
        no_link_label=cfg.no_link_label,
        graph_context=use_graph_context,
        external_profiles=shared_profiles,
    )

    if use_graph_context and shared_profiles is not None:
        import pickle
        with open(os.path.join(cfg.checkpoint_dir, "graph_profiles.pkl"), "wb") as _pf:
            pickle.dump({"head": shared_profiles[0], "tail": shared_profiles[1]}, _pf)
        print(f"[GRAPH] context on (weight={cfg.hybrid_graph_context_weight}); "
              f"heads={len(shared_profiles[0])} tails={len(shared_profiles[1])} profiled.")

    stats = {
        "num_active_labels": len(label_to_id),
        "active_labels": [id_to_label[i] for i in range(len(id_to_label))],
        "excluded_labels": excluded_labels,
        "train": _dataset_stats(train_dataset, id_to_label),
        "val": _dataset_stats(val_dataset, id_to_label),
        "sampler": "balanced" if cfg.balanced_sampling else "none",
        "sampling_mode": cfg.sampling_mode,
        "relation_cap": train_relation_cap,
        "no_link_to_positive_ratio": train_no_link_ratio,
        "loss": cfg.loss_type,
        "use_pos_weight": bool(cfg.use_pos_weight),
        "pos_weight_strategy": cfg.pos_weight_strategy if cfg.use_pos_weight else "none",
        "open_set": {
            "enabled": cfg.loss_type == "open_set",
            "known_weight": float(getattr(cfg, "open_set_known_weight", 1.0)),
            "known_margin": float(getattr(cfg, "open_set_known_margin", 1.0)),
            "unknown_weight": float(getattr(cfg, "open_set_unknown_weight", 0.25)),
            "unknown_margin": float(getattr(cfg, "open_set_unknown_margin", -1.0)),
            "inference_threshold": float(getattr(cfg, "open_set_inference_threshold", 0.0)),
            "score_scale": float(getattr(cfg, "open_set_score_scale", 16.0)),
            "learnable_scale": bool(getattr(cfg, "open_set_learnable_scale", True)),
            "use_relation_weights": bool(getattr(cfg, "open_set_use_relation_weights", False)),
        },
        "hybrid": {
            "enabled": cfg.loss_type == "hybrid",
            "relation_ce_weight": float(getattr(cfg, "hybrid_relation_ce_weight", 1.0)),
            "gate_weight": float(getattr(cfg, "hybrid_gate_weight", 1.0)),
            "contrastive_weight": float(getattr(cfg, "hybrid_contrastive_weight", 0.0)),
            "arcface_margin": float(getattr(cfg, "hybrid_arcface_margin", 0.2)),
            "arcface_scale": float(getattr(cfg, "hybrid_arcface_scale", 20.0)),
            "learnable_scale": bool(getattr(cfg, "hybrid_learnable_scale", False)),
            "gate_threshold": float(getattr(cfg, "hybrid_gate_threshold", 0.5)),
            "gate_pos_weight": float(getattr(cfg, "hybrid_gate_pos_weight", 1.0)),
        },
        "train_fraction": float(cfg.subset_ratio),
        "val_fraction": float(cfg.val_subset_ratio),
    }
    _save_json(stats, os.path.join(cfg.checkpoint_dir, "training_data_stats.json"))
    print("[LABELS] active labels:", len(label_to_id), "excluded:", excluded_labels)
    print("[DATA] train rows:", stats["train"]["rows"], "NoLink ratio:", round(stats["train"]["no_link_ratio"], 4))
    print("[DATA] val rows:", stats["val"]["rows"], "NoLink ratio:", round(stats["val"]["no_link_ratio"], 4))
    print("[DATA] sampling_mode:", cfg.sampling_mode, "relation_cap:", train_relation_cap, "no_link_ratio_target:", train_no_link_ratio)
    print("[DATA] sampler:", stats["sampler"], "loss:", cfg.loss_type, "use_pos_weight:", cfg.use_pos_weight, "strategy:", stats["pos_weight_strategy"])

    if cfg.balanced_sampling:
        train_sampler = build_balanced_sampler(train_dataset)
        train_shuffle = False
    else:
        train_sampler = None
        train_shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train_batch_size,
        sampler=train_sampler,
        shuffle=train_shuffle,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        persistent_workers=(cfg.num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.val_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        persistent_workers=(cfg.num_workers > 0),
    )

    pos_weight = None
    relation_class_weight = None
    if cfg.loss_type == "bce" and cfg.use_pos_weight:
        if cfg.pos_weight_strategy == "inverse":
            pos_weight = compute_bce_pos_weight(train_dataset, max_pos_weight=cfg.max_pos_weight)
        else:
            pos_weight = compute_relation_aware_pos_weight(
                train_dataset,
                label_to_id,
                no_link_label=cfg.no_link_label,
                base_pos_weight=cfg.relation_weight_base,
                alpha=cfg.relation_weight_alpha,
                min_weight=cfg.relation_weight_min,
                max_weight=cfg.relation_weight_max,
            )
        pos_weight_report = {id_to_label[i]: float(pos_weight[i].item()) for i in range(len(pos_weight))}
        _save_json(pos_weight_report, os.path.join(cfg.checkpoint_dir, "bce_pos_weight.json"))
        print("[LOSS] BCE pos_weight enabled. Strategy:", cfg.pos_weight_strategy, "Max weight:", round(max(pos_weight_report.values()), 4))

    want_relation_weights = (
        (cfg.loss_type == "open_set" and bool(getattr(cfg, "open_set_use_relation_weights", True)))
        or (cfg.loss_type == "hybrid" and bool(getattr(args, "hybrid_relation_weights", False)))
    )
    if want_relation_weights:
        relation_class_weight = compute_open_set_relation_class_weight(
            train_dataset,
            label_to_id,
            no_link_label=cfg.no_link_label,
            base_pos_weight=cfg.relation_weight_base,
            alpha=cfg.relation_weight_alpha,
            min_weight=max(1.0, cfg.relation_weight_min),
            max_weight=cfg.relation_weight_max,
        )
        relation_labels = [id_to_label[i] for i in sorted(id_to_label) if id_to_label[i] != cfg.no_link_label]
        relation_weight_report = {
            label: float(relation_class_weight[idx].item())
            for idx, label in enumerate(relation_labels)
        }
        _save_json(relation_weight_report, os.path.join(cfg.checkpoint_dir, "open_set_relation_class_weight.json"))
        print("[LOSS] Open-set relation class weights enabled. Max weight:", round(max(relation_weight_report.values()), 4))

    relation_log_prior = None
    if cfg.loss_type == "hybrid" and float(getattr(cfg, "hybrid_logit_adjust_tau", 0.0)) > 0.0:
        counts = train_dataset.label_counts()
        no_link_id = label_to_id[cfg.no_link_label]
        rel_ids_sorted = sorted(lid for lid in label_to_id.values() if lid != no_link_id)
        c = torch.tensor([float(counts.get(rid, 0)) for rid in rel_ids_sorted], dtype=torch.float).clamp(min=1.0)
        prior = c / c.sum()
        relation_log_prior = torch.log(prior)
        rel_labels = [id_to_label[r] for r in rel_ids_sorted]
        _save_json({lab: float(prior[i]) for i, lab in enumerate(rel_labels)},
                   os.path.join(cfg.checkpoint_dir, "relation_prior.json"))
        print("[LOSS] Logit adjustment on. tau:", cfg.hybrid_logit_adjust_tau,
              "| rarest:", rel_labels[int(prior.argmin())], round(float(prior.min()), 5))

    model = PairRelationScoringModel(
        cfg,
        label_to_id=label_to_id,
        pos_weight=pos_weight,
        relation_class_weight=relation_class_weight,
        relation_log_prior=relation_log_prior,
    )
    model.train()

    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.checkpoint_dir,
        save_top_k=1,
        monitor=args.monitor,
        mode="max",
        save_last=True,
        filename="best-{epoch:02d}",
        save_weights_only=(not args.save_full_checkpoint),
    )
    callbacks = [checkpoint_callback, LearningRateMonitor(logging_interval="step")]
    callbacks.append(EarlyStopping(monitor=args.monitor, patience=args.patience, mode="max", verbose=True))

    devices = int(args.devices) if str(args.devices).isdigit() else args.devices
    accelerator = "gpu" if args.accelerator == "cuda" else args.accelerator
    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        accelerator=accelerator,
        devices=devices,
        precision=cfg.precision,
        gradient_clip_val=cfg.gradient_clip_val,
        accumulate_grad_batches=cfg.gradient_accumulation_steps,
        callbacks=callbacks,
        log_every_n_steps=20,
    )
    trainer.fit(model, train_loader, val_loader)

    if args.run_test:
        test_dataset = PairScoringDataset(
            cfg.test_file,
            label_to_id=label_to_id,
            subset_ratio=_check_fraction("test_fraction", args.test_fraction),
            seed=cfg.seed,
            use_multilabel=False,
            exclude_labels=excluded_labels,
            relation_cap=None,
            no_link_to_positive_ratio=None,
            no_link_label=cfg.no_link_label,
            graph_context=use_graph_context,
            external_profiles=shared_profiles,
        )
        test_stats = _dataset_stats(test_dataset, id_to_label)
        _save_json(test_stats, os.path.join(cfg.checkpoint_dir, "test_data_stats.json"))
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg.val_batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
            collate_fn=collate_fn,
            persistent_workers=(cfg.num_workers > 0),
        )
        ckpt_path = None if args.test_ckpt == "none" else args.test_ckpt
        test_results = trainer.test(model=model, dataloaders=test_loader, ckpt_path=ckpt_path)
        if test_results:
            test_metrics = {k: float(v) for k, v in test_results[0].items()}
            _save_json(test_metrics, os.path.join(cfg.checkpoint_dir, "test_metrics.json"))
            print("[TEST] Saved test metrics to:", os.path.join(cfg.checkpoint_dir, "test_metrics.json"))

if __name__ == "__main__":
    main()

