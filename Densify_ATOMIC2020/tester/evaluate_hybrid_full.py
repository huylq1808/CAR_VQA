from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from tester.evaluate_checkpoint import (
    add_project_to_path,
    find_checkpoint,
    load_label_map_from_checkpoint,
    load_state_dict_from_checkpoint,
    load_training_config,
)

def device_auto() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"

def ensure_code_on_path(code_dir: str | None, project_root: Path) -> Path:
    here = Path(__file__).resolve()
    candidates = []
    if code_dir:
        candidates.append(Path(code_dir))
    candidates += [project_root, project_root / "trainer", here.parent,
                   here.parents[1], here.parents[1] / "trainer", Path.cwd(), Path.cwd() / "trainer"]
    for c in candidates:
        try:
            c = c.resolve()
        except Exception:
            continue
        if (c / "config.py").exists() and (c / "model.py").exists() and (c / "dataset.py").exists():
            if str(c) in sys.path:
                sys.path.remove(str(c))
            sys.path.insert(0, str(c))
            print(f"[path] code dir on sys.path: {c}")
            return c
    raise FileNotFoundError("Could not locate config.py + model.py + dataset.py; pass --code_dir.")

def build_model(cfg, label_to_id, ckpt_path: Path, device: str):
    from model import PairRelationScoringModel

    model = PairRelationScoringModel(cfg, label_to_id=label_to_id)
    state = load_state_dict_from_checkpoint(ckpt_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[load] missing keys: {len(missing)} (e.g. {missing[:4]})")
    if unexpected:
        print(f"[load] unexpected keys: {len(unexpected)} (e.g. {unexpected[:4]})")
    model.eval().to(device)
    return model

@torch.no_grad()
def run_hybrid_inference(model, cfg, csv_file: str, label_to_id, device: str, ckpt_dir=None):
    from dataset import PairScoringDataset, build_pair_collate_fn
 
    profiles = None
    use_gc = float(getattr(cfg, "hybrid_graph_context_weight", 0.0)) > 0.0
    if use_gc:
        import pickle
        cand = [Path(ckpt_dir), Path(getattr(cfg, "checkpoint_dir", "."))]
        pkl = next((c / "graph_profiles.pkl" for c in cand if (c / "graph_profiles.pkl").exists()), cand[0] / "graph_profiles.pkl")
        if pkl.exists():
            with open(pkl, "rb") as f:
                pj = pickle.load(f)
            profiles = (pj["head"], pj["tail"])
            print(f"[graph] loaded profiles: heads={len(profiles[0])} tails={len(profiles[1])}")
        else:
            print(f"[graph][warn] {pkl} not found -> graph context disabled at eval.")
            use_gc = False
 
    ds = PairScoringDataset(
        csv_file, label_to_id=label_to_id, subset_ratio=1.0, seed=int(getattr(cfg, "seed", 42)),
        use_multilabel=True, exclude_labels=getattr(cfg, "exclude_labels", ""),
        relation_cap=None, no_link_to_positive_ratio=None,
        no_link_label=getattr(cfg, "no_link_label", "NoLink"),
        graph_context=use_gc, external_profiles=profiles,
    )
    tok = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True,
                                        trust_remote_code=bool(getattr(cfg, "trust_remote_code", False)))
    collate = build_pair_collate_fn(tok, max_length=int(getattr(cfg, "max_length", 128)))
    loader = DataLoader(ds, batch_size=int(getattr(cfg, "val_batch_size", 256)), shuffle=False,
                        num_workers=0, pin_memory=(device == "cuda"), collate_fn=collate)
    try:
        from tqdm.auto import tqdm
        iterator = tqdm(loader, desc=f"infer {Path(csv_file).name}", total=len(loader))
    except Exception:
        iterator = loader
 
    gate_probs, rel_scores, y_true = [], [], []
    rel_ids = model.relation_label_ids.cpu().numpy()
    no_link_id = model.no_link_id
    rel_id_to_col = {int(r): i for i, r in enumerate(rel_ids)}
    multi_true_cols = []
    for batch in iterator:
        gp = batch.get("graph_profile")
        gp = gp.to(device) if gp is not None else None
        out = model.score_batch(batch["input_ids"].to(device), batch["attention_mask"].to(device), gp)
        gate_probs.append(out["gate_prob"].cpu().numpy())
        rel_scores.append(out["relation_scores"].float().cpu().numpy())
        y_true.append(batch["label_id"].numpy())
        for row in batch["target"].numpy():
            multi_true_cols.append([rel_id_to_col[c] for c in np.nonzero(row)[0].tolist()
                                    if int(c) != no_link_id and int(c) in rel_id_to_col])
    return {
        "gate_prob": np.concatenate(gate_probs),
        "relation_scores": np.concatenate(rel_scores, axis=0),
        "y_true": np.concatenate(y_true),
        "multi_true_cols": multi_true_cols,
        "rel_ids": rel_ids, "no_link_id": no_link_id, "rel_id_to_col": rel_id_to_col,
    }

def precision_coverage_curve(scores, link_true, n_points=50):
    order = np.argsort(-scores); s = link_true[order]; cum = np.cumsum(s)
    ks = np.unique(np.linspace(1, len(scores), num=min(n_points, len(scores))).astype(int))
    total = int(link_true.sum()); out = []
    for k in ks:
        out.append({"k": int(k), "coverage": float(k / len(scores)),
                    "precision": float(cum[k - 1] / k), "recall": float(cum[k - 1] / max(total, 1)),
                    "threshold": float(scores[order][k - 1])})
    return out

def threshold_for_target_precision(scores, labels, target_precision):
    order = np.argsort(-scores); s = scores[order]; l = labels[order]
    cum = np.cumsum(l); ks = np.arange(1, len(scores) + 1); prec = cum / ks
    ok = np.where(prec >= target_precision)[0]
    if len(ok) == 0:
        return {"threshold": float(s[0] + 1e-6), "achieved_precision": float(prec[0]) if len(prec) else 0.0,
                "coverage": 0.0, "recall": 0.0, "feasible": False}
    k = int(ok[-1])
    return {"threshold": float(s[k]), "achieved_precision": float(prec[k]),
            "coverage": float((k + 1) / len(scores)), "recall": float(cum[k] / max(labels.sum(), 1)),
            "feasible": True}

def ranking_metrics(rel_scores, multi_true_cols, pos_mask, ks=(1, 3, 5)):
    pos_idx = np.where(pos_mask)[0]
    if len(pos_idx) == 0:
        return {"n_positives_scored": 0, "mrr": None, **{f"hits@{k}": None for k in ks}}
    S = rel_scores[pos_idx]
    true_mask = np.zeros_like(S, dtype=bool)
    for p, i in enumerate(pos_idx):
        if multi_true_cols[i]:
            true_mask[p, multi_true_cols[i]] = True
    best_true = np.where(true_mask, S, -np.inf).max(axis=1)
    valid = np.isfinite(best_true)
    if not valid.any():
        return {"n_positives_scored": 0, "mrr": None, **{f"hits@{k}": None for k in ks}}
    Sv = S[valid]; bt = best_true[valid][:, None]
    ranks = 1 + (Sv > bt).sum(axis=1)
    out = {"n_positives_scored": int(valid.sum()), "mrr": float(np.mean(1.0 / ranks))}
    for k in ks:
        out[f"hits@{k}"] = float(np.mean(ranks <= k))
    return out

def per_relation_accept(rel_scores, y_true, rel_ids, rel_id_to_col, link_mask, target_precision):
    """Two acceptance rules per relation, compared.

    rule_absolute : score_r used as one-vs-rest detector among linked samples (TLP).
    rule_margin   : edge accepted as r only when argmax==r; score = top1-top2 margin.
                    This leverages the strong argmax ranking and usually gives higher
                    recall@P for confusable relations.
    """
    rel = rel_scores[link_mask]
    yt = y_true[link_mask]
    argmax_col = rel.argmax(axis=1)
    sorted_scores = np.sort(rel, axis=1)
    margin = sorted_scores[:, -1] - sorted_scores[:, -2]
    out = {}
    for rid, col in rel_id_to_col.items():
        labels = (yt == rid).astype(int)
        if labels.sum() == 0:
            continue
        absolute = threshold_for_target_precision(rel[:, col], labels, target_precision)
        cand = argmax_col == col
        margin_scores = np.where(cand, margin, -np.inf)
        margin_rule = threshold_for_target_precision(margin_scores, labels, target_precision)
        out[int(rid)] = {"rule_absolute": absolute, "rule_margin": margin_rule}
    return out

def prototype_geometry(model, id_to_label, groups_cols):
    P = torch.nn.functional.normalize(model.label_embeddings.detach().float(), dim=-1)
    C = (P @ P.t()).cpu().numpy()
    rel_ids = model.relation_label_ids.cpu().numpy()
    names = [id_to_label[int(r)] for r in rel_ids]
    R = len(names)
    in_pairs, cross_pairs = [], []
    group_of = {}
    for gi, cols in enumerate(groups_cols):
        for c in cols:
            group_of[c] = gi
    for i in range(R):
        for j in range(i + 1, R):
            v = abs(float(C[i, j]))
            if group_of.get(i, -1) == group_of.get(j, -2):
                in_pairs.append(v)
            else:
                cross_pairs.append(v)
    pairs = []
    for i in range(R):
        for j in range(i + 1, R):
            pairs.append((float(C[i, j]), names[i], names[j]))
    pairs.sort(reverse=True)
    return {
        "relation_order": names,
        "cosine_matrix": [[round(float(C[i, j]), 3) for j in range(R)] for i in range(R)],
        "within_group_mean_abs_cos": float(np.mean(in_pairs)) if in_pairs else None,
        "cross_group_mean_abs_cos": float(np.mean(cross_pairs)) if cross_pairs else None,
        "top_confusable_pairs": [{"a": a, "b": b, "cos": round(c, 3)} for c, a, b in pairs[:15]],
    }

def confusion_among_positives(y_true, rel_argmax_rid, rel_ids, id_to_label):
    names = [id_to_label[int(r)] for r in rel_ids]
    cm = confusion_matrix(y_true, rel_argmax_rid, labels=list(rel_ids)).astype(float)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sum, 1))
    off = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and cm_norm[i, j] > 0:
                off.append((float(cm_norm[i, j]), names[i], names[j], int(cm[i, j])))
    off.sort(reverse=True)
    return {
        "relation_order": names,
        "row_normalized": [[round(float(cm_norm[i, j]), 3) for j in range(len(names))] for i in range(len(names))],
        "top_confusions": [{"true": t, "pred": p, "rate": round(r, 3), "count": n} for r, t, p, n in off[:20]],
    }

def subgroup_typing(y_true, rel_argmax_rid, rel_ids, id_to_label, groups_cols, rel_id_to_col):
    col_to_rid = {c: int(r) for r, c in rel_id_to_col.items()}
    name = id_to_label
    out = {}
    for gi, cols in enumerate(groups_cols):
        group_rids = [col_to_rid[c] for c in cols]
        in_group = np.isin(y_true, group_rids)
        if in_group.sum() == 0:
            continue
        yt = y_true[in_group]; yp = rel_argmax_rid[in_group]
        macro = float(f1_score(yt, yp, average="macro", labels=group_rids, zero_division=0))
        pred_in_group = np.isin(yp, group_rids)
        correct = yp == yt
        wrong = ~correct
        sibling = wrong & pred_in_group
        out[f"group_{gi}"] = {
            "relations": [name[r] for r in group_rids],
            "n": int(in_group.sum()),
            "macro_f1_within_group": macro,
            "accuracy": float(correct.mean()),
            "sibling_confusion_rate": float(sibling.sum() / max(wrong.sum(), 1)),
        }
    return out

def parse_groups(groups_str, rel_id_to_col, label_to_id):
    name_to_col = {}
    id_to_label = {int(v): k for k, v in label_to_id.items()}
    for rid, col in rel_id_to_col.items():
        name_to_col[id_to_label[int(rid)]] = col
    groups = []
    for grp in str(groups_str or "").split("|"):
        cols = [name_to_col[n.strip()] for n in grp.split(",") if n.strip() in name_to_col]
        if len(cols) >= 2:
            groups.append(sorted(set(cols)))
    return groups

def evaluate_split(model, cfg, csv_file, label_to_id, id_to_label, device, gate_threshold,
                   target_precision, groups_cols, ckpt_dir=None):
    inf = run_hybrid_inference(model, cfg, csv_file, label_to_id, device, ckpt_dir)
    y_true = inf["y_true"]; gate = inf["gate_prob"]; rel = inf["relation_scores"]
    no_link_id = inf["no_link_id"]; rel_ids = inf["rel_ids"]; rel_id_to_col = inf["rel_id_to_col"]
    link_true = (y_true != no_link_id).astype(int)
    pos_mask = link_true.astype(bool)
    argmax_rid = np.array([rel_ids[c] for c in rel.argmax(axis=1)])

    link = {"n": int(len(y_true)), "n_link": int(link_true.sum()),
            "no_link_ratio": float(1.0 - link_true.mean())}
    if len(set(link_true)) > 1:
        link["auroc"] = float(roc_auc_score(link_true, gate))
        link["aupr"] = float(average_precision_score(link_true, gate))
    link["precision_coverage_curve"] = precision_coverage_curve(gate, link_true)
    link["target_precision_threshold"] = threshold_for_target_precision(gate, link_true, target_precision)

    typing = ranking_metrics(rel, inf["multi_true_cols"], pos_mask)
    if pos_mask.any():
        typing["argmax_macro_f1"] = float(
            f1_score(y_true[pos_mask], argmax_rid[pos_mask], average="macro", labels=list(rel_ids)))

    pred = np.where(gate < gate_threshold, no_link_id, argmax_rid)
    link_pred = (pred != no_link_id).astype(int)
    e2e = {"gate_threshold": float(gate_threshold),
           "accuracy": float((pred == y_true).mean()),
           "macro_f1_full": float(f1_score(y_true, pred, average="macro")),
           "link_f1": float(precision_recall_fscore_support(link_true, link_pred, average="binary", zero_division=0)[2])}
    if pos_mask.any():
        e2e["positive_macro_f1"] = float(
            f1_score(y_true[pos_mask], pred[pos_mask], average="macro", labels=list(rel_ids)))

    rel_accept = per_relation_accept(rel, y_true, rel_ids, rel_id_to_col, pos_mask, target_precision)
    rel_accept_named = {id_to_label[int(rid)]: v for rid, v in rel_accept.items()}

    conf = confusion_among_positives(y_true[pos_mask], argmax_rid[pos_mask], rel_ids, id_to_label) if pos_mask.any() else {}
    subgroup = subgroup_typing(y_true[pos_mask], argmax_rid[pos_mask], rel_ids, id_to_label, groups_cols, rel_id_to_col) if pos_mask.any() else {}

    logits = rel
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    maxprob = (e.max(axis=1) / e.sum(axis=1))
    typing_ood = {}
    if len(set(link_true)) > 1:
        typing_ood["maxprob_auroc_for_link"] = float(roc_auc_score(link_true, maxprob))
        typing_ood["note"] = "AUROC of typing max-softmax-prob as a link score; compare to gate AUROC."

    return {
        "link_detection_gate": link,
        "relation_typing": typing,
        "end_to_end": e2e,
        "per_relation_accept": rel_accept_named,
        "confusion_among_positives": conf,
        "subgroup_typing": subgroup,
        "typing_ood": typing_ood,
    }

def main():
    ap = argparse.ArgumentParser(description="Complete KGC evaluation for the hybrid model.")
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--ckpt", default="best", choices=["best", "last", "auto"])
    ap.add_argument("--val_file", default=None)
    ap.add_argument("--test_file", default=None)
    ap.add_argument("--gate_threshold", type=float, default=None)
    ap.add_argument("--target_precision", type=float, default=0.9)
    ap.add_argument("--relation_groups", default=None, help="Override groups; default = training config's.")
    ap.add_argument("--project_root", default=None)
    ap.add_argument("--code_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    project_root = add_project_to_path(args.project_root)
    ensure_code_on_path(args.code_dir, project_root)
    ckpt_dir = Path(args.checkpoint_dir)
    cfg = load_training_config(ckpt_dir, override_test_file=args.test_file)
    if str(getattr(cfg, "loss_type", "")).lower() != "hybrid":
        print(f"[warn] loss_type is '{cfg.loss_type}', not 'hybrid'.")
    label_to_id, id_to_label = load_label_map_from_checkpoint(ckpt_dir)
    ckpt_path = find_checkpoint(ckpt_dir, args.ckpt)
    device = device_auto()
    model = build_model(cfg, label_to_id, ckpt_path, device)

    rel_ids = model.relation_label_ids.cpu().numpy()
    rel_id_to_col = {int(r): i for i, r in enumerate(rel_ids)}
    groups_str = args.relation_groups if args.relation_groups is not None else getattr(cfg, "hybrid_relation_groups", "")
    groups_cols = parse_groups(groups_str, rel_id_to_col, label_to_id)

    report: dict[str, Any] = {"checkpoint": str(ckpt_path), "target_precision": args.target_precision}
    report["prototype_geometry"] = prototype_geometry(model, id_to_label, groups_cols)

    gate_threshold = args.gate_threshold
    if args.val_file:
        report["val"] = evaluate_split(model, cfg, args.val_file, label_to_id, id_to_label, device,
                                       gate_threshold if gate_threshold is not None else 0.5,
                                       args.target_precision, groups_cols, ckpt_dir)
        if gate_threshold is None:
            cal = report["val"]["link_detection_gate"]["target_precision_threshold"]
            gate_threshold = float(cal["threshold"])
            report["calibrated_gate_threshold"] = gate_threshold
            print(f"[calibrate] gate thr for P>={args.target_precision}: {gate_threshold:.4f} "
                  f"(P={cal['achieved_precision']:.4f}, cov={cal['coverage']:.4f})")
    if gate_threshold is None:
        gate_threshold = 0.5

    if args.test_file:
        report["test"] = evaluate_split(model, cfg, args.test_file, label_to_id, id_to_label, device,
                                        gate_threshold, args.target_precision, groups_cols, ckpt_dir)
        t = report["test"]
        print("[TEST] link AUROC:", round(t["link_detection_gate"].get("auroc", float("nan")), 4),
              "| MRR:", round(t["relation_typing"].get("mrr") or 0, 4),
              "| Hits@1:", round(t["relation_typing"].get("hits@1") or 0, 4),
              "| argmax_macro_f1:", round(t["relation_typing"].get("argmax_macro_f1") or 0, 4))
        pg = report["prototype_geometry"]
        print("[GEOM] within-group |cos|:", round(pg["within_group_mean_abs_cos"] or 0, 3),
              "cross-group |cos|:", round(pg["cross_group_mean_abs_cos"] or 0, 3))

    out_dir = Path(args.out_dir) if args.out_dir else ckpt_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hybrid_kgc_metrics_full.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("[OK] wrote", out_path)

if __name__ == "__main__":
    main()

