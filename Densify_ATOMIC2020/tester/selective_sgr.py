from __future__ import annotations
import argparse, os, json
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from scipy.stats import beta

from tester.evaluate_checkpoint import (add_project_to_path, find_checkpoint,
                                 load_label_map_from_checkpoint, load_training_config)
from tester.evaluate_hybrid_full import ensure_code_on_path, build_model

def cp_upper(k: int, m: int, delta: float) -> float:
    """Clopper-Pearson upper bound on error rate given k errors in m trials, conf 1-delta."""
    if m == 0:
        return 1.0
    if k >= m:
        return 1.0
    return float(beta.ppf(1.0 - delta, k + 1, m - k))

def calibrate(kappa, correct, total_true, p_target, delta):
    """Chọn theta tối đa coverage(recall) s.t. certified precision >= p_target. None nếu bất khả."""
    if len(kappa) == 0:
        return None
    order = np.argsort(-kappa)
    k_s, c_s = kappa[order], correct[order].astype(float)
    cum = np.cumsum(c_s)
    best = None
    for i in range(len(k_s)):
        m = i + 1
        acc_ok = cum[i]
        certP = 1.0 - cp_upper(int(round(m - acc_ok)), m, delta)
        if certP >= p_target:
            recall = acc_ok / max(total_true, 1)
            if best is None or recall > best["recall"]:
                best = {"recall": float(recall), "theta": float(k_s[i]),
                        "certified_precision": float(certP),
                        "empirical_precision": float(acc_ok / m), "n_accept": int(m)}
    return best

def risk_coverage_curve(kappa, correct, total_true, n_points=40):
    if len(kappa) == 0:
        return []
    order = np.argsort(-kappa)
    c_s = correct[order].astype(float)
    cum = np.cumsum(c_s)
    idxs = np.unique(np.linspace(0, len(c_s) - 1, min(n_points, len(c_s))).astype(int))
    out = []
    for i in idxs:
        m = i + 1
        out.append({"coverage": float(cum[i] / max(total_true, 1)),
                    "precision": float(cum[i] / m), "n": int(m)})
    return out

def apply_threshold(kappa, correct, total_true, theta):
    acc = kappa >= theta
    m = int(acc.sum())
    if m == 0:
        return {"recall": 0.0, "precision": float("nan"), "n_accept": 0}
    ok = float(correct[acc].sum())
    return {"recall": ok / max(total_true, 1), "precision": ok / m, "n_accept": m}

@torch.no_grad()
def infer(model, cfg, csv_file, label_to_id, device):
    from dataset import PairScoringDataset, build_pair_collate_fn
    ds = PairScoringDataset(csv_file, label_to_id=label_to_id, subset_ratio=1.0,
                            seed=int(getattr(cfg, "seed", 42)), use_multilabel=True,
                            exclude_labels=getattr(cfg, "exclude_labels", ""),
                            relation_cap=None, no_link_to_positive_ratio=None,
                            no_link_label=getattr(cfg, "no_link_label", "NoLink"))
    tok = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True,
                                        trust_remote_code=bool(getattr(cfg, "trust_remote_code", False)))
    collate = build_pair_collate_fn(tok, max_length=int(getattr(cfg, "max_length", 128)))
    loader = DataLoader(ds, batch_size=int(getattr(cfg, "val_batch_size", 256)), shuffle=False,
                        num_workers=0, pin_memory=(device == "cuda"), collate_fn=collate)
    try:
        from tqdm.auto import tqdm
        it = tqdm(loader, total=len(loader), desc=f"infer {Path(csv_file).name}")
    except Exception:
        it = loader
    rel_ids = model.relation_label_ids.cpu().numpy()
    no_link_id = model.no_link_id
    rel_id_to_col = {int(r): i for i, r in enumerate(rel_ids)}
    scores, y_true, multi, gate = [], [], [], []
    for batch in it:
        out = model.score_batch(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        scores.append(out["relation_scores"].float().cpu().numpy())
        gate.append(out["gate_prob"].float().cpu().numpy())
        y_true.append(batch["label_id"].numpy())
        for row in batch["target"].numpy():
            multi.append([rel_id_to_col[c] for c in np.nonzero(row)[0].tolist()
                          if int(c) != no_link_id and int(c) in rel_id_to_col])
    return (np.concatenate(scores, 0), np.concatenate(y_true), multi,
            np.concatenate(gate), rel_ids, rel_id_to_col, no_link_id)

def build_candidates(scores, y_true, multi, gate, rel_ids, rel_id_to_col, no_link_id, kappa_kind, gate_threshold):
    sc = scores
    argmax = sc.argmax(1)
    srt = np.sort(sc, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    R = sc.shape[1]
    pos = y_true != no_link_id
    per = {}
    total_true = np.zeros(R, dtype=int)
    for i in np.nonzero(pos)[0]:
        for c in multi[i]:
            total_true[c] += 1
    gate_ok = gate >= gate_threshold
    for c in range(R):
        sel = np.where((argmax == c) & gate_ok)[0]
        kap = sc[sel, c] if kappa_kind == "absolute" else margin[sel]
        cor = np.array([1.0 if (pos[i] and c in multi[i]) else 0.0 for i in sel])
        per[c] = {"kappa": kap, "correct": cor, "total_true": int(total_true[c])}
    return per

def run_kappa(kind, val, test, rel_ids, id_to_label, p_target, delta, gate_threshold):
    per_val = build_candidates(*val, kind, gate_threshold)
    per_test = build_candidates(*test, kind, gate_threshold)
    rows, curves = [], {}
    usable = 0
    for c in range(len(rel_ids)):
        name = id_to_label[int(rel_ids[c])]
        cal = calibrate(per_val[c]["kappa"], per_val[c]["correct"], per_val[c]["total_true"], p_target, delta)
        curves[name] = risk_coverage_curve(per_test[c]["kappa"], per_test[c]["correct"], per_test[c]["total_true"])
        if cal is None:
            rows.append({"relation": name, "certifiable": False, "val_recall": 0.0,
                         "test_recall": 0.0, "test_precision": None, "theta": None})
            continue
        ap = apply_threshold(per_test[c]["kappa"], per_test[c]["correct"], per_test[c]["total_true"], cal["theta"])
        is_usable = ap["recall"] >= 0.5
        usable += int(is_usable)
        rows.append({"relation": name, "certifiable": True, "theta": round(cal["theta"], 4),
                     "val_certified_precision": round(cal["certified_precision"], 4),
                     "val_recall": round(cal["recall"], 4),
                     "test_precision": round(ap["precision"], 4) if ap["n_accept"] else None,
                     "test_recall": round(ap["recall"], 4), "n_accept": ap["n_accept"]})
    return rows, curves, usable

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--code_dir", default=None)
    ap.add_argument("--project_root", default=None)
    ap.add_argument("--val_file", required=True)
    ap.add_argument("--test_file", required=True)
    ap.add_argument("--target_precision", type=float, default=0.9)
    ap.add_argument("--delta", type=float, default=0.05, help="1-delta = độ tin cậy của bảo đảm")
    ap.add_argument("--kappa", choices=["absolute", "margin", "both"], default="both")
    ap.add_argument("--gate_threshold", type=float, default=0.9,
                    help="Cổng link cho quần thể ứng viên (khớp build_kb). Val/test PHẢI là "
                         "candidate-set (positives + graph-path NoLink) để có insertion precision thật.")
    args = ap.parse_args()

    project_root = add_project_to_path(args.project_root)
    ensure_code_on_path(args.code_dir, project_root)
    ckpt_dir = Path(args.checkpoint_dir)
    cfg = load_training_config(ckpt_dir, override_test_file=args.test_file)
    label_to_id, id_to_label = load_label_map_from_checkpoint(ckpt_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, label_to_id, find_checkpoint(ckpt_dir, args.ckpt), device)

    print("[infer] VAL ..."); val = infer(model, cfg, args.val_file, label_to_id, device)
    print("[infer] TEST ..."); test = infer(model, cfg, args.test_file, label_to_id, device)
    rel_ids = val[4]

    kinds = ["absolute", "margin"] if args.kappa == "both" else [args.kappa]
    report = {"target_precision": args.target_precision, "delta": args.delta,
              "gate_threshold": args.gate_threshold, "results": {}}
    for kind in kinds:
        rows, curves, usable = run_kappa(kind, val, test, rel_ids, id_to_label,
                                         args.target_precision, args.delta, args.gate_threshold)
        report["results"][kind] = {"per_relation": rows, "risk_coverage_curves": curves,
                                   "n_usable_certified": usable, "n_relations": len(rel_ids)}
        print(f"\n===== kappa = {kind} | certified precision >= {args.target_precision} (conf {1-args.delta}) =====")
        print(f"{'relation':14s} {'cert?':5s} {'theta':>8s} {'val_recall':>10s} {'test_prec':>9s} {'test_recall':>11s}")
        for r in sorted(rows, key=lambda x: -(x.get('test_recall') or 0)):
            th = "" if r.get("theta") is None else f"{r['theta']:.3f}"
            tp = "" if r.get("test_precision") is None else f"{r['test_precision']:.3f}"
            print(f"  {r['relation']:12s} {str(r['certifiable']):5s} {th:>8s} "
                  f"{r.get('val_recall',0):>10.3f} {tp:>9s} {r.get('test_recall',0):>11.3f}")
        print(f"  -> USABLE (test_recall>=0.5 @ certified P>={args.target_precision}): {usable}/{len(rel_ids)}")

    out = ckpt_dir / "selective_sgr_report.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] wrote {out}")

if __name__ == "__main__":
    main()

