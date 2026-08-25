from __future__ import annotations
import argparse, json, re
import numpy as np
import pandas as pd

_WS = re.compile(r"\s+")
def norm_key(h, t):
    return (_WS.sub(" ", str(h).lower().strip()), _WS.sub(" ", str(t).lower().strip()))

def cp_upper(k, m, delta=0.05):
    from scipy.stats import beta
    if m == 0 or k >= m: return 1.0
    return float(beta.ppf(1.0 - delta, k + 1, m - k))

def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    if y.min() == y.max(): return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def attach_scores(gt, args):
    """Trả gt với cột gate_prob/kappa/pred_relation của model đang đánh giá."""
    if args.scores:
        pool = (pd.read_parquet(args.scores) if args.scores.endswith(".parquet")
                else pd.read_csv(args.scores))
        pool["_k"] = [norm_key(h, t) for h, t in zip(pool.head_ if "head_" in pool else pool["head"], pool["tail"])]
        pool = pool.drop_duplicates("_k").set_index("_k")
        gt = gt.copy(); gt["_k"] = [norm_key(h, t) for h, t in zip(gt["head"], gt["tail"])]
        for c in ("gate_prob", "kappa", "pred_relation"):
            gt[c] = gt["_k"].map(pool[c])
        n_miss = int(gt.gate_prob.isna().sum())
        if n_miss: print(f"[warn] {n_miss} cặp gt không khớp cache điểm -> loại")
        return gt.dropna(subset=["gate_prob"]).drop(columns=["_k"])
    import torch
    from pathlib import Path
    from .evaluate_checkpoint import (add_project_to_path, find_checkpoint,
                                     load_label_map_from_checkpoint, load_training_config)
    from .evaluate_hybrid_full import ensure_code_on_path, build_model
    from .build_kb import score_all
    project_root = add_project_to_path(args.project_root)
    ensure_code_on_path(args.code_dir, project_root)
    ckpt_dir = Path(args.checkpoint_dir)
    cfg = load_training_config(ckpt_dir, override_test_file=None)
    label_to_id, id_to_label = load_label_map_from_checkpoint(ckpt_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, label_to_id, find_checkpoint(ckpt_dir, args.ckpt), device)
    rel_ids = model.relation_label_ids.cpu().numpy()
    name_of_col = {i: id_to_label[int(r)] for i, r in enumerate(rel_ids)}
    gate, scores = score_all(model, cfg, gt["head"].tolist(), gt["tail"].tolist(), device)
    srt = np.sort(scores, axis=1)
    gt = gt.copy()
    gt["gate_prob"] = gate
    gt["kappa"] = (srt[:, -1] - srt[:, -2]) if args.kappa == "margin" else srt[:, -1]
    gt["pred_relation"] = [name_of_col[int(a)] for a in scores.argmax(1)]
    return gt

def insertion_metrics(g, rel, gate_th, theta):
    """precision/recall của luật chèn trên nhãn gold, trong tập nhãn của quan hệ rel."""
    ins = (g.pred_relation == rel) & (g.gate_prob >= gate_th) & (g.kappa >= theta)
    n_ins = int(ins.sum())
    tp = int((ins & (g.gold == 1)).sum())
    n_pos = int(((g.gold == 1)).sum())
    return {"n_insert": n_ins,
            "precision": round(tp / n_ins, 3) if n_ins else None,
            "recall_vs_labeled_pos": round(tp / n_pos, 3) if n_pos else None}

def calibrate_theta(g, rel, gate_th, p_target, delta=0.05):
    """SGR trên nhãn thật: theta nhỏ nhất sao cho CP-certified precision >= p_target (calib)."""
    cand = g[(g.pred_relation == rel) & (g.gate_prob >= gate_th)].sort_values("kappa", ascending=False)
    if not len(cand): return None
    corr = cand.gold.values.astype(float)
    cum = np.cumsum(corr)
    best = None
    for i in range(len(cand)):
        m = i + 1
        if 1.0 - cp_upper(int(m - cum[i]), m, delta) >= p_target:
            best = {"theta": float(cand.kappa.values[i]), "n_accept": m,
                    "calib_precision": round(float(cum[i] / m), 3)}
    return best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_calib", required=True)
    ap.add_argument("--gt_test", required=True)
    ap.add_argument("--scores", default=None)
    ap.add_argument("--checkpoint_dir", default=None)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--code_dir", default=None)
    ap.add_argument("--project_root", default=None)
    ap.add_argument("--sgr_report", default=None, help="để đánh giá luật chèn HIỆN TẠI")
    ap.add_argument("--kappa", choices=["margin", "absolute"], default="margin")
    ap.add_argument("--gate_threshold", type=float, default=0.9)
    ap.add_argument("--target_precision", type=float, default=0.85)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--gate_auroc_floor", type=float, default=0.55,
                    help="Neu gate AUROC < nguong nay (gate hong/dao) va kappa tot hon, "
                         "ha gate ve --low_gate roi hieu chuan theta. Xu Perceptual gate-dao.")
    ap.add_argument("--low_gate", type=float, default=0.5,
                    help="Gate thay the khi gate goc hong (dua vao kappa/theta thay vi gate).")
    ap.add_argument("--out", default="gt_eval_report.json")
    args = ap.parse_args()
    assert args.scores or args.checkpoint_dir, "cần --scores hoặc --checkpoint_dir"

    calib = attach_scores(pd.read_csv(args.gt_calib), args)
    test = attach_scores(pd.read_csv(args.gt_test), args)
    rels = sorted(set(test.asked_relation) | set(calib.asked_relation))

    thr = {}
    if args.sgr_report:
        rep = json.load(open(args.sgr_report))
        thr = {r["relation"]: float(r["theta"]) for r in rep["results"][args.kappa]["per_relation"]
               if r.get("certifiable") and r.get("theta") is not None}

    report = {"gate_threshold": args.gate_threshold, "low_gate": args.low_gate, "gate_auroc_floor": args.gate_auroc_floor, "kappa": args.kappa,
              "target_precision": args.target_precision, "per_relation": {}}
    print(f"{'relation':13s} {'gateAUC':>7s} {'kapAUC':>6s} | luật hiện tại P / R | "
          f"recalib: theta* -> test P / R")
    print(f"{'relation':13s} {'gateAUC':>7s} {'kapAUC':>6s} {'eff_gate':>8s} | luật hiện tại P / R | "
          f"recalib: theta* -> test P / R")
    for r in rels:
        gc = calib[calib.asked_relation == r]
        gtst = test[test.asked_relation == r]
        g_auc = auroc(gtst.gold, gtst.gate_prob) if len(gtst) else float("nan")
        sub = gtst[gtst.pred_relation == r]
        k_auc = auroc(sub.gold, sub.kappa) if (len(sub) and sub.gold.nunique() > 1) else float("nan")

        eff_gate = args.gate_threshold
        if (not np.isnan(g_auc) and g_auc < args.gate_auroc_floor
                and (np.isnan(k_auc) or k_auc > g_auc)):
            eff_gate = args.low_gate

        row = {"n_test": int(len(gtst)),
               "gate_auroc": round(g_auc, 3) if not np.isnan(g_auc) else None,
               "kappa_auroc_within_argmax": round(k_auc, 3) if not np.isnan(k_auc) else None,
               "effective_gate": eff_gate}
        cur = insertion_metrics(gtst, r, eff_gate, thr.get(r, 0.0)) if thr else {}
        row["current_rule"] = cur
        cal = calibrate_theta(gc, r, eff_gate, args.target_precision, args.delta)
        if cal:
            new_m = insertion_metrics(gtst, r, eff_gate, cal["theta"])
            row["recalibrated"] = {**cal, "test": new_m}
        else:
            row["recalibrated"] = None
        report["per_relation"][r] = row
        curs = (f"{cur.get('precision')}/{cur.get('recall_vs_labeled_pos')}" if cur else "-")
        recs = (f"{cal['theta']:.3f} -> {row['recalibrated']['test']['precision']}"
                f"/{row['recalibrated']['test']['recall_vs_labeled_pos']}" if cal else "not certifiable")
        print(f"{r:13s} {str(row['gate_auroc']):>7s} {str(row['kappa_auroc_within_argmax']):>6s} "
              f"{eff_gate:>8.2f} | {curs:^19s} | {recs}")

    tot_ins = sum((v["current_rule"] or {}).get("n_insert") or 0 for v in report["per_relation"].values())
    if tot_ins:
        wp = sum(((v["current_rule"] or {}).get("precision") or 0) * ((v["current_rule"] or {}).get("n_insert") or 0)
                 for v in report["per_relation"].values()) / tot_ins
        report["weighted_insertion_precision_current_rule"] = round(wp, 3)
        print(f"\nWeighted insertion precision (luật hiện tại, trên nhãn test): {wp:.3f}")
    json.dump(report, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"[OK] -> {args.out}")

if __name__ == "__main__":
    main()

