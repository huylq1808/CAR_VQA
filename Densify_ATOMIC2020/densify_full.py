from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

TIER_RULES_NOTE = """tier A: dùng theta* recalib; tier B: theta* + cờ low_confidence;
tier C (precision<0.6 hoặc kapAUC<0.45): gate nâng +0.05, cờ low_confidence."""

STAGE_OF = {}
for _s, _rels in {
    "Perceptual": ["ObjectUse", "AtLocation", "MadeUpOf", "HasProperty", "CapableOf",
                   "IsA", "PartOf", "isFilledBy"],
    "Affordance": ["Causes", "HinderedBy", "IsAfter", "IsBefore", "HasSubEvent",
                   "xNeed", "xAttr", "xEffect", "xReason"],
    "Inferential": ["Desires", "NotDesires", "xIntent", "xWant", "xReact",
                    "oEffect", "oReact", "oWant"],
}.items():
    for _r in _rels:
        STAGE_OF[_r] = _s
_STAGES = ["Perceptual", "Affordance", "Inferential"]

def _local_graph_stats(edges):
    outdeg, indeg = defaultdict(int), defaultdict(int)
    out_stage = defaultdict(lambda: defaultdict(int))
    in_stage = defaultdict(lambda: defaultdict(int))
    nodes = set()
    for h, r, t in edges:
        nodes.add(h); nodes.add(t)
        outdeg[h] += 1; indeg[t] += 1
        s = STAGE_OF.get(r, "Other")
        out_stage[h][s] += 1; in_stage[t][s] += 1
    mids = set(indeg) | set(outdeg)
    twohop = sum(indeg[m] * outdeg[m] for m in mids)
    pair = {f"{a}->{b}": 0 for a in _STAGES for b in _STAGES}
    for m in mids:
        if indeg[m] == 0 or outdeg[m] == 0: continue
        for a in _STAGES:
            ia = in_stage[m].get(a, 0)
            if not ia: continue
            for b in _STAGES:
                ob = out_stage[m].get(b, 0)
                if ob: pair[f"{a}->{b}"] += ia * ob
    return {"n_nodes": len(nodes), "n_edges": len(edges),
            "avg_out_degree": round(sum(outdeg.values()) / max(len(nodes), 1), 4),
            "two_hop_paths": int(twohop), "two_hop_by_stage_pair": pair}

def stage_candidates(args, wd: Path):
    out = wd / "candidates_full.csv"
    if out.exists():
        print(f"[1/candidates] {out} đã có -> bỏ qua"); return out
    sys.path.insert(0, str(Path(args.build_dataset_dir).resolve()))
    from dataset_builder.build_dataset import (read_normalized_split, build_pools,
                               build_graph_path_candidates,
                               collect_uncertain_graph_candidates,
                               ATOMIC2020_RELATIONS, split_csv_set, SPLIT_FILES)
    exclude = split_csv_set(args.exclude_relations)
    active = [r for r in ATOMIC2020_RELATIONS if r not in exclude]
    triples = []
    for split in args.splits.split(","):
        split = split.strip()
        fname = SPLIT_FILES.get(split, f"{split}.csv")
        t, stats = read_normalized_split(Path(args.input_dir) / fname, split, exclude_relations=exclude)
        print(f"[1/candidates] {split}: {len(t)} triples ({dict(stats)})")
        triples.extend(t)
    pools = build_pools(triples)
    gc = build_graph_path_candidates(triples, active,
                                     max_paths_per_head=args.graph_max_paths_per_head,
                                     seed=args.seed)
    cands = collect_uncertain_graph_candidates("full", gc, pools,
                                               max_per_split=args.max_candidates)
    df = pd.DataFrame(cands)
    df.to_csv(out, index=False)
    print(f"[1/candidates] {len(df)} ứng viên -> {out}")
    return out

def stage_score(args, wd: Path, cand_file: Path):
    sdir = wd / "scores"; sdir.mkdir(exist_ok=True)
    merged = wd / "scores_merged.parquet"
    if merged.exists():
        print(f"[2/score] {merged} đã có -> bỏ qua"); return merged
    import torch
    from tester.evaluate_checkpoint import (add_project_to_path, find_checkpoint,
                                     load_label_map_from_checkpoint, load_training_config)
    from tester.evaluate_hybrid_full import ensure_code_on_path, build_model
    from tester.build_kb import score_all
    project_root = add_project_to_path(args.project_root)
    ensure_code_on_path(args.code_dir, project_root)
    ckpt_dir = Path(args.checkpoint_dir)
    cfg = load_training_config(ckpt_dir, override_test_file=None)
    if args.batch_size:
        cfg.val_batch_size = args.batch_size
    label_to_id, id_to_label = load_label_map_from_checkpoint(ckpt_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, label_to_id, find_checkpoint(ckpt_dir, args.ckpt), device)
    rel_ids = model.relation_label_ids.cpu().numpy()
    name_of_col = {i: id_to_label[int(r)] for i, r in enumerate(rel_ids)}

    df = pd.read_csv(cand_file)
    n_shards = math.ceil(len(df) / args.shard_size)
    print(f"[2/score] {len(df)} ứng viên, {n_shards} shard x {args.shard_size}")
    for s in range(n_shards):
        shard_out = sdir / f"shard_{s:05d}.parquet"
        if shard_out.exists():
            continue
        part = df.iloc[s * args.shard_size:(s + 1) * args.shard_size]
        gate, scores = score_all(model, cfg, part["head"].astype(str).tolist(),
                                 part["tail"].astype(str).tolist(), device)
        srt = np.sort(scores, axis=1)
        out = pd.DataFrame({
            "head": part["head"].values, "tail": part["tail"].values,
            "path_relations": part.get("path_relations", "").values,
            "intermediate": part.get("intermediate", "").values,
            "gate_prob": gate.round(5),
            "pred_relation": [name_of_col[int(a)] for a in scores.argmax(1)],
            "kappa_margin": (srt[:, -1] - srt[:, -2]).round(5),
            "score_top1": srt[:, -1].round(5),
        })
        tmp = shard_out.with_suffix(".tmp")
        out.to_parquet(tmp, index=False); tmp.rename(shard_out)
        print(f"  shard {s+1}/{n_shards} xong")
    parts = sorted(sdir.glob("shard_*.parquet"))
    pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(merged, index=False)
    print(f"[2/score] gộp {len(parts)} shard -> {merged}")
    return merged

def stage_thresholds(args, wd: Path):
    out = wd / "thresholds.json"
    if out.exists():
        print(f"[3/thresholds] {out} đã có -> dùng file hiện tại (chỉnh tay được)"); return out
    rep = json.load(open(args.gt_report))
    base_gate = float(rep.get("gate_threshold", 0.9))
    thr = {}
    for r, v in rep["per_relation"].items():
        cur = v.get("current_rule") or {}
        rec = v.get("recalibrated")
        kap_auc = v.get("kappa_auroc_within_argmax") or 0.0
        prec = cur.get("precision")
        if cur.get("n_insert", 0) == 0 and rec is None:
            continue

        gate_auc = v.get("gate_auroc")
        if rec is None:
            if not args.keep_uncertified:
                print(f"   [skip] {r}: not certifiable (gate_auroc={gate_auc}) -> loại (precision-first)")
                continue
            theta = args.sgr_theta.get(r, args.theta_fallback.get(r, 0.0))
            eff_gate = max(v.get("effective_gate") or base_gate, args.uncertified_min_gate)
            thr[r] = {"gate": round(float(eff_gate), 3), "theta": round(float(theta), 5),
                      "tier": "uncertified", "gt_precision_current_rule": prec,
                      "kappa_auroc": kap_auc, "gate_auroc": gate_auc}
            continue

        theta = float(rec["theta"]) if rec else args.theta_fallback.get(r, 0.0)
        eff_gate = v.get("effective_gate")
        tier = "A"
        if eff_gate is not None:
            gate = float(eff_gate)
            if gate_auc is not None and gate_auc < 0.55:
                gate = max(gate, args.perceptual_min_gate)
            if gate_auc is not None and gate_auc < 0.55:
                tier = "P"
            elif (prec is not None and prec < 0.6) or kap_auc < 0.45:
                tier = "C"
            elif prec is not None and prec < 0.75:
                tier = "B"
        else:
            gate = base_gate
            if (prec is not None and prec < 0.6) or kap_auc < 0.45:
                tier = "C"; gate = min(0.99, base_gate + 0.05)
            elif prec is not None and prec < 0.75:
                tier = "B"
        thr[r] = {"gate": round(gate, 3), "theta": round(theta, 5), "tier": tier,
                  "gt_precision_current_rule": prec, "kappa_auroc": kap_auc,
                  "gate_auroc": gate_auc}
    json.dump({"note": TIER_RULES_NOTE, "base_gate": base_gate, "relations": thr},
              open(out, "w"), indent=2, ensure_ascii=False)
    print(f"[3/thresholds] {len(thr)} quan hệ -> {out}")
    for r, v in sorted(thr.items(), key=lambda x: x[1]["tier"]):
        print(f"   {r:13s} tier={v['tier']} gate={v['gate']} theta={v['theta']}")
    return out

def stage_insert(args, wd: Path, scores_file: Path, thr_file: Path):
    out = wd / "kb_raw.csv"
    if out.exists():
        print(f"[4/insert] {out} đã có -> bỏ qua"); return out
    thr = json.load(open(thr_file))["relations"]
    df = pd.read_parquet(scores_file)
    sys.path.insert(0, str(Path(args.build_dataset_dir).resolve()))
    from dataset_builder.build_dataset import read_normalized_split, split_csv_set, SPLIT_FILES
    exclude = split_csv_set(args.exclude_relations)
    base = set()
    base_edges = []
    for split in args.splits.split(","):
        split = split.strip()
        t, _ = read_normalized_split(Path(args.input_dir) / SPLIT_FILES.get(split, f"{split}.csv"),
                                     split, exclude_relations=exclude)
        for ex in t:
            base.add((ex.head, ex.relation, ex.tail))
            base_edges.append((ex.head, ex.relation, ex.tail))
    (wd / "base_edges.json").write_text(json.dumps(len(base_edges)))

    keep = []
    for r, v in thr.items():
        sub = df[(df.pred_relation == r) & (df.gate_prob >= v["gate"]) & (df.kappa_margin >= v["theta"])]
        sub = sub.assign(relation=r, tier=v["tier"],
                         low_confidence=(v["tier"] != "A"))
        keep.append(sub)
    kb = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame()
    kb = kb.rename(columns={"kappa_margin": "kappa"})
    kb = kb.drop_duplicates(subset=["head", "relation", "tail"])
    kb = kb[[not ((h, r, t) in base) for h, r, t in zip(kb["head"], kb["relation"], kb["tail"])]]
    cols = ["head", "relation", "tail", "gate_prob", "kappa", "score_top1",
            "tier", "low_confidence", "path_relations", "intermediate"]
    kb[[c for c in cols if c in kb.columns]].to_csv(out, index=False)
    print(f"[4/insert] {len(kb)} cạnh -> {out}")
    print(kb.relation.value_counts().to_string())
    pd.DataFrame(base_edges, columns=["head", "relation", "tail"]).to_csv(wd / "base_edges.csv", index=False)
    return out

def stage_clean_stats(args, wd: Path, kb_raw: Path):
    out_kb = wd / "kb_final.csv"; out_stats = wd / "kb_stats.json"
    if out_kb.exists():
        print(f"[5/clean] {out_kb} đã có -> bỏ qua"); return
    sys.path.insert(0, str(Path(args.clean_dir).resolve()))
    from tester.clean_kb_additions import apply_all
    df = pd.read_csv(kb_raw)
    cleaned, report = apply_all(df)
    cleaned.to_csv(out_kb, index=False)
    graph_stats = None
    try:
        if args.code_dir:
            sys.path.insert(0, str(Path(args.code_dir).resolve()))
        from tester.build_kb import graph_stats as _gs
        graph_stats = _gs
    except ModuleNotFoundError:
        graph_stats = _local_graph_stats
    base = pd.read_csv(wd / "base_edges.csv")
    base_edges = list(zip(base["head"].astype(str), base["relation"].astype(str), base["tail"].astype(str)))
    ins_edges = list(zip(cleaned["head"].astype(str), cleaned["relation"].astype(str), cleaned["tail"].astype(str)))
    before = graph_stats(base_edges); after = graph_stats(base_edges + ins_edges)
    cross = lambda g: sum(v for k, v in g["two_hop_by_stage_pair"].items()
                          if k.split("->")[0] != k.split("->")[1])
    stats = {"clean_report": report,
             "n_final": len(cleaned),
             "per_relation": cleaned.relation.value_counts().to_dict(),
             "per_tier": cleaned.tier.value_counts().to_dict() if "tier" in cleaned else {},
             "graph_before": before, "graph_after": after,
             "new_two_hop": after["two_hop_paths"] - before["two_hop_paths"],
             "cross_stage_added": cross(after) - cross(before),
             "avg_out_degree": {"before": before["avg_out_degree"], "after": after["avg_out_degree"]}}
    json.dump(stats, open(out_stats, "w"), indent=2, ensure_ascii=False)
    print(f"[5/clean] {report['n_in']} -> {len(cleaned)} cạnh -> {out_kb}")
    print(f"          avg out-degree {before['avg_out_degree']} -> {after['avg_out_degree']}"
          f" | 2-hop +{stats['new_two_hop']} | cross-stage +{stats['cross_stage_added']}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--stage", default="all",
                    choices=["all", "candidates", "score", "thresholds", "insert", "clean"])
    ap.add_argument("--input_dir", help="thư mục normalized CSVs (như build_dataset)")
    ap.add_argument("--splits", default="train,dev", help="các split gộp làm đồ thị nguồn")
    ap.add_argument("--exclude_relations", default="Causes,xReason")
    ap.add_argument("--graph_max_paths_per_head", type=int, default=200)
    ap.add_argument("--max_candidates", type=int, default=0, help="0 = không giới hạn")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--build_dataset_dir", default=".", help="thư mục chứa build_dataset.py")
    ap.add_argument("--checkpoint_dir")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--code_dir", default=None)
    ap.add_argument("--project_root", default=None)
    ap.add_argument("--shard_size", type=int, default=50_000)
    ap.add_argument("--batch_size", type=int, default=1024, help="override val_batch_size khi score; 0 = dùng giá trị trong config")
    ap.add_argument("--gt_report", help="gt_eval_report.json (chạy evaluate_on_gt với target 0.75)")
    ap.add_argument("--keep_uncertified", action="store_true",
                    help="Giu quan he not-certifiable (mac dinh: LOAI de chong bung no). "
                         "Khi bat: dung theta SGR + gate cao, gan tier=uncertified.")
    ap.add_argument("--sgr_report_for_theta", default=None,
                    help="selective_sgr_report.json de lay theta khi --keep_uncertified.")
    ap.add_argument("--kappa_for_theta", default="margin", choices=["margin", "absolute"])
    ap.add_argument("--uncertified_min_gate", type=float, default=0.9,
                    help="Gate toi thieu cho quan he uncertified duoc giu.")
    ap.add_argument("--perceptual_min_gate", type=float, default=0.7,
                    help="Gate san cho nhom gate-dao (Perceptual) - chong gate 0.5 qua long tren pool lon.")
    ap.add_argument("--theta_fallback_json", default=None,
                    help="JSON {relation: theta} dùng khi recalib null (mặc định theta=0)")
    ap.add_argument("--clean_dir", default=".", help="thư mục chứa clean_kb_additions.py")
    args = ap.parse_args()
    args.theta_fallback = json.load(open(args.theta_fallback_json)) if args.theta_fallback_json else {}
    args.sgr_theta = {}
    if getattr(args, "sgr_report_for_theta", None):
        _rep = json.load(open(args.sgr_report_for_theta))
        _res = _rep.get("results", {}).get(getattr(args, "kappa_for_theta", "margin"), {})
        for _row in _res.get("per_relation", []):
            if _row.get("certifiable") and _row.get("theta") is not None:
                args.sgr_theta[_row["relation"]] = float(_row["theta"])

    wd = Path(args.workdir); wd.mkdir(parents=True, exist_ok=True)
    st = args.stage
    cand = wd / "candidates_full.csv"
    scores = wd / "scores_merged.parquet"
    thrf = wd / "thresholds.json"
    if st in ("all", "candidates"):
        cand = stage_candidates(args, wd)
    if st in ("all", "score"):
        scores = stage_score(args, wd, cand)
    if st in ("all", "thresholds"):
        thrf = stage_thresholds(args, wd)
    if st in ("all", "insert"):
        stage_insert(args, wd, scores, thrf)
    if st in ("all", "clean"):
        stage_clean_stats(args, wd, wd / "kb_raw.csv")

if __name__ == "__main__":
    main()

