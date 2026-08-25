
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd

def stage_score(args, wd: Path):
    sdir = wd / "scores"; sdir.mkdir(parents=True, exist_ok=True)
    merged = wd / "scores_merged.parquet"
    if merged.exists():
        print(f"[score] {merged} da co -> bo qua"); return merged
    import torch
    from tester.evaluate_checkpoint import (add_project_to_path, find_checkpoint,
                                     load_label_map_from_checkpoint, load_training_config)
    from tester.evaluate_hybrid_full import ensure_code_on_path, build_model
    from tester.build_kb import score_all
    project_root = add_project_to_path(args.project_root)
    ensure_code_on_path(args.code_dir, project_root)
    ckpt_dir = Path(args.checkpoint_dir)
    cfg = load_training_config(ckpt_dir, override_test_file=None)
    label_to_id, id_to_label = load_label_map_from_checkpoint(ckpt_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, label_to_id, find_checkpoint(ckpt_dir, args.ckpt), device)
    rel_ids = model.relation_label_ids.cpu().numpy()
    name_of_col = {i: id_to_label[int(r)] for i, r in enumerate(rel_ids)}

    df = pd.read_csv(args.candidates_file)
    n_shards = math.ceil(len(df) / args.shard_size)

    order = list(range(n_shards))
    if args.direction == "reverse":
        order = order[::-1]
    print(f"[score] {len(df):,} candidate, {n_shards} shard x {args.shard_size} "
          f"| direction={args.direction}")

    done_this_session = 0
    for s in order:
        shard_out = sdir / f"shard_{s:05d}.parquet"
        if shard_out.exists():
            continue
        part = df.iloc[s * args.shard_size:(s + 1) * args.shard_size]
        gate, scores = score_all(model, cfg, part["head"].astype(str).tolist(),
                                 part["tail"].astype(str).tolist(), device)
        srt = np.sort(scores, axis=1)
        out = pd.DataFrame({
            "head": part["head"].values, "tail": part["tail"].values,
            "cand_source": part.get("cand_source", "cluster").values,
            "gate_prob": gate.round(5),
            "pred_relation": [name_of_col[int(a)] for a in scores.argmax(1)],
            "kappa_margin": (srt[:, -1] - srt[:, -2]).round(5),
            "score_top1": srt[:, -1].round(5),
        })
        tmp = shard_out.with_suffix(f".tmp_{args.direction}")
        out.to_parquet(tmp, index=False)
        if not shard_out.exists():
            tmp.rename(shard_out)
            done_this_session += 1
        else:
            tmp.unlink(missing_ok=True)
        if done_this_session % 10 == 0 and done_this_session:
            print(f"  [{args.direction}] da lam {done_this_session} shard (moi nhat #{s})")

    parts = sorted(sdir.glob("shard_*.parquet"))
    if len(parts) < n_shards:
        print(f"[score] moi co {len(parts)}/{n_shards} shard "
              f"(session {args.direction} xong phan cua minh). "
              f"Cho session kia; chay lai bat ky stage=score se gop khi du.")
        return None
    pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(merged, index=False)
    print(f"[score] DU {len(parts)} shard -> gop -> {merged}")
    return merged

def stage_insert(args, wd: Path):
    out = wd / "kb_raw.csv"
    if out.exists():
        print(f"[insert] {out} da co -> bo qua"); return out
    thr = json.load(open(args.thresholds))["relations"]
    df = pd.read_parquet(wd / "scores_merged.parquet")

    sys.path.insert(0, str(Path(args.build_dataset_dir).resolve()))
    from dataset_builder.build_dataset import read_normalized_split, split_csv_set, SPLIT_FILES
    exclude = split_csv_set(args.exclude_relations)
    base = set(); base_edges = []
    for split in args.splits.split(","):
        split = split.strip()
        t, _ = read_normalized_split(Path(args.input_dir) / SPLIT_FILES.get(split, f"{split}.csv"),
                                     split, exclude_relations=exclude)
        for ex in t:
            base.add((ex.head, ex.relation, ex.tail))
            base_edges.append((ex.head, ex.relation, ex.tail))
    pd.DataFrame(base_edges, columns=["head", "relation", "tail"]).to_csv(wd / "base_edges.csv", index=False)

    keep = []
    for r, v in thr.items():
        sub = df[(df.pred_relation == r) & (df.gate_prob >= v["gate"]) & (df.kappa_margin >= v["theta"])]
        sub = sub.assign(relation=r, tier=v["tier"], low_confidence=(v["tier"] != "A"))
        keep.append(sub)
    kb = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame()
    kb = kb.rename(columns={"kappa_margin": "kappa"})
    kb = kb.drop_duplicates(subset=["head", "relation", "tail"])
    kb = kb[[(h, r, t) not in base for h, r, t in zip(kb["head"], kb["relation"], kb["tail"])]]
    cols = ["head", "relation", "tail", "gate_prob", "kappa", "score_top1",
            "tier", "low_confidence", "cand_source"]
    kb[[c for c in cols if c in kb.columns]].to_csv(out, index=False)
    print(f"[insert] {len(kb):,} canh -> {out}")
    print(kb.relation.value_counts().to_string())
    if "cand_source" in kb:
        print("theo nguon:", kb.cand_source.value_counts().to_dict())
    return out

def stage_clean(args, wd: Path):
    out_kb = wd / "kb_final.csv"; out_stats = wd / "kb_stats.json"
    if out_kb.exists():
        print(f"[clean] {out_kb} da co -> bo qua"); return
    sys.path.insert(0, str(Path(args.clean_dir).resolve()))
    from tester.clean_kb_additions import apply_all
    df = pd.read_csv(wd / "kb_raw.csv")
    cleaned, report = apply_all(df)
    cleaned.to_csv(out_kb, index=False)
    stats = {"clean_report": report, "n_final": len(cleaned),
             "per_relation": cleaned.relation.value_counts().to_dict(),
             "per_source": cleaned.cand_source.value_counts().to_dict() if "cand_source" in cleaned else {}}
    json.dump(stats, open(out_stats, "w"), indent=2, ensure_ascii=False)
    print(f"[clean] {report['n_in']:,} -> {len(cleaned):,} -> {out_kb}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--stage", required=True, choices=["score", "insert", "clean"])
    ap.add_argument("--candidates_file")
    ap.add_argument("--checkpoint_dir"); ap.add_argument("--ckpt", default="best")
    ap.add_argument("--code_dir", default=None); ap.add_argument("--project_root", default=None)
    ap.add_argument("--shard_size", type=int, default=50_000)
    ap.add_argument("--direction", choices=["forward", "reverse"], default="forward",
                    help="forward=quet tu shard 0; reverse=tu shard cuoi. "
                         "Chay 2 session (1 forward + 1 reverse) de chia doi thoi gian.")
    ap.add_argument("--thresholds", help="thresholds.json cua densify_full (dung chung)")
    ap.add_argument("--input_dir"); ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--build_dataset_dir", default=".")
    ap.add_argument("--exclude_relations", default="Causes,xReason")
    ap.add_argument("--clean_dir", default=".")
    args = ap.parse_args()
    wd = Path(args.workdir); wd.mkdir(parents=True, exist_ok=True)
    if args.stage == "score":
        stage_score(args, wd)
    elif args.stage == "insert":
        stage_insert(args, wd)
    elif args.stage == "clean":
        stage_clean(args, wd)

if __name__ == "__main__":
    main()
