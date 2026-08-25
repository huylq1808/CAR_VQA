from __future__ import annotations
import argparse, os, json, csv
from pathlib import Path
from collections import defaultdict
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from tester.evaluate_checkpoint import (add_project_to_path, find_checkpoint,
                                 load_label_map_from_checkpoint, load_training_config)
from tester.evaluate_hybrid_full import ensure_code_on_path, build_model

STAGE_OF = {}
for _s, _rels in {
    "Perceptual": ["ObjectUse", "AtLocation", "MadeUpOf", "HasProperty", "CapableOf", "isFilledBy"],
    "Affordance": ["Causes", "HinderedBy", "IsAfter", "IsBefore", "HasSubEvent", "xNeed", "xAttr", "xEffect", "xReason"],
    "Inferential": ["Desires", "NotDesires", "xIntent", "xWant", "xReact", "oEffect", "oReact", "oWant"],
}.items():
    for _r in _rels:
        STAGE_OF[_r] = _s
STAGES = ["Perceptual", "Affordance", "Inferential"]

def detect_cols(df):
    cols = {c.lower(): c for c in df.columns}
    h = cols.get("head") or cols.get("head_event") or cols.get("source")
    t = cols.get("tail") or cols.get("tail_event") or cols.get("target")
    if h is None or t is None:
        raise ValueError(f"Không tìm thấy cột head/tail: {list(df.columns)}")
    return h, t

class PairDS(Dataset):
    def __init__(self, heads, tails): self.heads, self.tails = heads, tails
    def __len__(self): return len(self.heads)
    def __getitem__(self, i): return {"head": self.heads[i], "tail": self.tails[i]}

def make_collate(tok, max_length):
    def collate(batch):
        enc = tok([b["head"] for b in batch], [b["tail"] for b in batch],
                  padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]
    return collate

@torch.no_grad()
def score_all(model, cfg, heads, tails, device):
    tok = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True,
                                        trust_remote_code=bool(getattr(cfg, "trust_remote_code", False)))
    loader = DataLoader(PairDS(heads, tails), batch_size=int(getattr(cfg, "val_batch_size", 256)),
                        shuffle=False, num_workers=0, pin_memory=(device == "cuda"),
                        collate_fn=make_collate(tok, int(getattr(cfg, "max_length", 128))))
    try:
        from tqdm.auto import tqdm
        it = tqdm(loader, total=len(loader), desc="score candidates")
    except Exception:
        it = loader
    gate, scores = [], []
    for ids, mask in it:
        out = model.score_batch(ids.to(device), mask.to(device))
        gate.append(out["gate_prob"].float().cpu().numpy())
        scores.append(out["relation_scores"].float().cpu().numpy())
    return np.concatenate(gate), np.concatenate(scores, 0)

def load_sgr_thresholds(report_path, kappa):
    rep = json.load(open(report_path))
    res = rep["results"][kappa]["per_relation"]
    thr = {r["relation"]: float(r["theta"]) for r in res
           if r.get("certifiable") and r.get("theta") is not None}
    return thr, rep.get("target_precision")

def graph_stats(edges):
    """edges: list of (h, r, t). Trả về mật độ + đường 2-hop (tổng + ma trận cặp stage)."""
    nodes = set()
    outdeg, indeg = defaultdict(int), defaultdict(int)
    out_stage = defaultdict(lambda: defaultdict(int))
    in_stage = defaultdict(lambda: defaultdict(int))
    for h, r, t in edges:
        nodes.add(h); nodes.add(t)
        outdeg[h] += 1; indeg[t] += 1
        s = STAGE_OF.get(r, "Other")
        out_stage[h][s] += 1
        in_stage[t][s] += 1
    mids = set(indeg) | set(outdeg)
    twohop = sum(indeg[m] * outdeg[m] for m in mids)
    pair = {f"{a}->{b}": 0 for a in STAGES for b in STAGES}
    for m in mids:
        if indeg[m] == 0 or outdeg[m] == 0:
            continue
        for a in STAGES:
            ia = in_stage[m].get(a, 0)
            if ia == 0:
                continue
            for b in STAGES:
                ob = out_stage[m].get(b, 0)
                if ob:
                    pair[f"{a}->{b}"] += ia * ob
    avg_out = (sum(outdeg.values()) / len(nodes)) if nodes else 0.0
    return {"n_nodes": len(nodes), "n_edges": len(edges), "avg_out_degree": round(avg_out, 4),
            "two_hop_paths": int(twohop), "two_hop_by_stage_pair": pair,
            "n_nodes_with_outdeg>=1": sum(1 for n in outdeg if outdeg[n] >= 1)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--code_dir", default=None)
    ap.add_argument("--project_root", default=None)
    ap.add_argument("--candidates_file", required=True)
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--sgr_report", required=True)
    ap.add_argument("--kappa", choices=["margin", "absolute"], default="margin")
    ap.add_argument("--gate_threshold", type=float, default=0.9)
    ap.add_argument("--out_kb", default="./dense_atomic2020_kb.csv")
    ap.add_argument("--out_stats", default="./kb_stats.json")
    ap.add_argument("--label_col", default="label")
    args = ap.parse_args()

    project_root = add_project_to_path(args.project_root)
    ensure_code_on_path(args.code_dir, project_root)
    ckpt_dir = Path(args.checkpoint_dir)
    cfg = load_training_config(ckpt_dir, override_test_file=args.candidates_file)
    label_to_id, id_to_label = load_label_map_from_checkpoint(ckpt_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, label_to_id, find_checkpoint(ckpt_dir, args.ckpt), device)
    rel_ids = model.relation_label_ids.cpu().numpy()
    name_of_col = {i: id_to_label[int(r)] for i, r in enumerate(rel_ids)}

    thr, ptarget = load_sgr_thresholds(args.sgr_report, args.kappa)
    print(f"[sgr] kappa={args.kappa} target_precision={ptarget}; quan hệ certifiable & ngưỡng:")
    for r, th in sorted(thr.items()):
        print(f"   {r:13s} theta={th:.4f}  (stage={STAGE_OF.get(r,'?')})")

    df = pd.read_csv(args.candidates_file)
    hcol, tcol = detect_cols(df)
    heads = df[hcol].astype(str).tolist(); tails = df[tcol].astype(str).tolist()
    print(f"[data] {len(heads)} cặp ứng viên")
    gate, scores = score_all(model, cfg, heads, tails, device)
    argmax = scores.argmax(1)
    srt = np.sort(scores, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    top1 = srt[:, -1]

    train = pd.read_csv(args.train_file)
    tlab = args.label_col
    base_edges = [(str(h), str(r), str(t)) for h, r, t in
                  zip(train[hcol if hcol in train.columns else "head"],
                      train[tlab], train[tcol if tcol in train.columns else "tail"])
                  if str(r) != getattr(cfg, "no_link_label", "NoLink")]
    base_triples = set(base_edges)

    inserted, seen = [], set()
    for i in range(len(heads)):
        r = name_of_col[int(argmax[i])]
        if r not in thr:
            continue
        if gate[i] < args.gate_threshold:
            continue
        kap = margin[i] if args.kappa == "margin" else top1[i]
        if kap < thr[r]:
            continue
        h, t = heads[i], tails[i]
        key = (h, r, t)
        if key in seen or key in base_triples:
            continue
        seen.add(key)
        inserted.append({"head": h, "relation": r, "tail": t,
                         "score_r": round(float(top1[i]), 4),
                         "kappa": round(float(kap), 4),
                         "gate_prob": round(float(gate[i]), 4),
                         "stage": STAGE_OF.get(r, "?")})

    pd.DataFrame(inserted).to_csv(args.out_kb, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"\n[KB] chèn {len(inserted)} cạnh -> {args.out_kb}")

    ins_edges = [(e["head"], e["relation"], e["tail"]) for e in inserted]
    per_rel = defaultdict(int); per_stage = defaultdict(int)
    for e in inserted:
        per_rel[e["relation"]] += 1; per_stage[e["stage"]] += 1
    print("[KB] cạnh theo quan hệ:")
    for r, n in sorted(per_rel.items(), key=lambda x: -x[1]):
        print(f"   {r:13s} {n}")
    print("[KB] cạnh theo stage:", dict(per_stage))

    before = graph_stats(base_edges)
    after = graph_stats(base_edges + ins_edges)
    new_2hop = after["two_hop_paths"] - before["two_hop_paths"]
    cross_before = sum(v for k, v in before["two_hop_by_stage_pair"].items() if k.split("->")[0] != k.split("->")[1])
    cross_after = sum(v for k, v in after["two_hop_by_stage_pair"].items() if k.split("->")[0] != k.split("->")[1])

    stats = {
        "target_precision": ptarget, "kappa": args.kappa, "gate_threshold": args.gate_threshold,
        "certifiable_relations": sorted(thr.keys()),
        "n_inserted": len(inserted),
        "inserted_per_relation": dict(per_rel),
        "inserted_per_stage": dict(per_stage),
        "graph_before": before, "graph_after": after,
        "new_two_hop_paths": int(new_2hop),
        "cross_stage_two_hop_before": int(cross_before),
        "cross_stage_two_hop_after": int(cross_after),
        "cross_stage_two_hop_added": int(cross_after - cross_before),
    }
    json.dump(stats, open(args.out_stats, "w"), indent=2, ensure_ascii=False)
    print(f"\n[STATS] -> {args.out_stats}")
    print(f"  nodes {before['n_nodes']} -> {after['n_nodes']}  | edges {before['n_edges']} -> {after['n_edges']}")
    print(f"  avg out-degree {before['avg_out_degree']} -> {after['avg_out_degree']}")
    print(f"  2-hop paths {before['two_hop_paths']} -> {after['two_hop_paths']}  (+{new_2hop})")
    print(f"  cross-stage 2-hop +{cross_after - cross_before}")
    print("\nGhi chú: precision chèn THẬT cần đo trên mẫu verify (bước kế). Đây là KB thô + liên kết.")

if __name__ == "__main__":
    main()

