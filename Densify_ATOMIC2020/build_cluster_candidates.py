from __future__ import annotations
import argparse, os, sys, csv, random
from pathlib import Path
from itertools import combinations
from collections import defaultdict

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["intra", "inter_lexical", "inter_random"])
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--build_dataset_dir", default=".")
    ap.add_argument("--exclude_relations", default="Causes,xReason")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_candidates", type=int, default=30_000_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_pairs_per_cluster", type=int, default=0,
                    help="0=khong gioi han; >0 cap so cap moi cluster (chong cluster khong lo)")
    ap.add_argument("--inter_sim", type=float, default=0.34,
                    help="[inter_lexical] nguong jaccard head de coi 2 cluster lien quan")
    ap.add_argument("--inter_pairs_per_cluster", type=int, default=20,
                    help="[inter_*] so cluster doi tac moi cluster nguon")
    ap.add_argument("--inter_tails_per_partner", type=int, default=3,
                    help="[inter_*] so tail lay tu moi cluster doi tac")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    sys.path.insert(0, str(Path(args.build_dataset_dir).resolve()))
    from dataset_builder.build_dataset import (read_normalized_split, build_pools, split_csv_set,
                               SPLIT_FILES, is_paraphrase, jaccard,
                               relation_schema_status, is_schema_mismatch,
                               tokenize_for_similarity)

    exclude = split_csv_set(args.exclude_relations)

    triples = []
    for split in args.splits.split(","):
        split = split.strip()
        t, _ = read_normalized_split(Path(args.input_dir) / SPLIT_FILES.get(split, f"{split}.csv"),
                                     split, exclude_relations=exclude)
        triples.extend(t)
    pools = build_pools(triples)
    adjacency = pools["adjacency"]
    positive_pairs = pools["positive_pairs"]
    print(f"[data] {len(triples)} triples | {len(adjacency)} cluster (base event)")

    def cluster_nodes(base):
        nodes = {base}
        for _, t in adjacency[base]:
            nodes.add(t)
        return list(nodes)

    seen = set()
    n_out = 0
    os.makedirs(Path(args.out).parent, exist_ok=True)

    def emit(writer, h, t, src):
        nonlocal n_out
        if h == t:
            return
        key = (h, t)
        if key in seen or key in positive_pairs:
            return
        if is_paraphrase(h, t):
            return
        seen.add(key)
        writer.writerow([h, t, src])
        n_out += 1

    f = open(args.out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["head", "tail", "cand_source"])

    bases = list(adjacency.keys())

    if args.mode == "intra":
        for base in bases:
            if n_out >= args.max_candidates:
                break
            nodes = cluster_nodes(base)
            pairs = list(combinations(nodes, 2))
            if args.max_pairs_per_cluster and len(pairs) > args.max_pairs_per_cluster:
                pairs = rng.sample(pairs, args.max_pairs_per_cluster)
            for a, b in pairs:
                emit(w, a, b, "intra")
                emit(w, b, a, "intra")
                if n_out >= args.max_candidates:
                    break

    else:
        if args.mode == "inter_lexical":
            tok2base = defaultdict(list)
            base_tokens = {}
            for base in bases:
                toks = tokenize_for_similarity(base)
                base_tokens[base] = toks
                for tk in toks:
                    tok2base[tk].append(base)

        for base in bases:
            if n_out >= args.max_candidates:
                break
            src_nodes = cluster_nodes(base)

            if args.mode == "inter_lexical":
                cand_partners = set()
                for tk in base_tokens[base]:
                    cand_partners.update(tok2base.get(tk, ()))
                cand_partners.discard(base)
                scored = [(p, jaccard(base, p)) for p in cand_partners]
                scored = [(p, s) for p, s in scored if s >= args.inter_sim]
                scored.sort(key=lambda x: -x[1])
                partners = [p for p, _ in scored[:args.inter_pairs_per_cluster]]
            else:
                partners = rng.sample(bases, min(args.inter_pairs_per_cluster, len(bases)))

            for p in partners:
                pnodes = cluster_nodes(p)
                if len(pnodes) > args.inter_tails_per_partner:
                    pnodes = rng.sample(pnodes, args.inter_tails_per_partner)
                for a in src_nodes:
                    for b in pnodes:
                        emit(w, a, b, args.mode)
                        if n_out >= args.max_candidates:
                            break
                    if n_out >= args.max_candidates:
                        break
                if n_out >= args.max_candidates:
                    break

    f.close()
    print(f"[OK] mode={args.mode} -> {n_out:,} candidate -> {args.out}")
    if n_out >= args.max_candidates:
        print(f"     (cham tran max_candidates={args.max_candidates:,}; tang neu can them)")

if __name__ == "__main__":
    main()

