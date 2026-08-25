from pathlib import Path
import os
import re
import sys
import json
import argparse
from collections import defaultdict, Counter

import pandas as pd
from tqdm import tqdm

PERCEPTUAL_RELATIONS = {"ObjectUse", "AtLocation", "MadeUpOf", "HasProperty",
                        "CapableOf", "isFilledBy", "IsA", "PartOf"}
EVENT_STAGE_RELATIONS = {
    "Causes", "HinderedBy", "IsAfter", "IsBefore", "HasSubEvent",
    "xNeed", "xAttr", "xEffect", "xReason",
    "Desires", "NotDesires", "xIntent", "xWant", "xReact",
    "oEffect", "oReact", "oWant",
}

GENERIC_BLOCKLIST = {
    "them", "they", "good", "money", "take", "more", "look", "help", "learn",
    "will", "talk", "call", "show", "think", "person", "people", "man", "woman",
    "thing", "time", "day", "way", "place", "other", "others", "some", "part",
    "lot", "kind", "type", "area", "hand", "work", "home", "life", "someone",
    "something", "anything", "everything", "personx", "persony", "personz",
}
STOPWORD_HEADS = {"with", "of", "to", "in", "on", "at", "for", "by", "from",
                  "the", "a", "an", "and", "or", "his", "her", "their", "some",
                  "be", "is", "are", "was", "it", "that", "this"}

_PERSON_RE = re.compile(r"person[xyz]")
_TOKEN_RE = re.compile(r"[a-z]+")

def stem_light(word: str) -> str:
    w = word.lower()
    if len(w) <= 3: return w
    if w.endswith('ies'): return w[:-3] + 'y'
    if w.endswith('ing'): return w[:-3]
    if w.endswith('ed'):  return w[:-2]
    if w.endswith('es') and not w.endswith('sses'): return w[:-2]
    if w.endswith('s') and not w.endswith('ss'):    return w[:-1]
    return w

def noun_stem(word: str) -> str:
    """FIX 5: stem CHI so nhieu (khong go ing/ed) — dung cho khop key 1-token.
    'sweating' giu nguyen (khong ve 'sweat'); 'apples'->'apple'; 'dishes'->'dish'."""
    w = word.lower()
    if len(w) <= 3: return w
    if w.endswith('ies'): return w[:-3] + 'y'
    if w.endswith('es') and len(w) > 4 and (w[-3] in 'sxz' or w[-4:-2] in ('ch', 'sh')):
        return w[:-2]
    if w.endswith('s') and not w.endswith('ss'): return w[:-1]
    return w

def tokenize_surface(text: str) -> list:
    t = _PERSON_RE.sub(" ", str(text).lower())
    return _TOKEN_RE.findall(t)

def tokenize_stemmed(text: str) -> list:
    t = _PERSON_RE.sub(" ", str(text).lower())
    return [stem_light(x) for x in _TOKEN_RE.findall(t)]

def extract_from_normalized(input_dir, splits, build_dataset_dir, kb_final=None):
    """Che do A: tu trich object (head Perceptual) + event (node Affordance/Inferential)."""
    sys.path.insert(0, os.path.abspath(build_dataset_dir))
    from dataset_builder.build_dataset import read_normalized_split, SPLIT_FILES
    objects, events = set(), set()
    for split in splits.split(","):
        split = split.strip()
        fname = SPLIT_FILES.get(split, f"{split}.csv")
        triples, _ = read_normalized_split(Path(input_dir) / fname, split,
                                           exclude_relations=set())
        for ex in triples:
            if ex.relation in PERCEPTUAL_RELATIONS:
                objects.add(ex.head)
            elif ex.relation in EVENT_STAGE_RELATIONS:
                events.add(ex.head); events.add(ex.tail)
    if kb_final and os.path.exists(kb_final):
        kb = pd.read_csv(kb_final)
        events.update(kb["head"].astype(str)); events.update(kb["tail"].astype(str))
    return list(events), list(objects)

def build_mentions_edges(event_nodes, object_inventory,
                         min_len=4, max_events_per_object=400):
    print("Chuan hoa & gom nhom Object Inventory...")
    key_to_display = {}
    first_token_index = defaultdict(list)
    single_index = {}
    for obj in object_inventory:
        obj_str = str(obj).strip()
        if "<person" in obj_str.lower():
            continue
        raw_toks = tokenize_stemmed(obj_str)
        raw_surface = tokenize_surface(obj_str)
        if len(raw_toks) > 4 or not raw_toks:
            continue
        toks = tuple(t for t in raw_toks if t not in GENERIC_BLOCKLIST)
        if not toks:
            continue
        if len(toks) != len(raw_toks):
            continue
        if toks[0] in STOPWORD_HEADS:
            continue
        if len(toks) == 1:
            nkey = noun_stem(raw_surface[0]) if raw_surface else toks[0]
            if len(nkey) < min_len or nkey in GENERIC_BLOCKLIST:
                continue
            if nkey not in single_index:
                single_index[nkey] = obj_str
            continue
        if toks not in key_to_display:
            key_to_display[toks] = obj_str
            first_token_index[toks[0]].append(toks)
    print(f"  -> {len(key_to_display)} object key sau loc")

    print(f"Quet {len(event_nodes)} Event Nodes...")
    raw = []
    per_object = Counter()
    for event in tqdm(event_nodes, desc="Xay cau mentions"):
        etoks = tokenize_stemmed(event)
        esurf = tokenize_surface(event)
        enoun = {noun_stem(w) for w in esurf}
        n = len(etoks)
        matched = set()
        for i, tk in enumerate(etoks):
            for key in first_token_index.get(tk, ()):
                L = len(key)
                if key in matched or L > n - i:
                    continue
                if all(etoks[i + j] == key[j] for j in range(L)):
                    matched.add(key)
        single_hits = {(nkey,) for nkey in (enoun & set(single_index))}
        for hit in single_hits:
            matched.add(hit)
            key_to_display.setdefault(hit, single_index[hit[0]])
        for key in matched:
            obj = key_to_display[key]
            if str(event).strip() == obj:
                continue
            if len(set(key)) / max(len(set(etoks)), 1) >= 0.8:
                continue
            raw.append((str(event).strip(), obj))
            per_object[obj] += 1

    hubs = {o for o, c in per_object.items() if c > max_events_per_object}
    edges = [(ev, obj) for ev, obj in raw if obj not in hubs]
    print(f"  -> {len(edges)} canh (loai {len(hubs)} hub object > {max_events_per_object})")
    return edges, per_object, hubs

def main():
    ap = argparse.ArgumentParser(description="Build Mentions Edges (event -> object)")
    ap.add_argument("--input_dir", default=None, help="[A] thu muc normalized CSVs")
    ap.add_argument("--splits", default="train,dev", help="[A] splits gop, vd train,dev,test")
    ap.add_argument("--build_dataset_dir", default=".", help="[A] thu muc chua build_dataset.py")
    ap.add_argument("--kb_final", default=None, help="[A] them event node tu KB densified (tuy chon)")
    ap.add_argument("--event_file", default=None, help="[B] CSV cot 'event'")
    ap.add_argument("--object_file", default=None, help="[B] CSV cot 'object'")
    ap.add_argument("--out_edges", default="mentions_edges.csv")
    ap.add_argument("--out_stats", default="mentions_stats.json")
    ap.add_argument("--min_len", type=int, default=4)
    ap.add_argument("--max_events_per_object", type=int, default=400)
    args = ap.parse_args()

    if args.input_dir:
        print(f"[che do A] tu trich tu {args.input_dir} splits={args.splits}")
        event_nodes, object_inventory = extract_from_normalized(
            args.input_dir, args.splits, args.build_dataset_dir, args.kb_final)
    elif args.event_file and args.object_file:
        print("[che do B] doc event_file + object_file")
        event_nodes = pd.read_csv(args.event_file)["event"].dropna().unique().tolist()
        object_inventory = pd.read_csv(args.object_file)["object"].dropna().unique().tolist()
    else:
        ap.error("Can --input_dir (che do A) HOAC --event_file + --object_file (che do B)")

    print(f"[inventory] {len(object_inventory)} object node, {len(event_nodes)} event node")
    edges, per_object, hubs = build_mentions_edges(
        event_nodes, object_inventory,
        min_len=args.min_len, max_events_per_object=args.max_events_per_object)

    df = pd.DataFrame(edges, columns=["head", "tail"]).drop_duplicates()
    df.insert(1, "relation", "mentions")
    df["confidence"] = 1.0
    df["source"] = "heuristic_mentions"
    df.to_csv(args.out_edges, index=False)

    stats = {
        "n_object_nodes": len(object_inventory),
        "n_event_nodes": len(event_nodes),
        "n_mentions_edges_final": int(len(df)),
        "n_events_with_mention": int(df["head"].nunique()),
        "n_objects_mentioned": int(df["tail"].nunique()),
        "mentions_bridge_coverage": round(df["head"].nunique() / max(len(event_nodes), 1), 4),
        "n_hub_objects_removed": len(hubs),
        "hub_objects_top": dict(Counter({o: per_object[o] for o in hubs}).most_common(30)),
        "top_objects": dict(Counter(df["tail"]).most_common(30)),
        "note": "Huong canh: event -> mentions -> object. Loai rieng, KHONG tron vao 21 quan he.",
    }
    json.dump(stats, open(args.out_stats, "w"), indent=2, ensure_ascii=False)
    print(f"[OK] {len(df)} canh mentions -> {args.out_edges}")
    print(f"     phu {stats['n_events_with_mention']} event "
          f"({stats['mentions_bridge_coverage']:.1%}), {stats['n_objects_mentioned']} object "
          f"| hub loai: {len(hubs)}")

if __name__ == "__main__":
    main()
