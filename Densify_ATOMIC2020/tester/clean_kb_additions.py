from __future__ import annotations
import argparse, json, re, functools
from collections import Counter
import pandas as pd

_PERSON_RE = re.compile(r"<person[xyz]>(?:'s|’s)?")

def _core(text: str) -> str:
    """Tail sau khi bỏ placeholder, lowercase, gọn khoảng trắng."""
    t = _PERSON_RE.sub(" ", str(text).lower())
    return re.sub(r"\s+", " ", t).strip(" .!?,")

JUNK_TAIL_EXACT = {
    "no effect", "none", "nothing", "nothing happens", "no reaction",
    "is good", "is bad", "is neutral", "is fine", "is ok", "is okay",
    "is normal", "feels normal", "is happy.", "unknown", "n/a",
}

_OK_AFTER_WANTS_TO = {
    "be", "have", "get", "go", "do", "make", "take", "see", "eat", "know",
    "help", "find", "keep", "feel", "stay", "come", "give", "buy", "say",
}
_COMMON_VERB_SUFFIX = re.compile(r".*(ate|ize|ify|en)$")

JUNK_TAIL_PATTERNS = [
    re.compile(r"^wants to (?:a|an|the|some|money|food)\b"),
    re.compile(r"^wants to (?:because|since|so that)\b"),
    re.compile(r"^wants to (?:for|of|with|about)\b"),
    re.compile(r"^wants to (?:is|are|was|were)\b"),
]

def is_junk_tail(tail: str) -> tuple[bool, str]:
    c = _core(tail)
    if c in JUNK_TAIL_EXACT:
        return True, "junk_exact"
    for pat in JUNK_TAIL_PATTERNS:
        if pat.search(c):
            return True, f"junk_pattern:{pat.pattern[:30]}"
    if len(c) <= 2:
        return True, "junk_too_short"
    return False, ""

def filter_junk_nodes(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    reasons = Counter()
    keep = []
    for t in df["tail"]:
        bad, why = is_junk_tail(t)
        keep.append(not bad)
        if bad:
            reasons[why] += 1
    report["junk_nodes"] = {"removed": int(len(keep) - sum(keep)),
                            "reasons": dict(reasons)}
    return df[pd.Series(keep, index=df.index)]

JACCARD_TH = 0.7
CONTAINMENT_TH = 0.9

_STOPWORDS = {
    "to","a","an","the","is","are","was","were","be","being","been","of","in",
    "on","at","for","with","about","against","between","into","through","during",
    "before","after","from","up","down","out","off","over","under","again","then",
    "once","here","there","when","where","why","how","all","any","both","each",
    "few","more","most","other","some","such","no","nor","not","only","own","same",
    "so","than","too","very","can","will","just","don","should","now","and","or",
    "it","this","that","he","she","they","we","you","i","his","her","their","my","your",
}
_TOKEN_RE = re.compile(r"[a-z]+")

def stem_light(w: str) -> str:
    if len(w) <= 3: return w
    if w.endswith("ies"): return w[:-3] + "y"
    if w.endswith("ing"): return w[:-3]
    if w.endswith("ed"):  return w[:-2]
    if w.endswith("es") and not w.endswith("sses"): return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):    return w[:-1]
    return w

@functools.lru_cache(maxsize=1_000_000)
def _content_tokens(text: str) -> frozenset:
    t = _PERSON_RE.sub(" ", text.lower())
    return frozenset(stem_light(x) for x in _TOKEN_RE.findall(t) if x not in _STOPWORDS)

def is_paraphrase(head: str, tail: str) -> bool:
    th, tt = _content_tokens(head), _content_tokens(tail)
    if not th or not tt: return False
    inter = len(th & tt)
    if inter == 0: return False
    return (inter / len(th | tt) >= JACCARD_TH
            or inter / min(len(th), len(tt)) >= CONTAINMENT_TH)

def filter_paraphrase(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    mask = [not is_paraphrase(h, t) for h, t in zip(df["head"], df["tail"])]
    report["paraphrase"] = {"removed": int(len(mask) - sum(mask))}
    return df[pd.Series(mask, index=df.index)]

TAIL_CAP_ABS = 20
TAIL_CAP_FRAC = 0.02

def filter_hub_tails(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    df = df.copy()
    df["_tc"] = [_core(t) for t in df["tail"]]
    rel_sizes = df["relation"].value_counts().to_dict()
    capped = Counter(); keep_idx = []
    for (rel, tc), g in df.groupby(["relation", "_tc"], sort=False):
        cap = min(TAIL_CAP_ABS, max(5, int(TAIL_CAP_FRAC * rel_sizes[rel])))
        if len(g) <= cap:
            keep_idx.extend(g.index)
        else:
            g = g.sort_values("kappa", ascending=False)
            keep_idx.extend(g.index[:cap])
            capped[f"{rel}|{tc}"] += len(g) - cap
    report["hub_tails"] = {"removed": int(sum(capped.values())),
                           "top_capped": dict(capped.most_common(30))}
    return df.loc[sorted(keep_idx)].drop(columns=["_tc"])

def apply_all(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {"n_in": len(df)}
    df = filter_junk_nodes(df, report)
    df = filter_paraphrase(df, report)
    df = filter_hub_tails(df, report)
    report["n_out"] = len(df)
    report["per_relation_out"] = df["relation"].value_counts().to_dict()
    return df, report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_kb", required=True)
    ap.add_argument("--out_kb", required=True)
    ap.add_argument("--out_report", default="kb_clean_report.json")
    args = ap.parse_args()
    df = pd.read_csv(args.in_kb)
    out, report = apply_all(df)
    out.to_csv(args.out_kb, index=False)
    json.dump(report, open(args.out_report, "w"), indent=2, ensure_ascii=False)
    print(f"[OK] {report['n_in']} -> {report['n_out']} cạnh")
    for k in ("junk_nodes", "paraphrase", "hub_tails"):
        print(f"  {k}: -{report[k]['removed']}")

if __name__ == "__main__":
    main()

