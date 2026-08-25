
from __future__ import annotations
import argparse, json, datetime
import numpy as np
import pandas as pd

CORRECT = {"correct", "dung", "đúng", "1", "true", "yes", "accept"}
WRONG   = {"wrong", "sai", "0", "false", "no", "reject"}

GT_COLS = ["pair_id", "head", "tail", "asked_relation", "pred_relation",
           "stratum", "gate_prob", "kappa", "gold", "verdict", "reason_code",
           "n_votes", "vote_agree", "split", "cand_source", "source_pool"]

def norm_gold(v):
    s = str(v).strip().lower()
    if s in CORRECT: return 1
    if s in WRONG:   return 0
    return None

def to_gt_schema(ver: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame()
    df["pair_id"]        = ver["id"].astype(str)
    df["head"]           = ver["head"].astype(str)
    df["tail"]           = ver["tail"].astype(str)
    df["asked_relation"] = ver["relation"].astype(str)
    df["pred_relation"]  = ver["relation"].astype(str)
    df["stratum"]        = "posthoc_censored"
    df["gate_prob"]      = ver.get("gate_prob", np.nan)
    df["kappa"]          = ver.get("kappa", np.nan)
    df["gold"]           = ver["verdict"].map(norm_gold)
    df["verdict"]        = np.where(df["gold"] == 1, "accept", "reject")
    df["reason_code"]    = np.nan
    df["n_votes"]        = 1
    df["vote_agree"]     = 1.0
    df["split"]          = "test"
    df["cand_source"]    = ver.get("tier", np.nan)
    df["source_pool"]    = ver.get("source", np.nan)
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", required=True, help="CSV verify da dien verdict")
    ap.add_argument("--gt_calib", required=True)
    ap.add_argument("--gt_test", required=True)
    ap.add_argument("--out_prefix", default="gt_v3")
    args = ap.parse_args()

    ver = pd.read_csv(args.verify)
    need = {"id", "relation", "head", "tail", "verdict"}
    miss = need - set(ver.columns)
    if miss:
        raise SystemExit(f"File verify thieu cot: {miss}")

    new = to_gt_schema(ver)
    n_drop = int(new["gold"].isna().sum())
    if n_drop:
        print(f"[warn] {n_drop} dong verdict trong/khong ro -> bo")
        new = new.dropna(subset=["gold"])
    new["gold"] = new["gold"].astype(int)
    print(f"[verify] {len(new)} nhan | gold=1: {int(new.gold.sum())} "
          f"({new.gold.mean():.1%}) | quan he: {sorted(new.asked_relation.unique())}")
    print(new.groupby(["asked_relation", "source_pool"]).gold
             .agg(n="size", correct="sum").to_string())

    calib = pd.read_csv(args.gt_calib)
    test  = pd.read_csv(args.gt_test)
    for df in (calib, test):
        for c in GT_COLS:
            if c not in df.columns:
                df[c] = np.nan
    calib, test = calib[GT_COLS], test[GT_COLS]

    new_keys = set(zip(new["head"], new["asked_relation"], new["tail"]))
    def drop_dupes(df, name):
        mask = [k not in new_keys for k in zip(df["head"], df["asked_relation"], df["tail"])]
        n_rm = len(df) - sum(mask)
        if n_rm:
            print(f"[dedup] go {n_rm} cap trung khoi {name} cu (uu tien nhan verify moi)")
        return df[mask]
    calib = drop_dupes(calib, "calib")
    test  = drop_dupes(test, "test")

    test_v3 = pd.concat([test, new[GT_COLS]], ignore_index=True)

    calib.to_csv(f"{args.out_prefix}_calib.csv", index=False)
    test_v3.to_csv(f"{args.out_prefix}_test.csv", index=False)

    manifest = {
        "created": datetime.date.today().isoformat(),
        "note": ("gt_v3 = gt_v2 + nhan kiem dinh hau nghiem tu KB da chen. "
                 "Nhan verify TOAN BO o split=test, stratum=posthoc_censored "
                 "(mau kiem duyet: hop le do precision luat hien hanh, KHONG dung "
                 "hieu chuan theta moi)."),
        "sources": {"gt_calib_old": args.gt_calib, "gt_test_old": args.gt_test,
                    "verify": args.verify},
        "n_verify_added": int(len(new)),
        "n_calib": int(len(calib)), "n_test": int(len(test_v3)),
        "verify_by_relation_source": {
            f"{r}|{s}": {"n": int(g["gold"].size), "correct": int(g["gold"].sum())}
            for (r, s), g in new.groupby(["asked_relation", "source_pool"])},
    }
    json.dump(manifest, open(f"{args.out_prefix}_manifest.json", "w"),
              indent=2, ensure_ascii=False)
    print(f"\n[OK] {args.out_prefix}_calib.csv ({len(calib)}) | "
          f"{args.out_prefix}_test.csv ({len(test_v3)}, trong do {len(new)} posthoc)")
    print(f"     manifest -> {args.out_prefix}_manifest.json")

if __name__ == "__main__":
    main()

