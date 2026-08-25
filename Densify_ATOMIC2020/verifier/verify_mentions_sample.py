
import argparse
import math
import pandas as pd

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)

CRITERIA = """Ban dang kiem tra canh 'mentions' cua do thi tri thuc.
Canh (event, mentions, object) dung khi OBJECT that su duoc DE CAP trong event
voi DUNG nghia thuc the do (khong phai dong am / nghia khac).

Vi du:
- event "personx watches a movie", object "watch" -> WRONG_SENSE
  (watch o day la dong tu xem, khong phai object dong ho)
- event "personx buys a new phone", object "phone" -> CORRECT
- event "personx feels happy", object "happy hour" -> SPURIOUS (khong lien quan)

Voi moi dong, tra ve JSON array:
[{"id": "...", "verdict": "correct" | "wrong_sense" | "spurious"}]
Chi tra JSON, khong giai thich."""

def make_prompt(df):
    lines = [CRITERIA, "", "Cac canh can cham:"]
    for _, r in df.iterrows():
        lines.append(f'{{"id": "{r["id"]}", "event": "{r["head"]}", "object": "{r["tail"]}"}}')
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mentions", default=None, help="mentions_edges.csv (head=event, tail=object)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--stratify_by_object_freq", action="store_true",
                    help="chia deu theo tan suat object (bat hub-object neu con)")
    ap.add_argument("--make_prompt", action="store_true", help="xuat prompt LLM thay vi CSV")
    ap.add_argument("--score", default=None, help="CSV da dien cot verdict -> tinh precision")
    ap.add_argument("--out", default="mentions_verify.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.score:
        df = pd.read_csv(args.score)
        df = df.dropna(subset=["verdict"])
        df["verdict"] = df["verdict"].str.strip().str.lower()
        n = len(df)
        k = int((df.verdict == "correct").sum())
        lo, hi = wilson(k, n)
        print(f"n={n} | correct={k} | precision={k/n:.3f}  Wilson95=[{lo:.3f},{hi:.3f}]")
        print("Phan ra:", df.verdict.value_counts().to_dict())
        return

    df = pd.read_csv(args.mentions)
    if "event" in df.columns and "head" not in df.columns:
        df = df.rename(columns={"event": "head", "object": "tail"})
    df = df[["head", "tail"]].dropna().drop_duplicates()

    if args.stratify_by_object_freq:
        freq = df["tail"].value_counts()
        df["_bucket"] = pd.cut(df["tail"].map(freq), bins=[0, 1, 5, 50, 1e9],
                               labels=["unique", "rare", "common", "hub"])
        parts = []
        per = max(1, args.n // df["_bucket"].nunique())
        for _, g in df.groupby("_bucket", observed=True):
            parts.append(g.sample(min(per, len(g)), random_state=args.seed))
        samp = pd.concat(parts).drop(columns=["_bucket"])
    else:
        samp = df.sample(min(args.n, len(df)), random_state=args.seed)

    samp = samp.reset_index(drop=True)
    samp.insert(0, "id", [f"m{i:04d}" for i in range(len(samp))])

    if args.make_prompt:
        open(args.out, "w").write(make_prompt(samp))
        print(f"[OK] prompt {len(samp)} canh -> {args.out}")
    else:
        samp["verdict"] = ""
        samp.to_csv(args.out, index=False)
        print(f"[OK] {len(samp)} canh -> {args.out}. Dien cot verdict roi chay --score.")

if __name__ == "__main__":
    main()

