from __future__ import annotations
import argparse, math
from pathlib import Path
import pandas as pd

CORRECT = {"correct","dung","đúng","1","true","yes","accept"}

REL_DEFS = {
 "xAttr":"head lam noi bat TINH CACH/thuoc tinh cua PersonX o tail",
 "xReact":"tail la CAM XUC cua PersonX sau head",
 "xIntent":"tail la Y DINH cua PersonX truoc/khi lam head",
 "oEffect":"tail la HE QUA len nguoi khac (PersonY/others) do head",
 "oReact":"tail la CAM XUC cua nguoi khac sau head",
 "HasProperty":"tail la THUOC TINH cua head (thuc the)",
 "HasSubEvent":"tail la BUOC CON xay ra ben trong head",
 "xWant":"tail la DIEU PersonX MUON lam sau head",
 "xNeed":"tail la DIEU PersonX CAN lam TRUOC head",
 "xEffect":"tail la HE QUA len PersonX do head",
 "HinderedBy":"tail la thu CAN TRO head xay ra",
 "IsAfter":"head xay ra SAU tail", "IsBefore":"head xay ra TRUOC tail",
 "AtLocation":"head thuong o VI TRI tail","ObjectUse":"head duoc DUNG DE tail",
 "CapableOf":"head CO KHA NANG tail","Desires":"head MUON tail","NotDesires":"head KHONG MUON tail",
 "oWant":"tail la dieu NGUOI KHAC muon sau head","isFilledBy":"tail lap day cho trong ___ trong head",
 "MadeUpOf":"head duoc CAU THANH tu tail",
}

def wilson(k,n,z=1.96):
    if n==0: return (0.0,1.0)
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n)
    m=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return ((c-m)/d,(c+m)/d)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--kbs",nargs="+",help="1+ kb_final.csv (can cot head,relation,tail; tier/cand_source neu co)")
    ap.add_argument("--tier",default=None,help="loc theo tier (vd uncertified). Bo qua neu dung --relations")
    ap.add_argument("--relations",default=None,help="CSV quan he chi dinh (thay cho --tier)")
    ap.add_argument("--n_per_cell",type=int,default=50,help="so canh moi (quan_he x nguon)")
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--out",default="verify_kb.csv")
    ap.add_argument("--make_prompt",action="store_true")
    ap.add_argument("--labeled",default=None,help="[make_prompt] CSV da sample")
    ap.add_argument("--score",default=None,help="CSV da dien verdict -> precision")
    args=ap.parse_args()

    if args.score:
        d=pd.read_csv(args.score).dropna(subset=["verdict"])
        d["ok"]=d.verdict.astype(str).str.strip().str.lower().isin(CORRECT)
        print("=== PRECISION per (relation x source) ===")
        g=d.groupby(["relation","source"]).ok.agg(["size","sum"]).reset_index()
        g["prec"]=(g["sum"]/g["size"]).round(3)
        g[["lo","hi"]]=g.apply(lambda r: pd.Series(wilson(int(r["sum"]),int(r["size"]))),axis=1).round(3)
        print(g.to_string(index=False))
        print("\n=== per relation (gop nguon) ===")
        g2=d.groupby("relation").ok.agg(["size","sum"]).reset_index()
        g2["prec"]=(g2["sum"]/g2["size"]).round(3)
        g2[["lo","hi"]]=g2.apply(lambda r: pd.Series(wilson(int(r["sum"]),int(r["size"]))),axis=1).round(3)
        print(g2.sort_values("prec").to_string(index=False))
        print("\nNGUONG HANH DONG: prec>=0.70 giu | 0.6-0.7 siet gate 0.95 | <0.6 loai khoi nguon do")
        return

    if args.make_prompt:
        d=pd.read_csv(args.labeled)
        lines=["Ban tham dinh canh do thi tri thuc ATOMIC2020.",
               "Voi moi dong, xet bo ba (head, relation, tail) co HOP LY thuong thuc khong.",
               "Dinh nghia quan he lien quan:"]
        for r in sorted(d.relation.unique()):
            if r in REL_DEFS: lines.append(f"  - {r}: {REL_DEFS[r]}")
        lines+=["","Tra ve DUY NHAT JSON array: [{\"id\":\"...\",\"verdict\":\"correct\"|\"wrong\"}]",
                "wrong = vo ly / sai chieu / sai quan he / node rac.","","DU LIEU:"]
        for _,r in d.iterrows():
            lines.append(f'{{"id":"{r["id"]}","head":"{r["head"]}","relation":"{r["relation"]}","tail":"{r["tail"]}"}}')
        Path(args.out).write_text("\n".join(lines))
        print(f"[OK] prompt {len(d)} canh -> {args.out}")
        return

    assert args.kbs, "can --kbs"
    frames=[]
    for p in args.kbs:
        df=pd.read_csv(p)
        df["source"]=Path(p).parent.name
        frames.append(df)
    kb=pd.concat(frames,ignore_index=True)
    if args.relations:
        rels={x.strip() for x in args.relations.split(",")}
        kb=kb[kb.relation.isin(rels)]
    elif args.tier and "tier" in kb.columns:
        kb=kb[kb.tier==args.tier]
    else:
        raise SystemExit("can --tier (va KB co cot tier) hoac --relations")
    if not len(kb): raise SystemExit("khong co canh khop dieu kien loc")

    parts=[]
    for (rel,src),g in kb.groupby(["relation","source"]):
        parts.append(g.sample(min(args.n_per_cell,len(g)),random_state=args.seed))
    samp=pd.concat(parts).reset_index(drop=True)
    samp=samp.sample(frac=1.0,random_state=args.seed).reset_index(drop=True)
    samp.insert(0,"id",[f"v{i:04d}" for i in range(len(samp))])
    samp["verdict"]=""
    cols=["id","relation","source","head","tail"]+ \
         [c for c in ("gate_prob","kappa","tier") if c in samp.columns]+["verdict"]
    samp[cols].to_csv(args.out,index=False)
    print(f"[OK] {len(samp)} canh -> {args.out}")
    print(samp.groupby(["relation","source"]).size().to_string())

if __name__=="__main__":
    main()

