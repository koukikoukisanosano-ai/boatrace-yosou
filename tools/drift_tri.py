"""締切1分前→確定で、市場がモデルの方へどれだけ動くかを 2連複と3連単で比べる（実際の記録の日）

  python tools/drift_tri.py --oos 'work/oos/*.json.gz'
使うもの: docs/live の odds（締切1分前に取り直した t・q。final=True のもの）、data/odds の確定オッズ、
         tools/oos_preds.py の学習に使っていない期間の予想（3連単120通り・2連単30通り）
"""
import argparse
import glob
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research as RS  # noqa: E402

QUI = [(a, b) for a in range(6) for b in range(a + 1, 6)]
EXA = [(a, b) for a in range(6) for b in range(6) if a != b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oos", default="work/oos/*.json.gz")
    a = ap.parse_args()
    P = {}
    for f in glob.glob(a.oos):
        d = json.loads(gzip.decompress(Path(f).read_bytes()))
        if "tri" not in d:
            continue
        for i, rid in enumerate(d["ids"]):
            if rid >= "20261120":
                P[rid] = (np.array(d["tri"][i]), np.array(d["ex"][i]))
    out = {"t": [], "q": [], "e": []}
    for f in sorted(glob.glob("docs/live/2026*.json")):
        day = Path(f).stem
        if day < "20261120":
            continue
        of = f"data/odds/{day[:4]}/{day}.json.gz"
        if not os.path.exists(of):
            continue
        FO = json.loads(gzip.decompress(open(of, "rb").read()))
        st = json.loads(Path(f).read_text())
        for k, o in (st.get("odds") or {}).items():
            rid = f"{day}-{k}"
            if not o.get("final") or rid not in P or k not in FO:
                continue
            tri, ex = P[rid]
            q = np.zeros(15)
            for j, (x, y) in enumerate(EXA):
                q[QUI.index(tuple(sorted((x, y))))] += ex[j]
            for b, pf in (("t", tri), ("q", q), ("e", ex)):
                o1, of_ = o.get(b), FO[k].get(b)
                if not o1 or not of_ or len(o1) != len(pf) or len(of_) != len(pf):
                    continue
                o1 = np.array([x if x and x > 0 else np.nan for x in o1], float)
                of_ = np.array([x if x and x > 0 else np.nan for x in of_], float)
                if np.isnan(o1).sum() > 3 or np.isnan(of_).sum() > 3:
                    continue
                i1 = np.nan_to_num(1 / o1); i2 = np.nan_to_num(1 / of_)
                p1 = i1 / i1.sum(); p2 = i2 / i2.sum()
                ok = (p1 > 0) & (p2 > 0)
                out[b].append((np.log(np.clip(pf, 1e-7, 1))[ok], np.log(p1[ok]), np.log(p2[ok]), o1[ok]))
    for b, name in (("q", "2連複"), ("e", "2連単"), ("t", "3連単")):
        rows = out[b]
        if not rows:
            print(name, "データなし"); continue
        lf = np.concatenate([r[0] for r in rows]); l1 = np.concatenate([r[1] for r in rows]); l2 = np.concatenate([r[2] for r in rows])
        o1 = np.concatenate([r[3] for r in rows])
        dis = lf - l1; dr = l2 - l1
        print(f"{name}: {len(rows)}レース  不一致と動きの相関 {np.corrcoef(dis, dr)[0, 1]:.3f}  傾き {(dis * dr).sum() / (dis * dis).sum():.3f}  動きの大きさ(対数の標準偏差) {dr.std():.3f}")
        for lo, hi in ((0.3, 0.7), (0.7, 1.2), (1.2, 9)):
            m = (dis >= lo) & (dis < hi) & (o1 >= 5)
            if m.sum() >= 20:
                print(f"   予想が市場より{lo}〜{hi}（対数）高い組（1分前5倍以上） n={m.sum()}  確定までに縮まった割合 {np.mean(dr[m]) / np.mean(dis[m]):.2f}")


if __name__ == "__main__":
    main()
