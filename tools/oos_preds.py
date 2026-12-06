"""学習に使っていない期間の予想を作る（市場を織り込むモデルの材料）。

  python tools/oos_preds.py --work work/full --from 2025-04-01 --to 2025-06-30 --out work/oos_2025Q2.json.gz

- --from より前の日のデータだけで今の作り（展開 v1 ＋ 全体モデル、半々）を学習し、--from〜--to の全レースを予想する
- 出力（gzip の JSON）: {"from","to","ids":[...], "ex":[[2連単30通り]], "tri":[[3連単120通り（research.TRI の順）]], "win":[[単勝6艇]], "races":{id: {payouts, refunds, place}}}
  ids は "YYYYMMDD-場-R"（data/odds のキーと同じ）
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_eval as RE  # noqa: E402
import tenkai as TK  # noqa: E402
import train as T  # noqa: E402
from combo_exp import gbm_tri, geo, tenkai_tri  # noqa: E402

t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--from", dest="d0", required=True)
    ap.add_argument("--to", dest="d1", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ra = SimpleNamespace(iters=600, lr=0.05, leaves=31)

    df, feats = TK.load(Path(a.work))
    df = df[df.place.notna()].copy()
    df["date"] = df.date.astype(str).str[:10]
    df = df[df.date <= a.d1]
    tr = df[df.date < a.d0]; va = df[df.date >= a.d0]
    vc = T.venue_course_rates(tr); tr, va = T.fill_vc(tr, vc), T.fill_vc(va, vc)
    base = [f for f in feats if f in tr.columns and not tr[f].isna().all()]
    del df
    ids, present, place, _ = TK.race_tensor(va, base)
    log(f"学習 {tr.race.nunique()} レース（{tr.date.min()}〜{tr.date.max()}） / 予想 {len(ids)} レース（{a.d0}〜{a.d1}）")

    g = gbm_tri(tr, va, base, ids, present); log("全体モデル")
    k = tenkai_tri(tr, va, base, ids, "v1", ra); log("展開 v1")
    tri = geo(k, g)
    bp = RE.bet_probs(tri)

    races = {}
    want = set(ids)
    for ln in open(Path(a.work) / "races.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if r["id"] in want:
            races[r["id"]] = {"payouts": {b: r.get("payouts", {}).get(b, []) for b in ("win", "exacta", "quinella", "trifecta")},
                              "refunds": r.get("refunds") or []}
    for i, rid in enumerate(ids):
        if rid in races:
            races[rid]["place"] = [int(x) if x == x else 0 for x in place[i]]
    out = {"from": a.d0, "to": a.d1, "ids": list(map(str, ids)),
           "ex": np.round(bp["exacta"], 6).tolist(), "tri": np.round(tri, 7).tolist(), "win": np.round(bp["win"], 6).tolist(), "races": races}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(gzip.compress(json.dumps(out, separators=(",", ":")).encode()))
    log("書き出し", a.out, f"{Path(a.out).stat().st_size / 1e6:.1f}MB")


if __name__ == "__main__":
    main()
