"""モーター・ボートの入れ替えを考える作り方（MOTOR_FIX=1）で、予想が良くなるかを確かめる。

  MOTOR_FIX=0 node tools/build_dataset.mjs work/full0
  MOTOR_FIX=1 node tools/build_dataset.mjs work/full1
  python tools/motor_exp.py --a work/full0 --b work/full1 [--valid-from 2026-04-01] [--valid-to 2026-11-29]

同じ設定の木（LightGBM）を、それぞれの表で学習して、検証期間の 1着・2着以内・2連複（1着の確率から順に引いた近似）を比べる。
全レースと、入れ替えから60日以内のレース（入れ替え直後の節を含む）に分けて、レースごとの差と標準誤差を出す。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402
from laps_exp import fit, quinella_eval, race_norm  # noqa: E402

t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def load(work, v0, v1):
    df = pd.read_csv(Path(work) / "features.tsv", sep="\t", low_memory=False)
    df = df[df.place.notna()].copy()
    df["date"] = df.date.astype(str).str[:10]
    df = df[df.date <= v1]
    meta = ["race", "date", "place", "preview"]
    feats = [c for c in df.columns if c not in meta]
    tr, va = df[df.date < v0], df[df.date >= v0]
    vc = T.venue_course_rates(tr)
    tr, va = T.fill_vc(tr, vc), T.fill_vc(va, vc)
    feats = [f for f in feats if not tr[f].isna().all()]
    return tr, va, feats


def evaluate(tr, va, feats):
    mw = fit(tr, va, feats, 1)
    m2 = fit(tr, va, feats, 2)
    pw = race_norm(va, mw.predict_proba(va[feats])[:, 1])
    p2 = m2.predict_proba(va[feats])[:, 1]
    win = (va.place == 1).to_numpy()
    ll_w = pd.Series(-np.log(np.clip(pw, 1e-9, 1)), index=va.index)[win].groupby(va.race[win]).sum()
    top = pd.Series(pw, index=va.index).groupby(va.race).idxmax()
    acc_w = pd.Series((va.loc[top.values].place == 1).astype(float).to_numpy(), index=top.index)
    y2 = (va.place <= 2).astype(int).to_numpy()
    ll2 = pd.Series(-(y2 * np.log(np.clip(p2, 1e-9, 1)) + (1 - y2) * np.log(np.clip(1 - p2, 1e-9, 1))), index=va.index).groupby(va.race).mean()
    q = quinella_eval(va, pw)
    return {"ll_w": ll_w, "acc_w": acc_w, "ll2": ll2,
            "q_ll": pd.Series({k: v[0] for k, v in q.items()}), "q_hit": pd.Series({k: v[1] for k, v in q.items()}),
            "iters": (mw.best_iteration_, m2.best_iteration_)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="今の作り（MOTOR_FIX=0）の表")
    ap.add_argument("--b", required=True, help="入れ替えを考える作り（MOTOR_FIX=1）の表")
    ap.add_argument("--valid-from", default="2026-04-01")
    ap.add_argument("--valid-to", default="2026-11-29")
    a = ap.parse_args()
    res = {}
    for name, w in (("今", a.a), ("入れ替え対応", a.b)):
        tr, va, feats = load(w, a.valid_from, a.valid_to)
        log(name, "学習", tr.race.nunique(), "検証", va.race.nunique(), "特徴", len(feats))
        r = evaluate(tr, va, feats)
        if name == "入れ替え対応":
            age = va.groupby("race").motorAge.first()
            res["age"] = age
        res[name] = r
        log(name, {k: round(float(v.mean()), 4) for k, v in r.items() if k != "iters"}, r["iters"])
    out = {}
    age = res["age"]
    for scope, sel in (("全レース", lambda idx: np.ones(len(idx), bool)),
                       ("入れ替えから60日以内", lambda idx: (age.reindex(idx) <= 60).to_numpy()),
                       ("入れ替え直後の節", lambda idx: (age.reindex(idx) == 0).to_numpy())):
        o = {}
        for k in ("ll_w", "acc_w", "ll2", "q_ll", "q_hit"):
            A, B = res["今"][k], res["入れ替え対応"][k]
            idx = A.index.intersection(B.index)
            m = sel(idx)
            dlt = (B[idx] - A[idx])[m]
            o[k] = {"今": round(float(A[idx][m].mean()), 4), "入れ替え対応": round(float(B[idx][m].mean()), 4),
                    "差": round(float(dlt.mean()), 4), "標準誤差": round(float(dlt.std() / np.sqrt(max(len(dlt), 1))), 4), "レース": int(m.sum())}
        out[scope] = o
        log(scope, json.dumps(o, ensure_ascii=False))
    print("RESULT", json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
