"""オリジナル展示（一周・まわり足・直線）を入れると予想が良くなるかを確かめる。

  python tools/laps_exp.py --work work/full [--venues 7,11,23]

- 学習用の表（features.tsv）に、data/laps の値を艇ごとに足す（その場・その日に無ければ空のまま）
- 入れない版／入れた版で同じ設定の木（LightGBM）を学習し、指定した場の検証期間だけで比べる
- 検証期間は2つ（A: 2026-09-23〜、B: 2026-05-01〜09-22。それぞれその前の日までで学習）
- 比べるもの: 1着の当たり（対数損失・1番手の的中率）、2連複（1着の確率から順に引いた近似）の対数損失・1番手の的中率、
  2連対（2着以内）の対数損失。差はレースごとに取り、ばらつき（標準誤差）も出す
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import train as T  # noqa: E402
LAPK = {"一周": "lapIsshu", "まわり足": "lapMawari", "直線": "lapChoku", "半周": "lapHan"}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def lap_table(venues=None):
    rows = []
    for f in sorted((ROOT / "data" / "laps").glob("2*.json")):
        ymd = f.stem
        date = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        for key, g in json.loads(f.read_text()).items():
            j, r = map(int, key.split("-"))
            if venues and j not in venues:
                continue
            for w, v in (g.get("boats") or {}).items():
                row = {"date": date, "jcd": j, "rno": r, "waku": int(w)}
                for k, c in LAPK.items():
                    if k in v:
                        row[c] = float(v[k])
                rows.append(row)
    lt = pd.DataFrame(rows)
    # 明らかにおかしい値は捨てる（読み違い対策）
    for c, lo, hi in (("lapIsshu", 30, 45), ("lapMawari", 3, 9), ("lapChoku", 5, 10), ("lapHan", 10, 25)):
        if c in lt:
            lt.loc[(lt[c] < lo) | (lt[c] > hi), c] = np.nan
    return lt


def add_lap_feats(df, lt):
    cols = [c for c in LAPK.values() if c in lt]
    d = df.merge(lt, on=["date", "jcd", "rno", "waku"], how="left")
    new = []
    for c in cols:
        g = d.groupby("race")[c]
        d[c + "Rank"] = g.rank(method="min")
        d[c + "Diff"] = d[c] - g.transform("mean")
        d[c + "ToBest"] = d[c] - g.transform("min")
        new += [c, c + "Rank", c + "Diff", c + "ToBest"]
    # 一周の中で、まわり足・直線のどちらで稼いでいるか（場ごとに測り方が違うので、レース内の差で見る）
    if "lapMawari" in cols and "lapChoku" in cols:
        d["lapMawariMinusChokuDiff"] = d["lapMawariDiff"] - d["lapChokuDiff"]
        new.append("lapMawariMinusChokuDiff")
    return d, new


def race_norm(df, p):
    s = pd.Series(p, index=df.index)
    return (s / s.groupby(df.race).transform("sum")).to_numpy()


def quinella_eval(df, pw):
    """1着の確率から2連複の確率（順に引く近似）を出して、当たった組の対数損失と1番手の的中を返す（レースごと）"""
    out = {}
    d = df.assign(pw=pw)
    for rid, g in d.groupby("race", sort=False):
        w = g.waku.to_numpy(); p = g.pw.to_numpy(); pl = g.place.to_numpy()
        if (pl == 1).sum() != 1 or (pl == 2).sum() != 1:
            continue
        q = {}
        for i, j in itertools.combinations(range(len(w)), 2):
            q[(i, j)] = p[i] * p[j] / max(1 - p[i], 1e-6) + p[j] * p[i] / max(1 - p[j], 1e-6)
        z = sum(q.values())
        a, b = int(np.where(pl == 1)[0][0]), int(np.where(pl == 2)[0][0])
        hit = q[(min(a, b), max(a, b))] / z
        top = max(q, key=q.get)
        out[rid] = (-np.log(max(hit, 1e-9)), float(set(top) == {a, b}))
    return out


def fit(tr, va, feats, target):
    y_tr = (tr.place <= target).astype(int)
    y_va = (va.place <= target).astype(int)
    m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                           reg_lambda=1.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0)
    m.fit(tr[feats], y_tr, eval_set=[(va[feats], y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work/full")
    ap.add_argument("--venues", default="7,11,23")
    ap.add_argument("--only-venues", action="store_true", help="学習も対象場のレースだけで行う（オリジナル展示が効く余地を大きくする）")
    a = ap.parse_args()
    venues = [int(x) for x in a.venues.split(",")]
    df = pd.read_csv(Path(a.work) / "features.tsv", sep="\t", low_memory=False)
    meta = ["race", "date", "place", "preview"]
    base = [c for c in df.columns if c not in meta]
    df = df[df.place.notna()].copy()
    for c in ("jcd", "rno", "waku"):
        df[c] = df[c].astype(int)
    df["date"] = df.date.astype(str).str[:10]
    lt = lap_table()
    log("オリジナル展示", len(lt), "艇分", lt.groupby("jcd").size().to_dict())
    df, lapf = add_lap_feats(df, lt)
    cov = df[df.jcd.isin(venues)].groupby("jcd").lapIsshu.apply(lambda s: round(s.notna().mean(), 3)).to_dict()
    log("学習用の表", df.race.nunique(), "レース / 足した特徴", len(lapf), "/ 対象場で値がある割合", cov)

    folds = {"A": ("2026-09-23", "2026-11-29"), "B": ("2026-05-01", "2026-09-22")}
    summary = {}
    for fname, (v0, v1) in folds.items():
        tr = df[df.date < v0]
        va_all = df[(df.date >= v0) & (df.date <= v1)]
        if a.only_venues:
            tr, va_all = tr[tr.jcd.isin(venues)], va_all[va_all.jcd.isin(venues)]
        vc = T.venue_course_rates(tr)
        tr, va_all = T.fill_vc(tr, vc), T.fill_vc(va_all, vc)
        # 早期打ち切りは全場の検証期間で決める（対象場だけで決めると、入れた版に有利になりうる）
        va = va_all[va_all.jcd.isin(venues) & va_all.lapIsshu.notna()]
        vr = set(va.race)
        va = va_all[va_all.race.isin(vr)]
        log(f"[{fname}] 学習 {tr.race.nunique()} レース / 検証（対象場・オリジナル展示あり） {len(vr)} レース")
        res = {}
        b2 = [f for f in base if not tr[f].isna().all()]
        for name, feats in (("なし", b2), ("あり", b2 + lapf)):
            mw = fit(tr, va_all, feats, 1)
            m2 = fit(tr, va_all, feats, 2)
            pw = race_norm(va, mw.predict_proba(va[feats])[:, 1])
            p2 = m2.predict_proba(va[feats])[:, 1]
            win = va.place == 1
            ll_w = pd.Series(-np.log(np.clip(pw, 1e-9, 1)), index=va.index)[win.values].groupby(va.race[win.values]).sum()
            top = pd.Series(pw, index=va.index).groupby(va.race).idxmax()
            acc_w = (va.loc[top.values].set_index("race").place == 1).astype(float)
            y2 = (va.place <= 2).astype(int).to_numpy()
            ll2 = pd.Series(-(y2 * np.log(np.clip(p2, 1e-9, 1)) + (1 - y2) * np.log(np.clip(1 - p2, 1e-9, 1))), index=va.index).groupby(va.race).mean()
            q = quinella_eval(va, pw)
            res[name] = {"ll_w": ll_w, "acc_w": acc_w, "ll2": ll2,
                         "q_ll": pd.Series({k: v[0] for k, v in q.items()}), "q_hit": pd.Series({k: v[1] for k, v in q.items()}),
                         "iters": (mw.best_iteration_, m2.best_iteration_)}
            if name == "あり":
                imp = pd.Series(mw.booster_.feature_importance("gain"), index=feats)
                tot = imp.sum()
                res["imp"] = {k: round(float(imp[k] / tot * 100), 2) for k in imp[lapf].sort_values(ascending=False).index[:8]}
            log(f"  {name}: 1着 対数損失 {ll_w.mean():.4f} 的中 {acc_w.mean():.3f} / 2連複 対数損失 {res[name]['q_ll'].mean():.4f} "
                f"的中 {res[name]['q_hit'].mean():.3f} / 2着以内 {ll2.mean():.4f} / 木 {res[name]['iters']}")
        out = {}
        for k in ("ll_w", "acc_w", "ll2", "q_ll", "q_hit"):
            dlt = (res["あり"][k] - res["なし"][k]).dropna()
            out[k] = {"なし": round(float(res["なし"][k].mean()), 4), "あり": round(float(res["あり"][k].mean()), 4),
                      "差": round(float(dlt.mean()), 4), "標準誤差": round(float(dlt.std() / np.sqrt(len(dlt))), 4), "レース": int(len(dlt))}
        # 場ごと（2連複の対数損失の差）
        jr = va.groupby("race").jcd.first()
        dq = (res["あり"]["q_ll"] - res["なし"]["q_ll"]).dropna()
        out["場ごと_2連複対数損失の差"] = {int(j): [round(float(dq[jr.reindex(dq.index) == j].mean()), 4), int((jr.reindex(dq.index) == j).sum())] for j in venues}
        out["効いた特徴（1着モデルの寄与%）"] = res.get("imp")
        summary[fname] = out
        log(f"[{fname}]", json.dumps(out, ensure_ascii=False))
    print("RESULT", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
