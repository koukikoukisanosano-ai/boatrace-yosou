"""小さな改良をまとめて入れると良くなるか: 今の作り（展開 v1 ＋ 全体モデル、半々）と比べる。

  python tools/combo_exp.py --work work/full [--valid-from 2026-09-23] [--valid-to 2026-11-29]

版:
  今の作り   : 展開 v1             ＋ 全体モデル
  展開だけ   : 展開 v2rank+S       ＋ 全体モデル
  展示だけ   : 展開 v1             ＋ 全体モデル（オリジナル展示あり）
  全部       : 展開 v2rank+S（オリジナル展示あり） ＋ 全体モデル（オリジナル展示あり）
2つは本番と同じく3連単の確率を幾何平均で半々に混ぜる。
比べるもの: 3連単・2連複の対数損失、2連複の1番手の的中率、割れ狙い（確定オッズで判定した近似）の点数・的中・回収率。
全場と、オリジナル展示がある3場（蒲郡・びわこ・唐津）に分けて出す。差はレースごとに取り、標準誤差も出す。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research as RS  # noqa: E402
import research_eval as RE  # noqa: E402
import tenkai as TK  # noqa: E402
import tenkai_v2 as V  # noqa: E402
import train as T  # noqa: E402
from laps_exp import add_lap_feats, lap_table  # noqa: E402
from tenkai_rank import fit_rank, fit_s_rank, s_rank_probs, stage_rows_g  # noqa: E402

t0 = time.time()
LAP_VENUES = (7, 11, 23)


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def tensor(d, feats):
    ids, present, place, X = TK.race_tensor(d, feats)
    tech = d.drop_duplicates("race").set_index("race").tech.reindex(ids).fillna(0).to_numpy().astype(int)
    return ids, present, place, X.astype(np.float32), tech


def tenkai_tri(tr, va, feats, ids_v, kind, a):
    _, pr_t, pl_t, X_t, tech_t = tensor(tr, feats)
    ids, pr_v, pl_v, X_v, _ = tensor(va, feats)
    assert list(ids) == list(ids_v)
    fi = {f: k for k, f in enumerate(feats)}
    if kind == "v1":
        Sm = TK.clf(a.iters, a.lr, a.leaves).fit(tr[feats].to_numpy(np.float32), TK.winner_class(tr))
        S = TK.scenario_probs(Sm, X_v, pr_v)
        x2, y2 = V.stage_rows(X_t, pr_t, pl_t, tech_t, fi, 2, False); N2 = TK.clf(a.iters, a.lr, a.leaves).fit(x2, y2); del x2, y2
        x3, y3 = V.stage_rows(X_t, pr_t, pl_t, tech_t, fi, 3, False); N3 = TK.clf(a.iters, a.lr, a.leaves).fit(x3, y3); del x3, y3
        return V.tri_v(S, N2, N3, X_v, pr_v, fi, False)
    S = s_rank_probs(fit_s_rank(X_t, pr_t, pl_t, tech_t, a), X_v, pr_v)
    x2, y2, g2 = stage_rows_g(X_t, pr_t, pl_t, tech_t, fi, 2); N2 = fit_rank(x2, y2, g2, a); del x2, y2, g2
    x3, y3, g3 = stage_rows_g(X_t, pr_t, pl_t, tech_t, fi, 3); N3 = fit_rank(x3, y3, g3, a); del x3, y3, g3
    return V.tri_v(S, N2, N3, X_v, pr_v, fi, True)


def gbm_tri(tr, va, feats, ids, present):
    vc, models = RS.fit_gbm(tr, feats)
    p = RS.predict_gbm(va, feats, vc, models)
    idx = {r: i for i, r in enumerate(ids)}
    rr = va.race.map(idx).to_numpy(); wk = va.waku.to_numpy().astype(int) - 1
    arr = {}
    for k in ("win", "top2", "top3"):
        m = np.zeros((len(ids), 6)); m[rr, wk] = p[k]; arr[k] = m
    p1, p2, p3 = RS.normalize_place(arr["win"], arr["top2"], arr["top3"], present)
    return RS.tri_iter(p1, p2, p3, present)


def geo(t1, t2, w=0.5):
    l = (1 - w) * np.log(np.clip(t1, 1e-15, 1)) + w * np.log(np.clip(t2, 1e-15, 1))
    l -= l.max(1, keepdims=True)
    e = np.exp(l)
    return e / e.sum(1, keepdims=True)


def per_race(tri, place, present, qodds, qpay):
    """レースごとの 3連単・2連複の対数損失、2連複1番手の当たり、割れ狙いの（買ったか, 払戻）"""
    R = len(tri)
    rows = np.arange(R)
    order = np.argsort(np.where(present, place, 99), 1)
    a, b, c = order[:, 0], order[:, 1], order[:, 2]
    ok = (np.take_along_axis(place, order[:, :3], 1) == np.array([1, 2, 3])).all(1)
    tri_idx = {t: k for k, t in enumerate(RS.TRI)}
    ti = np.array([tri_idx.get((x, y, z), 0) for x, y, z in zip(a, b, c)])
    tri_ll = np.where(ok, -np.log(np.clip(tri[rows, ti], 1e-12, 1)), np.nan)
    q = RE.bet_probs(tri)["quinella"]
    qi = np.array([RS.QUI.index(tuple(sorted((x, y)))) for x, y in zip(a, b)])
    ok2 = (np.take_along_axis(place, order[:, :2], 1) == np.array([1, 2])).all(1)
    qui_ll = np.where(ok2, -np.log(np.clip(q[rows, qi], 1e-12, 1)), np.nan)
    top = q.argmax(1)
    qhit = np.where(ok2, (top == qi).astype(float), np.nan)
    has = ~np.isnan(qodds).any(1)
    fav = np.where(has, np.nanargmin(np.where(np.isnan(qodds), 9e9, qodds), 1), -1)
    o = qodds[rows, top]
    buy = has & (top != fav) & (o >= 5) & (q[rows, top] >= 0.2)
    ret = np.where(buy, qpay[rows, top], 0.0)
    return pd.DataFrame({"tri_ll": tri_ll, "qui_ll": qui_ll, "qhit": qhit, "buy": buy, "ret": ret})


def summarize(pr, base, mask):
    out = {}
    for k in ("tri_ll", "qui_ll", "qhit"):
        d = (pr[k] - base[k])[mask].dropna()
        out[k] = [round(float(pr[k][mask].mean()), 4), round(float(d.mean()), 4), round(float(d.std() / np.sqrt(max(len(d), 1))), 4)]
    b = pr[mask & pr.buy]
    out["割れ狙い"] = {"点数": int(len(b)), "的中": int((b.ret > 0).sum()), "回収率": round(float(b.ret.sum() / max(len(b), 1)), 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--valid-from", default="2026-09-23")
    ap.add_argument("--valid-to", default="2026-11-29")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31)
    a = ap.parse_args()
    ra = SimpleNamespace(iters=a.iters, lr=a.lr, leaves=a.leaves)

    df, feats = TK.load(Path(a.work))
    df = df[df.place.notna() & (df.date.astype(str).str[:10] <= a.valid_to)].copy()
    for c in ("jcd", "rno", "waku"):
        df[c] = df[c].astype(int)
    df["date"] = df.date.astype(str).str[:10]
    df, lapf = add_lap_feats(df, lap_table())
    tr = df[df.date < a.valid_from]; va = df[df.date >= a.valid_from]
    vc = T.venue_course_rates(tr); tr, va = T.fill_vc(tr, vc), T.fill_vc(va, vc)
    base = [f for f in feats if f in tr.columns and not tr[f].isna().all()]
    full = base + lapf
    del df
    ids, present, place, _ = TK.race_tensor(va, base)
    log(f"学習 {tr.race.nunique()} / 検証 {len(ids)} レース / 足したオリジナル展示の特徴 {len(lapf)}")

    races = {}
    for ln in open(Path(a.work) / "races.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        races[r["id"]] = r
    odds = RS.load_odds(sorted(va.date.unique()))
    qodds = RE.odds_matrix(ids, odds, "quinella")
    qpay = RE.payout_matrix(ids, races, "quinella")
    log(f"確定オッズのあるレース {int((~np.isnan(qodds).any(1)).sum())}")

    rinfo = va.drop_duplicates("race").set_index("race").reindex(ids)
    has_lap = va.groupby("race").lapIsshu.apply(lambda s: s.notna().any()).reindex(ids).fillna(False).to_numpy()
    mask_lap = rinfo.jcd.isin(LAP_VENUES).to_numpy() & has_lap
    mask_all = np.ones(len(ids), bool)

    g_base = gbm_tri(tr, va, base, ids, present); log("全体モデル（なし）")
    g_lap = gbm_tri(tr, va, full, ids, present); log("全体モデル（オリジナル展示あり）")
    k_v1 = tenkai_tri(tr, va, base, ids, "v1", ra); log("展開 v1")
    k_v2 = tenkai_tri(tr, va, base, ids, "v2rs", ra); log("展開 v2rank+S")
    k_v2l = tenkai_tri(tr, va, full, ids, "v2rs", ra); log("展開 v2rank+S（オリジナル展示あり）")

    vers = {
        "今の作り": geo(k_v1, g_base),
        "展開だけ": geo(k_v2, g_base),
        "展示だけ": geo(k_v1, g_lap),
        "全部": geo(k_v2l, g_lap),
    }
    prs = {k: per_race(t, place, present, qodds, qpay) for k, t in vers.items()}
    res = {}
    for scope, m in (("全場", mask_all), ("展示のある3場", mask_lap)):
        res[scope] = {k: summarize(prs[k], prs["今の作り"], m) for k in vers}
        res[scope]["レース数"] = int(m.sum())
        log(scope, json.dumps(res[scope], ensure_ascii=False))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
