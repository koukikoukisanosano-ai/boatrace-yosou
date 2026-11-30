"""ハイブリッドモデル（参考・別枠）: 展開 v2rank+S（オリジナル展示あり）＋ 全体モデル（オリジナル展示あり）を半々。
本番の買い目は変えず、同じ割れ狙いのルールをこのモデルで当てはめた「もしこっちで買っていたら」を毎晩記録する。

  python tools/hybrid.py --work work/full --days 2026-12-01            # その日（学習済みのモデルがあれば使う）
  python tools/hybrid.py --work work/full --days 2026-11-20:2026-11-30 --train-until 2026-11-19 [--baseline]

- 判定に使うオッズは、本番が締切約2分前に判定した時のオッズ（docs/live の odds[].q0、無ければ q）。本番と同じ瞬間の値
- ルールは本番と同じ: 予想の1番の2連複 ≠ 人気の1番、その時のオッズ5倍以上、確率20%以上
- 学習は週1回（前の学習から7日たったら、その日の前日までで学び直す）。モデルは work/hybrid_model.pkl.gz
- 同じ計算の仕方で今の作り（展開 v1 ＋ 全体モデル）も出す（"base"）。本番のページの計算とは細かい所が違い、本番の買い目と8割ほどしか一致しないので、
  ハイブリッドの良し悪しはこの「同じ計算の今の作り」と比べるのが公平
出力: docs/live/hybrid/YYYYMMDD.json  {"model": 学習した最後の日, "picks": {"jcd-rno": {state, top, fav}}, "base": {...}}
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research as RS  # noqa: E402
import research_eval as RE  # noqa: E402
import tenkai as TK  # noqa: E402
import tenkai_v2 as V  # noqa: E402
import train as T  # noqa: E402
from laps_exp import add_lap_feats, lap_table  # noqa: E402
from tenkai_rank import RankModel, fit_rank, fit_s_rank, s_rank_probs, stage_rows_g  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "live" / "hybrid"
MIN_P, MIN_ODDS = 0.2, 5.0
QKEYS = [f"{a + 1}={b + 1}" for a, b in RS.QUI]
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def days_of(spec: str):
    a, _, b = spec.partition(":")
    d0 = date.fromisoformat(a); d1 = date.fromisoformat(b or a)
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


def tensor(d, feats):
    ids, present, place, X = TK.race_tensor(d, feats)
    tech = d.drop_duplicates("race").set_index("race").tech.reindex(ids).fillna(0).to_numpy().astype(int)
    return ids, present, place, X.astype(np.float32), tech


def rank_dump(m):
    return {"rank": m.b.model_to_string()}


def rank_load(x):
    return RankModel(lgb.Booster(model_str=x["rank"]))


def train(df, until, baseline, a):
    tr = df[df.date <= until]
    vc = T.venue_course_rates(tr); tr = T.fill_vc(tr, vc)
    base = [f for f in a.feats if f in tr.columns and not tr[f].isna().all()]
    full = base + a.lapf
    M = {"until": until, "vc": vc, "base": base, "full": full}
    _, M["gbm"] = RS.fit_gbm(tr, full); log("全体モデル（オリジナル展示あり）")
    _, pr, pl, X, tech = tensor(tr, full)
    fi = {f: k for k, f in enumerate(full)}
    M["S"] = rank_dump(fit_s_rank(X, pr, pl, tech, a.ra))
    x2, y2, g2 = stage_rows_g(X, pr, pl, tech, fi, 2); M["N2"] = rank_dump(fit_rank(x2, y2, g2, a.ra)); del x2, y2, g2
    x3, y3, g3 = stage_rows_g(X, pr, pl, tech, fi, 3); M["N3"] = rank_dump(fit_rank(x3, y3, g3, a.ra)); del x3, y3, g3
    del X
    log("展開 v2rank+S（オリジナル展示あり）")
    if baseline:
        _, M["gbm0"] = RS.fit_gbm(tr, base)
        _, pr, pl, X, tech = tensor(tr, base)
        fb = {f: k for k, f in enumerate(base)}
        r = a.ra
        M["S0"] = TK.clf(r.iters, r.lr, r.leaves).fit(tr[base].to_numpy(np.float32), TK.winner_class(tr))
        x2, y2 = V.stage_rows(X, pr, pl, tech, fb, 2, False); M["N20"] = TK.clf(r.iters, r.lr, r.leaves).fit(x2, y2); del x2, y2
        x3, y3 = V.stage_rows(X, pr, pl, tech, fb, 3, False); M["N30"] = TK.clf(r.iters, r.lr, r.leaves).fit(x3, y3); del x3, y3
        log("今の作り（確かめ用）")
    return M


def gbm_tri(va, feats, vc, models, ids, present):
    p = RS.predict_gbm(va, feats, vc, models)
    idx = {r: i for i, r in enumerate(ids)}
    rr = va.race.map(idx).to_numpy(); wk = va.waku.to_numpy().astype(int) - 1
    arr = {}
    for k in ("win", "top2", "top3"):
        m = np.zeros((len(ids), 6)); m[rr, wk] = p[k]; arr[k] = m
    p1, p2, p3 = RS.normalize_place(arr["win"], arr["top2"], arr["top3"], present)
    return RS.tri_iter(p1, p2, p3, present)


def geo(t1, t2):
    l = 0.5 * np.log(np.clip(t1, 1e-15, 1)) + 0.5 * np.log(np.clip(t2, 1e-15, 1))
    e = np.exp(l - l.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def predict(va, M, which="hybrid"):
    va = T.fill_vc(va, M["vc"])
    if which == "hybrid":
        feats = M["full"]
        ids, present, _, X, _ = tensor(va, feats)
        fi = {f: k for k, f in enumerate(feats)}
        g = gbm_tri(va, feats, M["vc"], M["gbm"], ids, present)
        S = s_rank_probs(rank_load(M["S"]), X, present)
        k = V.tri_v(S, rank_load(M["N2"]), rank_load(M["N3"]), X, present, fi, True)
    else:
        feats = M["base"]
        ids, present, _, X, _ = tensor(va, feats)
        fi = {f: k for k, f in enumerate(feats)}
        g = gbm_tri(va, feats, M["vc"], M["gbm0"], ids, present)
        S = TK.scenario_probs(M["S0"], X, present)
        k = V.tri_v(S, M["N20"], M["N30"], X, present, fi, False)
    q = RE.bet_probs(geo(k, g))["quinella"]
    first = va.drop_duplicates("race").set_index("race").reindex(ids)
    keys = [f"{int(j)}-{int(r)}" for j, r in zip(first.jcd, first.rno)]
    return {key: dict(zip(QKEYS, q[i])) for i, key in enumerate(keys)}


def decide(qp, rec):
    """本番と同じルール。rec: docs/live の odds[key]（判定した時の2連複オッズは q0、締切1分前に取り直す前なら q）"""
    q = rec.get("q0") or (None if rec.get("final") else rec.get("q"))
    if not q or sum(v is not None for v in q) < 8:
        return None
    om = {k: v for k, v in zip(QKEYS, q) if v}
    fav = min(om, key=om.get)
    top = max(qp, key=qp.get)
    o = om.get(top) or 0
    p = float(qp[top])
    if top == fav:
        state, why = "pass", "same"
    elif o < MIN_ODDS:
        state, why = "pass", "low"
    elif p < MIN_P:
        state, why = "pass", "lowp"
    else:
        state, why = "buy", ""
    return {"state": state, "why": why, "top": {"combo": top, "p": round(p, 4), "odds": o}, "fav": {"combo": fav, "odds": om[fav]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--days", required=True)
    ap.add_argument("--train-until", default="")
    ap.add_argument("--model", default="work/hybrid_model.pkl.gz")
    ap.add_argument("--no-baseline", dest="baseline", action="store_false", help="比べる用の今の作り（同じ計算）を出さない")
    ap.add_argument("--retrain-days", type=int, default=7)
    a = ap.parse_args()
    a.ra = SimpleNamespace(iters=600, lr=0.05, leaves=31)
    days = days_of(a.days)

    df, a.feats = TK.load(Path(a.work))
    df = df[df.place.notna()].copy()
    for c in ("jcd", "rno", "waku"):
        df[c] = df[c].astype(int)
    df["date"] = df.date.astype(str).str[:10]
    df, a.lapf = add_lap_feats(df, lap_table())

    mp = Path(a.model)
    M = pickle.loads(gzip.decompress(mp.read_bytes())) if mp.exists() else None
    until = a.train_until or (date.fromisoformat(days[0]) - timedelta(days=1)).isoformat()
    need = M is None or bool(a.train_until and M["until"] != a.train_until) or (a.baseline and "gbm0" not in M) \
        or (not a.train_until and (date.fromisoformat(days[0]) - date.fromisoformat(M["until"])).days > a.retrain_days) \
        or M["until"] >= days[0]
    if need:
        log(f"学習し直し（{until} まで）")
        M = train(df, until, a.baseline, a)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_bytes(gzip.compress(pickle.dumps(M)))
        log("モデルを保存", mp, f"{mp.stat().st_size / 1e6:.1f}MB")
        print("TRAINED", until)
    else:
        log(f"保存してあるモデル（{M['until']} まで学習）を使う")

    OUT.mkdir(parents=True, exist_ok=True)
    for d in days:
        compact = d.replace("-", "")
        lf = ROOT / "docs" / "live" / f"{compact}.json"
        va = df[df.date == d]
        if not lf.exists() or va.empty:
            log(d, "その日のデータがありません"); continue
        live = json.loads(lf.read_text())
        hp = predict(va, M, "hybrid")
        bp = predict(va, M, "base") if a.baseline and "gbm0" in M else {}
        out = {"model": M["until"], "picks": {}, "base": {}}
        for key, pk in (live.get("picks") or {}).items():
            rec = (live.get("odds") or {}).get(key)
            if not rec or not (pk.get("d") or {}).get("top") or key not in hp:
                continue     # 本番が判定していないレースは比べない
            h = decide(hp[key], rec)
            if h:
                out["picks"][key] = h
            if key in bp:
                b = decide(bp[key], rec)
                if b:
                    out["base"][key] = b
        (OUT / f"{compact}.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), sort_keys=True))
        nb = sum(v["state"] == "buy" for v in out["picks"].values())
        live_buy = {k for k, v in live["picks"].items() if (v.get("d") or {}).get("state") == "buy" and v["d"]["top"]["p"] >= MIN_P}
        msg = f"{d}: ハイブリッドの買い {nb} 点（本番 {len(live_buy)} 点、同じ目 {sum(1 for k, v in out['picks'].items() if v['state'] == 'buy' and k in live_buy and v['top']['combo'] == live['picks'][k]['d']['top']['combo'])} 点）"
        if out["base"]:
            bb = {k for k, v in out["base"].items() if v["state"] == "buy"}
            same = sum(1 for k in bb if k in live_buy and out["base"][k]["top"]["combo"] == live["picks"][k]["d"]["top"]["combo"])
            msg += f" / 確かめ用の今の作り {len(bb)} 点（本番と同じ目 {same} 点）"
        log(msg)


if __name__ == "__main__":
    main()
