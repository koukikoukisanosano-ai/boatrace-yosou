"""市場を織り込むモデル（2連複）: 予想の確率と確定オッズの市場確率を組み合わせ、市場に勝てる所があるかを確かめる。

  python tools/market_model.py --oos 'work/oos/*.json.gz' [--split 2026-01-01] [--out work/market_model.json]

やること
1) 各レースの2連複15通りについて
     予想の確率 p_f（tools/oos_preds.py の、学習に使っていない期間の予想）
     市場の確率 p_m（確定オッズの逆数を合計1にそろえたもの）
   を用意する
2) 条件付きロジット（レースの中で15通りの合計が1になるソフトマックス）
     点数 = a·log p_f + b·log p_m (+ 追加の項)
   を前半（--split より前）で最尤推定し、後半で確かめる（Benter のやり方）
3) 後半で、組み合わせた確率 × 確定オッズ（自分の賭け金で下がる分を引く）= 期待値 が線を超えた組を買ったら
   どうなるかを、実際の払戻で計算する
※ここでは「締切の確定オッズが分かっていたら」の上限の確認。締切前に使える形にするのは次の段階
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research as RS  # noqa: E402

t0 = time.time()
QUI = [(a, b) for a in range(6) for b in range(a + 1, 6)]
QK = [f"{a + 1}={b + 1}" for a, b in QUI]
EXA = [(a, b) for a in range(6) for b in range(6) if a != b]
TRI = list(RS.TRI)
TK_ = [f"{a + 1}-{b + 1}-{c + 1}" for a, b, c in TRI]
BET = {"quinella": {"keys": QK, "odds": "q", "pay": "quinella", "has1": np.array([a == 0 for a, b in QUI], float)},
       "exacta": {"keys": [f"{a + 1}-{b + 1}" for a, b in EXA], "odds": "e", "pay": "exacta", "has1": np.array([a == 0 for a, b in EXA], float)},
       "trifecta": {"keys": TK_, "odds": "t", "pay": "trifecta", "has1": np.array([a == 0 for a, b, c in TRI], float)}}
B = BET["quinella"]
HAS1 = B["has1"]
POOL, STAKE = 200000, 2500       # 2連複の1レースの売上（仮定）と1点の賭け金


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def adj_odds(o):
    """自分が STAKE 円買うと、払戻の倍率は 0.75(T+s)/(0.75T/O+s) に下がる"""
    return 0.75 * (POOL + STAKE) / (0.75 * POOL / o + STAKE)


def load(pattern):
    ids, pf, races = [], [], {}
    for f in sorted(glob.glob(pattern)):
        d = json.loads(gzip.decompress(Path(f).read_bytes()))
        if B is BET["exacta"]:
            q = np.array(d["ex"])
        elif B is BET["trifecta"]:
            if "tri" not in d:
                log(f, "3連単の予想がありません（作り直しが必要）"); continue
            q = np.array(d["tri"])
        else:
            ex = np.array(d["ex"])
            q = np.zeros((len(ex), 15))
            for k, (a, b) in enumerate(EXA):
                q[:, QUI.index(tuple(sorted((a, b))))] += ex[:, k]
        ids += d["ids"]; pf.append(q); races.update(d["races"])
        log(f, len(d["ids"]), "レース")
    return ids, np.vstack(pf), races


def build(ids, pf, races):
    dates = sorted({f"{i[:4]}-{i[4:6]}-{i[6:8]}" for i in ids})
    odds = RS.load_odds(dates)
    rows = []
    for i, rid in enumerate(ids):
        o = (odds.get(rid) or {}).get(B["odds"])
        rc = races.get(rid)
        nk = len(B["keys"])
        if not o or not rc or len(o) != nk or rc.get("refunds"):
            continue
        o = [x if (x is not None and x > 0) else 9999.0 for x in o]     # 売れていない組は極端な大穴として扱う
        qp = [p for p in rc["payouts"].get(B["pay"], []) if p.get("amount")]
        if len(qp) != 1 or qp[0]["combo"] not in B["keys"]:
            continue
        rows.append((rid, i, np.array(o, float), B["keys"].index(qp[0]["combo"]), qp[0]["amount"]))
    R = len(rows)
    d = {"ids": [r[0] for r in rows], "date": np.array([f"{r[0][:4]}-{r[0][4:6]}-{r[0][6:8]}" for r in rows]),
         "pf": np.clip(pf[[r[1] for r in rows]], 1e-7, 1), "odds": np.vstack([r[2] for r in rows]),
         "y": np.array([r[3] for r in rows]), "pay": np.array([r[4] for r in rows], float)}
    inv = 1 / d["odds"]
    d["pm"] = np.clip(inv / inv.sum(1, keepdims=True), 1e-7, 1)
    d["jcd"] = np.array([int(r[0].split("-")[1]) for r in rows])
    log(f"使えるレース {R}（確定オッズ・払戻がそろっていて、返還・同着なし）")
    return d


def design(d, kind):
    lf, lm = np.log(d["pf"]), np.log(d["pm"])
    cols = [lf, lm]
    if kind in ("ext", "ext2"):
        cols += [lm ** 2, HAS1[None, :] * np.ones_like(lf), HAS1[None, :] * lf]
    if kind == "ext2":
        cols += [lf * lm]
    if kind == "market":
        cols = [lm, lm ** 2]
    if kind == "model":
        cols = [lf]
    return np.stack(cols, -1)     # (R, 15, K)


def nll(w, X, y):
    s = X @ w
    s = s - s.max(1, keepdims=True)
    lse = np.log(np.exp(s).sum(1))
    ll = s[np.arange(len(y)), y] - lse
    p = np.exp(s - lse[:, None])
    g = -(X[np.arange(len(y)), y] - (p[..., None] * X).sum(1)).mean(0)
    return -ll.mean(), g


def fit(X, y):
    w0 = np.zeros(X.shape[-1]); w0[0] = 1.0
    r = minimize(nll, w0, args=(X, y), jac=True, method="L-BFGS-B")
    return r.x


def probs(w, X):
    s = X @ w
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def ll_of(p, y):
    return -np.log(p[np.arange(len(y)), y])


def betting(p, d, m, thr, top1=True, min_odds=1.0):
    """期待値 = p × 自分の賭け金の影響を引いたオッズ。線以上の組を買う（top1 ならレースで一番期待値の高い1点だけ）"""
    o = adj_odds(d["odds"][m])
    ev = p[m] * o
    ok = (ev >= thr) & (d["odds"][m] >= min_odds)
    if top1:
        best = np.where(ok, ev, -1).argmax(1)
        sel = np.zeros_like(ok); sel[np.arange(len(best)), best] = ok[np.arange(len(best)), best]
    else:
        sel = ok
    y = d["y"][m]
    hit = sel[np.arange(len(y)), y]
    ret = np.where(hit, o[np.arange(len(y)), y], 0) * 100
    n = int(sel.sum())
    return {"点数": n, "的中": int(hit.sum()), "回収率": round(float(ret.sum() / max(n, 1)), 1),
            "平均オッズ": round(float(d["odds"][m][sel].mean()), 1) if n else None}, sel, ret


def split_strategy(d, m):
    """今の割れ狙いを確定オッズで判定した場合（比べる用。3連単では「予想1番≠人気1番・オッズ20倍以上」）"""
    if B is not BET["quinella"]:
        pf, od, y = d["pf"][m], d["odds"][m], d["y"][m]
        top = pf.argmax(1); fav = od.argmin(1); r = np.arange(len(y))
        buy = (top != fav) & (od[r, top] >= (20 if B is BET["trifecta"] else 8))
        ret = np.where(buy & (top == y), adj_odds(od[r, top]) * 100, 0)
        return {"点数": int(buy.sum()), "的中": int((buy & (top == y)).sum()), "回収率": round(float(ret.sum() / max(buy.sum(), 1)), 1)}
    pf, od, y = d["pf"][m], d["odds"][m], d["y"][m]
    top = pf.argmax(1); fav = od.argmin(1); r = np.arange(len(y))
    buy = (top != fav) & (od[r, top] >= 5) & (pf[r, top] >= 0.2)
    ret = np.where(buy & (top == y), adj_odds(od[r, top]) * 100, 0)
    return {"点数": int(buy.sum()), "的中": int((buy & (top == y)).sum()), "回収率": round(float(ret.sum() / max(buy.sum(), 1)), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oos", default="work/oos/*.json.gz")
    ap.add_argument("--split", default="2026-01-01")
    ap.add_argument("--out", default="work/market_model.json")
    ap.add_argument("--bet", default="quinella", choices=list(BET))
    ap.add_argument("--pool", type=float, default=0, help="1レースの売上（その券種）。0なら 常滑の売上の記録から 2連複8万・3連単1800万")
    a = ap.parse_args()
    global B, HAS1, POOL
    B = BET[a.bet]; HAS1 = B["has1"]
    POOL = a.pool or {"quinella": 80000, "exacta": 400000, "trifecta": 18000000}[a.bet]
    d = build(*load(a.oos))
    tr = d["date"] < a.split; te = ~tr
    log(f"学習 {tr.sum()} レース / 確かめ {te.sum()} レース")
    res = {"学習レース": int(tr.sum()), "確かめレース": int(te.sum())}
    P = {}
    for kind in ("market", "model", "base", "ext", "ext2"):
        X = design(d, kind)
        w = fit(X[tr], d["y"][tr])
        p = probs(w, X)
        P[kind] = p
        res[kind] = {"重み": np.round(w, 4).tolist(), "対数損失_学習": round(float(ll_of(p[tr], d["y"][tr]).mean()), 5),
                     "対数損失_確かめ": round(float(ll_of(p[te], d["y"][te]).mean()), 5)}
        log(kind, res[kind])
    # 市場だけ（そのまま）との差
    raw_m = ll_of(d["pm"][te], d["y"][te])
    for kind in ("market", "base", "ext", "ext2"):
        dl = ll_of(P[kind][te], d["y"][te]) - raw_m
        res[kind]["市場そのままとの差"] = [round(float(dl.mean()), 5), round(float(dl.std() / np.sqrt(len(dl))), 5)]
    res["市場そのまま_確かめ"] = round(float(raw_m.mean()), 5)
    # 買い方
    best = min(("base", "ext", "ext2"), key=lambda k: res[k]["対数損失_学習"])
    res["使う版"] = best
    bets = {}
    for name, m in (("学習期間", tr), ("確かめ期間", te)):
        bets[name] = {"今の割れ狙い（確定オッズで判定）": split_strategy(d, m)}
        for thr in (1.0, 1.05, 1.1, 1.2, 1.3, 1.5):
            bets[name][f"期待値{thr}以上・1レース1点"] = betting(P[best], d, m, thr)[0]
            bets[name][f"期待値{thr}以上・全部"] = betting(P[best], d, m, thr, top1=False)[0]
    res["買い方"] = bets
    # 確かめ期間を月ごとに（期待値1.1以上・1点）
    monthly = {}
    for thr in (1.1, 1.2):
        r, sel, ret = betting(P[best], d, te, thr)
        mon = np.array([x[:7] for x in d["date"][te]])
        nb = sel.sum(1) > 0
        monthly[str(thr)] = {mm: [int(nb[mon == mm].sum()), round(float(ret[mon == mm].sum() / max(nb[mon == mm].sum(), 1)), 1)] for mm in sorted(set(mon))}
    res["月ごと（点数, 回収率）"] = monthly
    # 予想が市場よりどれだけ強い／弱いか: 期待値の帯ごとの実際の回収
    r_ = np.arange(te.sum())
    o = adj_odds(d["odds"][te]); ev = P[best][te] * o
    yy = d["y"][te]
    band = {}
    for lo, hi in ((0, 0.8), (0.8, 0.9), (0.9, 1.0), (1.0, 1.1), (1.1, 1.2), (1.2, 1.4), (1.4, 2.0), (2.0, 999)):
        msk = (ev >= lo) & (ev < hi)
        hit = np.zeros_like(msk); hit[r_, yy] = True
        n = int(msk.sum())
        band[f"{lo}-{hi}"] = [n, round(float((o * hit * msk).sum() / max(n, 1) * 100), 1)]
    res["期待値の帯ごとの実際の回収率（確かめ・全組）"] = band
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("RESULT", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
