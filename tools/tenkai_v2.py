"""展開モデルの改良版（v2）の検証: 2着・3着の予想に「残った艇の中での比べ合い」を足す

  今の展開モデル（v1, tools/tenkai.py）の 2着（N2）・3着（N3）は、候補の艇の特徴＋1着（・2着）の艇の特徴＋コースの差＋決まり手だけ。
  v2 では、1着（・2着）を除いた「残りの艇」の中で、候補がどれくらい強いかを足す:
    - 残りの艇の中での順位（勝率・展示タイム・スタートの予想・モーター・近況の平均着順・そのコースの1着率・2連対率）
    - 残りの艇の中で一番強い相手との差（勝率・展示タイム・スタート）
    - 1着の艇との間に何艇いるか、1着の艇のすぐ外か・すぐ内か
    - （3着）2着の艇とも同じように
  同じデータ・同じ学習の設定で v1 と v2 を学習し、検証期間の当たり具合（2連複・2連単・3連単の対数損失など）を比べる。

  python tools/tenkai_v2.py --work work/full [--valid-from 2026-09-23 --valid-to 2026-11-22]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tenkai as TK  # noqa: E402
import train as T  # noqa: E402

t0 = time.time()
# 残りの艇の中での順位にする特徴: (名前, 小さい方が強いか)
RANKS = [("natWin", False), ("exTime", True), ("stEst", True), ("motor2", False), ("pAvgFin", True),
         ("pCourseWin", False), ("pCourseTop2", False), ("nat2", False)]
GAPS = [("natWin", False), ("exTime", True), ("stEst", True)]


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def cond_feats(X, present, fi, cand, excl):
    """cand: (R,) 候補の艇の番号, excl: 除く艇のリスト [(R,), ...]。残りの艇の中での順位・一番強い相手との差 → (R, k)"""
    R = X.shape[0]
    rows = np.arange(R)
    rem = present.copy()
    for e in excl:
        rem[rows, e] = False
    out = []
    for name, low in RANKS:
        v = X[:, :, fi[name]].astype(float)
        v = np.where(np.isfinite(v), v, np.nan)
        vc = v[rows, cand]
        others = rem.copy(); others[rows, cand] = False
        better = np.where(others, (v < vc[:, None]) if low else (v > vc[:, None]), False)
        valid = np.isfinite(vc)
        rk = better.sum(1) + 1.0
        out.append(np.where(valid, rk, np.nan))
    for name, low in GAPS:
        v = X[:, :, fi[name]].astype(float)
        vc = v[rows, cand]
        others = rem.copy(); others[rows, cand] = False
        vv = np.where(others & np.isfinite(v), v, np.inf if low else -np.inf)
        best = vv.min(1) if low else vv.max(1)
        gap = (best - vc) if low else (vc - best)   # 正 = 候補の方が強い
        out.append(np.where(np.isfinite(best) & np.isfinite(vc), gap, np.nan))
    out.append(rem.sum(1).astype(float) - 1)   # 残りの相手の数
    return np.stack(out, 1)


def rel_feats(X, fi, cand, ref):
    rows = np.arange(X.shape[0])
    ci = fi["course"]
    d = X[rows, cand, ci] - X[rows, ref, ci]
    return np.stack([np.abs(d) - 1, (d == 1).astype(float), (d == -1).astype(float)], 1)


def peer(X, fi, i):
    rows = np.arange(X.shape[0])
    return X[rows][:, :, [fi[k] for k in TK.PEER]][rows, i] if np.ndim(i) else X[:, i, [fi[k] for k in TK.PEER]]


def peer_at(X, fi, idx):
    rows = np.arange(X.shape[0])
    cols = [fi[k] for k in TK.PEER]
    return X[rows, idx][:, cols]


def stage_rows(X, present, place, tech, fi, stage, v2):
    """正解の順位で学習用の行を作る（tenkai.pair_rows と同じ範囲: 1着・2着が1艇ずつのレース）"""
    R = X.shape[0]
    rows = np.arange(R)
    n1 = (place == 1).sum(1); n2 = (place == 2).sum(1)
    ok = (n1 == 1) & (n2 == 1)
    a = np.argmax(place == 1, 1); s = np.argmax(place == 2, 1)
    ci = fi["course"]
    feats, ys = [], []
    for b in range(6):
        m = ok & present[:, b] & (place[:, b] > (1 if stage == 2 else 2))
        if not m.any():
            continue
        Xm, am, sm = X[m], a[m], s[m]
        rm = np.arange(m.sum())
        cand = np.full(m.sum(), b)
        parts = [Xm[:, b, :], peer_at(Xm, fi, am), (Xm[:, b, ci] - Xm[rm, am, ci])[:, None]]
        if stage == 2:
            parts.append(tech[m][:, None].astype(float))
        else:
            parts += [peer_at(Xm, fi, sm), (Xm[:, b, ci] - Xm[rm, sm, ci])[:, None]]
        if v2:
            excl = [am] if stage == 2 else [am, sm]
            parts.append(cond_feats(Xm, present[m], fi, cand, excl))
            parts.append(rel_feats(Xm, fi, cand, am))
            if stage == 3:
                parts.append(rel_feats(Xm, fi, cand, sm))
        feats.append(np.concatenate(parts, 1).astype(np.float32))
        ys.append((place[m, b] == stage).astype(int))
    return np.concatenate(feats), np.concatenate(ys)


def tri_v(S, N2, N3, X, present, fi, v2):
    R = X.shape[0]
    rows = np.arange(R)
    ci = fi["course"]
    perms = list(itertools.permutations(range(6), 3))
    p2 = np.zeros((R, 6, 6, 6))
    for a in range(6):
        A = np.full(R, a)
        wa = peer_at(X, fi, A)
        for t in range(1, 6):
            blocks, keys = [], []
            for b in range(6):
                if b == a:
                    continue
                B = np.full(R, b)
                parts = [X[:, b, :], wa, (X[:, b, ci] - X[:, a, ci])[:, None], np.full((R, 1), t)]
                if v2:
                    parts += [cond_feats(X, present, fi, B, [A]), rel_feats(X, fi, B, A)]
                blocks.append(np.concatenate(parts, 1).astype(np.float32)); keys.append(b)
            P = N2.predict_proba(np.concatenate(blocks))[:, 1].reshape(len(keys), R).T
            P = np.where(present[:, keys], P, 0)
            P /= np.maximum(P.sum(1, keepdims=True), 1e-12)
            p2[:, a, t, keys] = P
    p3 = np.zeros((R, 6, 6, 6))
    for a in range(6):
        A = np.full(R, a); wa = peer_at(X, fi, A)
        for b in range(6):
            if b == a:
                continue
            Bv = np.full(R, b); sb = peer_at(X, fi, Bv)
            blocks, keys = [], []
            for c in range(6):
                if c in (a, b):
                    continue
                C = np.full(R, c)
                parts = [X[:, c, :], wa, (X[:, c, ci] - X[:, a, ci])[:, None], sb, (X[:, c, ci] - X[:, b, ci])[:, None]]
                if v2:
                    parts += [cond_feats(X, present, fi, C, [A, Bv]), rel_feats(X, fi, C, A), rel_feats(X, fi, C, Bv)]
                blocks.append(np.concatenate(parts, 1).astype(np.float32)); keys.append(c)
            P = N3.predict_proba(np.concatenate(blocks))[:, 1].reshape(len(keys), R).T
            P = np.where(present[:, keys], P, 0)
            P /= np.maximum(P.sum(1, keepdims=True), 1e-12)
            p3[:, a, b, keys] = P
    tri = np.zeros((R, 120))
    for k, (a, b, c) in enumerate(perms):
        tri[:, k] = (S[:, a, 1:] * p2[:, a, 1:, b]).sum(1) * p3[:, a, b, c]
    tri *= (present[:, [p[0] for p in perms]] & present[:, [p[1] for p in perms]] & present[:, [p[2] for p in perms]])
    return tri / np.maximum(tri.sum(1, keepdims=True), 1e-12)


def extra_metrics(tri, place, present):
    """2連複・2連単の対数損失（3連単の確率から）"""
    perms = list(itertools.permutations(range(6), 3))
    R = len(tri)
    order = np.argsort(np.where(present, place, 99), 1)[:, :2]
    ok = (np.take_along_axis(place, order, 1) == np.array([1, 2])).all(1)
    ex = np.zeros((R, 6, 6))
    for k, (a, b, c) in enumerate(perms):
        ex[:, a, b] += tri[:, k]
    rows = np.arange(R)
    pe = ex[rows, order[:, 0], order[:, 1]]
    pq = pe + ex[rows, order[:, 1], order[:, 0]]
    return {"exa_logloss": float(-np.log(np.clip(pe, 1e-12, 1))[ok].mean()),
            "qui_logloss": float(-np.log(np.clip(pq, 1e-12, 1))[ok].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--valid-from", default="2026-09-23")
    ap.add_argument("--valid-to", default="2026-11-22")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--leaves", type=int, default=15)
    ap.add_argument("--only", default="v1,v2")
    ap.add_argument("--n-iters", type=int, default=0)
    ap.add_argument("--n-leaves", type=int, default=0)
    ap.add_argument("--n-lr", type=float, default=0)
    a = ap.parse_args()
    df, feats = TK.load(Path(a.work))
    df = df[df.date <= a.valid_to]
    tr = df[df.date < a.valid_from]; va = df[df.date >= a.valid_from]
    vc = T.venue_course_rates(tr)
    tr, va = T.fill_vc(tr, vc), T.fill_vc(va, vc)
    del df
    log(f"学習 {tr.race.nunique()} / 検証 {va.race.nunique()} レース, 特徴 {len(feats)}")
    fi = {f: k for k, f in enumerate(feats)}

    def tensor(d):
        ids, present, place, X = TK.race_tensor(d, feats)
        tech = d.drop_duplicates("race").set_index("race").tech.reindex(ids).fillna(0).to_numpy().astype(int)
        return ids, present, place, X.astype(np.float32), tech

    _, pr_t, pl_t, X_t, tech_t = tensor(tr)
    ids_v, pr_v, pl_v, X_v, _ = tensor(va)
    log("表を作りました")
    sp = Path(a.work) / f"tenkai_S_{a.valid_from}_{a.iters}_{a.lr}_{a.leaves}.npy"
    if sp.exists():
        S = np.load(sp)
    else:
        Sm = TK.clf(a.iters, a.lr, a.leaves).fit(tr[feats].to_numpy(np.float32), TK.winner_class(tr))
        S = TK.scenario_probs(Sm, X_v, pr_v); np.save(sp, S)
    log("S（1着×決まり手）学習（v1・v2 共通）")
    del tr
    res = {}
    for name in a.only.split(","):
        v2 = name == "v2"
        x2, y2 = stage_rows(X_t, pr_t, pl_t, tech_t, fi, 2, v2)
        N2 = TK.clf(a.n_iters or a.iters, a.n_lr or a.lr, a.n_leaves or a.leaves).fit(x2, y2); del x2, y2
        x3, y3 = stage_rows(X_t, pr_t, pl_t, tech_t, fi, 3, v2)
        N3 = TK.clf(a.n_iters or a.iters, a.n_lr or a.lr, a.n_leaves or a.leaves).fit(x3, y3); del x3, y3
        tri = tri_v(S, N2, N3, X_v, pr_v, fi, v2)
        m = TK.metrics(tri, pl_v, pr_v); m.update(extra_metrics(tri, pl_v, pr_v))
        res[name] = m
        np.save(Path(a.work) / f"tenkai_{name}_tri.npy", tri)
        log(name, json.dumps({k: round(v, 4) for k, v in m.items()}, ensure_ascii=False))
    pd.Series(ids_v).to_csv(Path(a.work) / "tenkai_v_ids.csv", index=False)
    if "v1" in res and "v2" in res:
        log("v2 − v1:", json.dumps({k: round(res["v2"][k] - res["v1"][k], 4) for k in res["v1"] if k != "races"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
