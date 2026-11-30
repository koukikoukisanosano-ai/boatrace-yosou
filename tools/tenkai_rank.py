"""展開モデルの2着・3着を「どの艇か」の当てっこ（候補どうしの競争＝ソフトマックス）で学習する版の検証
  今の2着・3着（N2・N3）は「この艇は2着か」を1艇ずつ別々に学習して、あとで合計100%に直している。
  ここでは、同じレースの候補をまとめて「この中のどれが2着か」として学習する（LightGBM・自作の目的関数）。
  特徴は tenkai_v2 の v2（残りの艇の中での比べ合いを足したもの）。v1・v2（今の学び方）と同じ検証期間で比べる。
  python tools/tenkai_rank.py --work work/full
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tenkai as TK  # noqa: E402
import tenkai_v2 as V  # noqa: E402
import train as T  # noqa: E402


def stage_rows_g(X, present, place, tech, fi, stage):
    """V.stage_rows と同じ行（v2 の特徴）に、レースの番号（グループ）を付ける"""
    R = X.shape[0]
    n1 = (place == 1).sum(1); n2 = (place == 2).sum(1)
    ok = (n1 == 1) & (n2 == 1)
    a = np.argmax(place == 1, 1); s = np.argmax(place == 2, 1)
    ci = fi["course"]
    feats, ys, gs = [], [], []
    for b in range(6):
        m = ok & present[:, b] & (place[:, b] > (1 if stage == 2 else 2))
        if not m.any():
            continue
        Xm, am, sm = X[m], a[m], s[m]
        rm = np.arange(m.sum()); cand = np.full(m.sum(), b)
        parts = [Xm[:, b, :], V.peer_at(Xm, fi, am), (Xm[:, b, ci] - Xm[rm, am, ci])[:, None]]
        if stage == 2:
            parts.append(tech[m][:, None].astype(float))
        else:
            parts += [V.peer_at(Xm, fi, sm), (Xm[:, b, ci] - Xm[rm, sm, ci])[:, None]]
        excl = [am] if stage == 2 else [am, sm]
        parts.append(V.cond_feats(Xm, present[m], fi, cand, excl))
        parts.append(V.rel_feats(Xm, fi, cand, am))
        if stage == 3:
            parts.append(V.rel_feats(Xm, fi, cand, sm))
        feats.append(np.concatenate(parts, 1).astype(np.float32))
        ys.append((place[m, b] == stage).astype(float)); gs.append(np.nonzero(m)[0])
    x, y, g = np.concatenate(feats), np.concatenate(ys), np.concatenate(gs)
    keep = np.isin(g, g[y == 1])   # 正解の艇がいるレースだけ
    return x[keep], y[keep], g[keep]


def softmax_obj(g):
    uniq, inv = np.unique(g, return_inverse=True)
    def obj(preds, data):
        y = data.get_label()
        mx = np.full(len(uniq), -np.inf); np.maximum.at(mx, inv, preds)
        e = np.exp(preds - mx[inv]); s = np.bincount(inv, e)
        p = e / s[inv]
        return p - y, np.maximum(p * (1 - p), 1e-6)
    return obj


class RankModel:
    def __init__(self, booster):
        self.b = booster
    def predict_proba(self, x):   # 正規化はあとで（候補の合計で割る）。exp(スコア) を返す
        f = self.b.predict(x, raw_score=True)
        f = np.clip(f, -30, 30)
        return np.stack([np.zeros_like(f), np.exp(f)], 1)


def fit_rank(x, y, g, a):
    import lightgbm as lgb
    order = np.argsort(g, kind="stable"); x, y, g = x[order], y[order], g[order]
    ds = lgb.Dataset(x, y, free_raw_data=False)
    params = {"objective": softmax_obj(g), "learning_rate": a.lr, "num_leaves": a.leaves, "min_data_in_leaf": 40,
              "lambda_l2": 1.0, "verbose": -1, "num_threads": 4, "seed": 0}
    try:
        bst = lgb.train(params, ds, num_boost_round=a.iters)
    except TypeError:   # 古い LightGBM: fobj 引数
        params.pop("objective"); bst = lgb.train(params, ds, num_boost_round=a.iters, fobj=softmax_obj(g))
    return RankModel(bst)


def fit_s_rank(X, present, place, tech, a):
    """1着×決まり手を「この中のどれか（艇×決まり手の最大30通り）」の当てっこで学習"""
    R, B, F = X.shape
    TT = 5
    rows = np.repeat(np.arange(R), B * TT); bb = np.tile(np.repeat(np.arange(B), TT), R); tt = np.tile(np.arange(1, TT + 1), R * B)
    keep = present[rows, bb]
    winner_ok = ((place == 1).sum(1) == 1) & (tech > 0)
    keep &= winner_ok[rows]
    rows, bb, tt = rows[keep], bb[keep], tt[keep]
    x = np.concatenate([X[rows, bb], np.eye(TT, dtype=np.float32)[tt - 1]], 1)
    y = ((place[rows, bb] == 1) & (tech[rows] == tt)).astype(float)
    V.log(f"S（当てっこ）の行 {len(y)}")
    return fit_rank(x, y, rows, a)


def s_rank_probs(Sm, X, present):
    R, B, F = X.shape
    S = np.zeros((R, B, 6))
    for b in range(B):
        for t in range(1, 6):
            x = np.concatenate([X[:, b, :], np.tile(np.eye(5, dtype=np.float32)[t - 1], (R, 1))], 1)
            S[:, b, t] = Sm.predict_proba(x)[:, 1]
    S = np.where(present[:, :, None], S, 0)
    return S / np.maximum(S.sum((1, 2), keepdims=True), 1e-12)


def exacta_of(tri):
    import itertools
    perms = list(itertools.permutations(range(6), 3))
    ex = np.zeros((len(tri), 6, 6))
    for k, (x, y, _) in enumerate(perms):
        ex[:, x, y] += tri[:, k]
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--valid-from", default="2026-09-23")
    ap.add_argument("--valid-to", default="2026-11-22")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--s-rank", action="store_true")
    ap.add_argument("--dump", default="", help="検証期間の各レースの2連単の確率を版ごとに書き出す（JSON）")
    a = ap.parse_args()
    df, feats = TK.load(Path(a.work))
    df = df[df.date <= a.valid_to]
    tr = df[df.date < a.valid_from]; va = df[df.date >= a.valid_from]
    vc = T.venue_course_rates(tr); tr, va = T.fill_vc(tr, vc), T.fill_vc(va, vc)
    del df
    fi = {f: k for k, f in enumerate(feats)}
    def tensor(d):
        ids, present, place, X = TK.race_tensor(d, feats)
        tech = d.drop_duplicates("race").set_index("race").tech.reindex(ids).fillna(0).to_numpy().astype(int)
        return ids, present, place, X.astype(np.float32), tech
    _, pr_t, pl_t, X_t, tech_t = tensor(tr)
    ids_v, pr_v, pl_v, X_v, _ = tensor(va)
    V.log(f"学習 {len(X_t)} / 検証 {len(X_v)} レース")
    Sm = TK.clf(a.iters, a.lr, a.leaves).fit(tr[feats].to_numpy(np.float32), TK.winner_class(tr))
    S = TK.scenario_probs(Sm, X_v, pr_v); del tr
    V.log("S（1着×決まり手）学習")
    res = {}
    names = ["v1", "v2", "v2rank"]
    if a.s_rank:
        Sr = s_rank_probs(fit_s_rank(X_t, pr_t, pl_t, tech_t, a), X_v, pr_v)
        V.log("S（当てっこ）学習")
        names = ["v1", "v2", "v2rank", "v2rank+S"] if a.dump else ["v1", "v2rank", "v2rank+S"]
    dump = {}
    for name in names:
        if name == "v2rank+S":
            S = Sr
        if name.startswith("v2rank"):
            x2, y2, g2 = stage_rows_g(X_t, pr_t, pl_t, tech_t, fi, 2); N2 = fit_rank(x2, y2, g2, a); del x2, y2, g2
            x3, y3, g3 = stage_rows_g(X_t, pr_t, pl_t, tech_t, fi, 3); N3 = fit_rank(x3, y3, g3, a); del x3, y3, g3
            v2 = True
        else:
            v2 = name == "v2"
            x2, y2 = V.stage_rows(X_t, pr_t, pl_t, tech_t, fi, 2, v2); N2 = TK.clf(a.iters, a.lr, a.leaves).fit(x2, y2); del x2, y2
            x3, y3 = V.stage_rows(X_t, pr_t, pl_t, tech_t, fi, 3, v2); N3 = TK.clf(a.iters, a.lr, a.leaves).fit(x3, y3); del x3, y3
        tri = V.tri_v(S, N2, N3, X_v, pr_v, fi, v2)
        if a.dump:
            dump[name] = exacta_of(tri)
        m = TK.metrics(tri, pl_v, pr_v); m.update(V.extra_metrics(tri, pl_v, pr_v)); res[name] = m
        V.log(name, json.dumps({k: round(v, 4) for k, v in m.items()}, ensure_ascii=False))
    if a.dump:
        meta = {}
        for ln in open(Path(a.work) / "races.jsonl", encoding="utf-8"):
            r = json.loads(ln)
            meta[r["id"]] = f"{r['jcd']}-{r['rno']}|{r['date']}"
        out = {}
        for name, ex in dump.items():
            out[name] = {meta.get(rid, str(rid)): {f"{i + 1}-{j + 1}": round(float(ex[k, i, j]), 6) for i in range(6) for j in range(6) if i != j}
                         for k, rid in enumerate(ids_v)}
        Path(a.dump).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
        V.log("書き出し", a.dump, len(ids_v), "レース")
    for k in [n for n in names if n != "v1"]:
        V.log(f"{k} − v1:", json.dumps({kk: round(res[k][kk] - res["v1"][kk], 4) for kk in res["v1"] if kk != "races"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
