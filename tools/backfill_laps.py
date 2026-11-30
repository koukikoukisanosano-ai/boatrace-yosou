"""過去の日付のページが残っている場のオリジナル展示データを、さかのぼって集める。

  python tools/backfill_laps.py --venues 7,11,23 [--since 2024-01-01] [--until 2026-11-29]

- 過去分が残っているのは（2026/11 時点で確認）: 蒲郡(7) 2025年以前から, びわこ(11)・唐津(23) 2026年2月ごろから
- その場が開催していた日（data/openapi の出走表）だけを、新しい日から古い日へ順に取る
- 1日の 1R・2R がどちらも読めない日が 6 開催日続いたら、そこで止める（それより前は残っていないとみなす）
- すでに data/laps にあるレースは取り直さない（--redo で取り直す）
- 1件ごとに間をあける（各場のサイトに負担をかけないように）。途中経過は 1開催日ごとに保存する
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_laps as F  # noqa: E402

# 過去の日付が {D} で指定できるページ
ARCHIVE = {
    7: "/asp/gamagori/sp/kyogi/kyogihtml/recomend/recomend{D}{JJ}{RR}.htm?page=yosen",
    11: "/sp/index.php?page=yosou-cyokuzen&race={R}&day={D}",
    23: "/sp/index.php?page=yosou-cyokuzen&race={R}&day={D}",
}


def race_days(jcd: int, since: date, until: date):
    """その場の開催日と各日のレース番号（新しい順）"""
    out = []
    for y in range(since.year, until.year + 1):
        for f in sorted((F.ROOT / "data" / "openapi" / str(y)).glob("*.json.gz")):
            d = date(int(f.name[:4]), int(f.name[4:6]), int(f.name[6:8]))
            if not (since <= d <= until):
                continue
            try:
                st = json.loads(gzip.decompress(f.read_bytes())).get("programs", {}).get("stadiums") or {}
            except Exception:
                continue
            v = st.get(str(jcd))
            if v:
                rs = sorted(int(r) for r in (v.get("races") or {})) or list(range(1, 13))
                out.append((d, rs))
    return sorted(out, reverse=True)


def fetch(s, jcd, rno, d: date, wait):
    ymd = d.strftime("%Y%m%d")
    url = F.SITES[jcd] + ARCHIVE[jcd].format(R=rno, RR=f"{rno:02d}", D=ymd, JJ=f"{jcd:02d}")
    for i in range(3):
        try:
            r = s.get(url, timeout=20)
            break
        except requests.RequestException:
            time.sleep(5 * (i + 1))
    else:
        return None
    time.sleep(wait)
    if r.status_code != 200:
        return None
    r.encoding = r.apparent_encoding if not r.encoding or r.encoding.lower() == "iso-8859-1" else r.encoding
    boats = F.parse_tables(r.text) or F.parse_text(r.text)
    if not boats:
        return None
    return {"cols": sorted({k for v in boats.values() for k in v}), "boats": boats, "url": url,
            "at": datetime.now(F.JST).isoformat(timespec="seconds"), "backfill": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venues", default="7,11,23")
    ap.add_argument("--since", default="2024-01-01")
    ap.add_argument("--until", default=(datetime.now(F.JST).date() - timedelta(days=1)).isoformat())
    ap.add_argument("--wait", type=float, default=1.0)
    ap.add_argument("--redo", action="store_true", help="すでにあるレースも取り直す")
    ap.add_argument("--max-minutes", type=float, default=330)
    a = ap.parse_args()
    t0 = time.time()
    s = requests.Session()
    s.headers.update({"User-Agent": F.UA, "Accept-Language": "ja"})
    since, until = date.fromisoformat(a.since), date.fromisoformat(a.until)
    F.OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for jcd in [int(x) for x in a.venues.split(",") if x.strip()]:
        if jcd not in ARCHIVE:
            print(f"場{jcd}: 過去分のページがわからないので飛ばします", file=sys.stderr)
            continue
        days = race_days(jcd, since, until)
        miss, got_n, day_n = 0, 0, 0
        for d, rs in days:
            if time.time() - t0 > a.max_minutes * 60:
                print("時間切れ。続きは次の実行で", file=sys.stderr)
                break
            ymd = d.strftime("%Y%m%d")
            p = F.OUT / f"{ymd}.json"
            cur = json.loads(p.read_text()) if p.exists() else {}
            n = 0
            for i, rno in enumerate(rs):
                key = f"{jcd}-{rno}"
                if key in cur and not a.redo:
                    n += 1
                    continue
                g = fetch(s, jcd, rno, d, a.wait)
                if g:
                    cur[key] = g
                    n += 1
                elif i == 1 and n == 0:
                    break   # 1R・2R とも読めない日は、残っていない日
            if n:
                p.write_text(json.dumps(cur, ensure_ascii=False, separators=(",", ":"), sort_keys=True))
                miss, got_n, day_n = 0, got_n + n, day_n + 1
            else:
                miss += 1
                if miss >= 6:
                    print(f"場{jcd}: {ymd} より前は残っていないようです", file=sys.stderr)
                    break
            if day_n and day_n % 20 == 0 and n:
                print(f"  場{jcd}: {ymd} まで {day_n}日 {got_n}レース", file=sys.stderr)
        summary[jcd] = {"days": day_n, "races": got_n, "oldest": ymd if days else None}
        print(f"場{jcd}: {day_n}日 {got_n}レース", file=sys.stderr)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
