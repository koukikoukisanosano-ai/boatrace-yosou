"""直前情報の自動取得（GitHub Actions で数時間動かし続ける）

締切が近いレースの「直前情報」ページ（展示タイム・スタート展示・チルト・部品交換・気象）を
BOAT RACE 公式サイトから取り、docs/live/YYYYMMDD.json に書いて公開する。
公開データ（Boatrace Open API）は約10分おきの更新で間に合わないことがあるため、その穴を埋める。

  python tools/live.py [--max-minutes 330] [--once] [--no-push]

相手サーバーへの配慮: 1回ずつ順番に、間隔を空けて取得する。対象は締切20分前〜締切の
レースで、取れたレースはもう取りに行かない。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import unicodedata
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path  # noqa: F811

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
import odds_parse  # noqa: E402

NOTIFY = json.loads((Path(__file__).resolve().parent.parent / "docs" / "notify.json").read_text()) if (Path(__file__).resolve().parent.parent / "docs" / "notify.json").exists() else {}
DAY_JSON = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "openapi_today.json"


def program_ok(rc: dict) -> bool:
    """出走表がちゃんと入っているか（締切時刻と、全員の登録番号）"""
    rs = rc.get("racers") or {}
    rs = rs.values() if isinstance(rs, dict) else rs
    return bool(rc.get("closed_at")) and bool(rs) and all(x.get("number") for x in rs)

try:
    from bs4 import XMLParsedAsHTMLWarning
    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
except ImportError:  # pragma: no cover
    pass

JST = timezone(timedelta(hours=9))
VENUE = dict(enumerate("桐生 戸田 江戸川 平和島 多摩川 浜名湖 蒲郡 常滑 津 三国 びわこ 住之江 尼崎 鳴門 丸亀 児島 宮島 徳山 下関 若松 芦屋 福岡 唐津 大村".split(), 1))
ROOT = Path(__file__).resolve().parent.parent
PROG_DIR = ROOT / "docs" / "data" / "programs"   # その日の出走表の控え（公開データで抜けたときに戻す。サイトも使う）
LIVE_DIR = ROOT / "docs" / "live"
OFFICIAL = "https://www.boatrace.jp/owpc/pc/race"
OPENAPI = "https://boatraceopenapi.github.io/api/v1"
UA = "Mozilla/5.0 (compatible; boatrace-yosou/1.0; +https://github.com/koukikoukisanosano-ai/boatrace-yosou)"
INTERVAL = 1.0          # 公式サイトへのリクエストを始める間隔（秒）。1回の応答に数秒かかるので3本まで並べる
WORKERS = 3             # 同時に取りに行く数
WINDOW_BEFORE = 20      # 締切の何分前から取りに行くか
RETRY_SEC = 70          # まだ出ていなかったレースを次に見に行くまでの秒数（締切10分前を切ったら40秒）
LEAD = float(NOTIFY.get("lead_min", 5))   # 締切の何分前に買い目を決めて通知するか（投票が間に合うように。2分前なら間に合う）
ODDS_FROM, ODDS_TO = LEAD + 1.0, max(LEAD - 1.5, 1.8)   # この間に1回、2連単・3連単オッズを取って買い目を決める
FINAL_FROM, FINAL_TO = 1.5, 0.4  # 締切1分前ごろに2連単オッズをもう一度取る


def log(*a):
    print(datetime.now(JST).strftime("%H:%M:%S"), *a, flush=True)


def norm(s: str | None) -> str:
    return unicodedata.normalize("NFKC", s or "").replace("\xa0", " ").strip()


def fnum(s: str | None):
    m = re.search(r"-?(?:\d+(?:\.\d+)?|\.\d+)", norm(s))
    return float(m.group()) if m else None


# ---------------------------------------------------------------- 直前情報ページの読み取り
def parse_beforeinfo(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    boats: dict[str, dict] = {}
    for tb in soup.select("div.table1 table.is-w748 tbody"):
        trs = tb.find_all("tr", recursive=False)
        if not trs:
            continue
        tds = trs[0].find_all("td", recursive=False)
        if len(tds) < 8:
            continue
        w = fnum(tds[0].get_text())
        if w is None:
            continue
        parts = []
        for li in tds[7].select("li"):
            t = norm(li.get_text())
            m = re.match(r"(.+?)(?:×(\d+))?$", t)
            if m:
                parts.append(m.group(1) + (m.group(2) or ""))
        adj = None
        if len(trs) >= 3:
            t3 = trs[2].find_all("td", recursive=False)
            if t3:
                adj = fnum(t3[0].get_text())
        prop = norm(tds[6].get_text())
        boats[str(int(w))] = {
            "weight": fnum(tds[3].get_text()), "time": fnum(tds[4].get_text()), "tilt": fnum(tds[5].get_text()),
            "prop": 1 if prop else 0, "parts": parts, "adj": adj,
        }
    # スタート展示: 上から順に進入コース
    for course, box in enumerate(soup.select("div.table1_boatImage1"), start=1):
        n = box.select_one(".table1_boatImage1Number")
        t = box.select_one(".table1_boatImage1Time")
        w = fnum(n.get_text()) if n else None
        if w is None:
            continue
        txt = norm(t.get_text()) if t else ""
        b = boats.setdefault(str(int(w)), {})
        b["course"] = course
        v = fnum(txt.lstrip("FL"))
        if txt.startswith("F") and v is not None:
            b["st"] = -abs(v)
        elif txt.startswith("L"):
            b["st"] = None
        else:
            b["st"] = v
    out: dict = {"boats": boats}
    for unit in soup.select("div.weather1_bodyUnit"):
        cls = " ".join(unit.get("class", []))
        title = norm(unit.select_one(".weather1_bodyUnitLabelTitle").get_text()) if unit.select_one(".weather1_bodyUnitLabelTitle") else ""
        data = norm(unit.select_one(".weather1_bodyUnitLabelData").get_text()) if unit.select_one(".weather1_bodyUnitLabelData") else ""
        img = unit.select_one("p.weather1_bodyUnitImage")
        icls = " ".join(img.get("class", [])) if img is not None else ""
        if "is-weather" in cls and "is-wind" not in cls:
            m = re.search(r"is-weather(\d+)", icls)
            out["weather"] = int(m.group(1)) if m else None
        elif "is-windDirection" in cls:
            m = re.search(r"is-wind(\d+)", icls)
            out["windDir"] = int(m.group(1)) if m else None
        elif "風速" in title:
            out["wind"] = fnum(data)
        elif "気温" in title:
            out["airTemp"] = fnum(data)
        elif "水温" in title:
            out["waterTemp"] = fnum(data)
        elif "波高" in title:
            out["wave"] = fnum(data)
    return out


def complete(info: dict) -> bool:
    """展示が終わって、表示がそろっているか（欠場艇は除く）"""
    bs = [b for b in info.get("boats", {}).values()]
    have = [b for b in bs if b.get("time") is not None and b.get("course") is not None]
    return len(have) >= 3 and len(have) >= len([b for b in bs if b.get("weight") is not None]) - 1 and \
        all(b.get("course") is not None for b in have)


# ---------------------------------------------------------------- 本体
class Live:
    def __init__(self, push: bool):
        self.push = push
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA, "Accept-Language": "ja"})
        self.last_req = 0.0
        self.day = ""
        self.store: dict = {}
        self.schedule: list[dict] = []
        self.sched_at = 0.0
        self.tried: dict[str, float] = {}
        self.dirty = False
        self.unpushed = False
        self.need_deploy = False
        self.last_push = 0.0
        self.stats = {"requests": 0, "captured": 0, "errors": 0}
        self.lock = threading.Lock()
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=WORKERS)

    def path(self) -> Path:
        return LIVE_DIR / f"{self.day.replace('-', '')}.json"

    def load(self, day: str):
        self.day = day
        if self.push:   # 前の実行が保存した最新を取り込んでから始める（古いもので上書きしない）
            self.git("pull", "-q", "--rebase", "-X", "theirs")
        p = self.path()
        self.store = json.loads(p.read_text()) if p.exists() else {"date": day, "updated": None, "races": {}}
        self.store.setdefault("odds", {})
        self.store.setdefault("picks", {})
        self.final_tried = {}
        self.early_tried = {}
        self.tried = {}
        self.odds_tried = {}

    def session(self) -> requests.Session:
        s = getattr(self.local, "s", None)
        if s is None:
            s = self.local.s = requests.Session()
            s.headers.update({"User-Agent": UA, "Accept-Language": "ja"})
        return s

    def official(self, page: str, jcd: int, rno: int) -> str | None:
        with self.lock:  # 全体で間隔を空ける
            wait = INTERVAL - (time.time() - self.last_req)
            if wait > 0:
                time.sleep(wait)
            self.last_req = time.time()
            self.stats["requests"] += 1
        try:
            r = self.session().get(f"{OFFICIAL}/{page}", params={"rno": rno, "jcd": f"{jcd:02d}", "hd": self.day.replace("-", "")}, timeout=40)
            if r.status_code != 200:
                self.stats["errors"] += 1
                log(f"  {page} {jcd}-{rno}: HTTP {r.status_code}")
                return None
            r.encoding = "utf-8"
            return r.text
        except requests.RequestException as e:
            self.stats["errors"] += 1
            log(f"  {page} {jcd}-{rno}: {e}")
            return None

    def refresh_schedule(self):
        """今日のレースと締切時刻、公開データ側の直前情報の有無（Open API）"""
        ymd = self.day
        try:
            r = self.s.get(f"{OPENAPI}/{ymd[:4]}/{ymd.replace('-', '')}.json", params={"t": int(time.time())}, timeout=60)
            if r.status_code == 404:
                r = self.s.get(f"{OPENAPI}/today.json", params={"t": int(time.time())}, timeout=60)
            r.raise_for_status()
            j = r.json()
        except Exception as e:  # noqa: BLE001
            log("公開データの取得に失敗:", e)
            self.sched_at = time.time() - 420  # 3分後にもう一度
            return
        self.patch_programs(j, ymd)
        try:
            DAY_JSON.write_text(json.dumps(j, ensure_ascii=False))
        except Exception as e:  # noqa: BLE001
            log("今日の出走表の保存に失敗:", e)
        sched = []
        # 締切時刻: 公開データで途中から締切時刻が抜ける（null になる）レースがあるため、一度わかった時刻は覚えておく
        #   （docs/live の deadlines に残す。サイトも時刻が抜けたときはここから補う）
        dls = self.store.setdefault("deadlines", {})
        for jcd, st in (j.get("programs", {}).get("stadiums") or {}).items():
            for rno, rc in (st.get("races") or {}).items():
                key = f"{int(jcd)}-{int(rno)}"
                if (rc.get("date") or "") != ymd:
                    continue
                if rc.get("closed_at"):
                    hhmm = rc["closed_at"][11:16]
                    if dls.get(key) != hhmm:
                        dls[key] = hhmm
                        self.dirty = True
                elif not dls.get(key):
                    continue
                pv = (rc.get("preview") or {}).get("racers") or {}
                has = sum(1 for x in pv.values() if x.get("exhibition_time") is not None and x.get("course_number") is not None)
                dl = datetime.fromisoformat(f"{ymd} {dls[key]}:00").replace(tzinfo=JST)
                sched.append({"jcd": int(jcd), "rno": int(rno), "deadline": dl, "openapi_has": has >= len(pv) and has > 0})
        sched.sort(key=lambda x: x["deadline"])
        self.schedule = sched
        self.sched_at = time.time()
        log(f"レース予定 {len(sched)} 件（公開データに直前情報あり {sum(x['openapi_has'] for x in sched)} 件）")

    def patch_programs(self, j: dict, ymd: str):
        """出走表の穴埋め: 公開データで途中から一部のレースの出走表（締切時刻・選手の登録番号・勝率など）が
        抜ける（null になる）ことがある。一度ちゃんと取れた出走表を docs/data/programs/YYYYMMDD.json に残し、抜けたら戻す"""
        if getattr(self, "prog_day", None) != ymd:
            self.prog_day, self.prog_dirty = ymd, False
            pp = PROG_DIR / f"{ymd.replace('-', '')}.json"
            try:
                self.prog = json.loads(pp.read_text()) if pp.exists() else {}
            except Exception:  # noqa: BLE001
                self.prog = {}
        fixed = 0
        for jcd, st in (j.get("programs", {}).get("stadiums") or {}).items():
            for rno, rc in (st.get("races") or {}).items():
                key = f"{int(jcd)}-{int(rno)}"
                if (rc.get("date") or "") != ymd:
                    continue
                if program_ok(rc):
                    keep = {k: v for k, v in rc.items() if k not in ("preview", "result")}
                    if self.prog.get(key) != keep:
                        self.prog[key] = keep
                        self.prog_dirty = True
                elif key in self.prog:
                    rc.update(self.prog[key])
                    fixed += 1
        if fixed:
            log(f"出走表の抜けを補いました: {fixed} レース")

    def targets(self, now: datetime) -> list[dict]:
        out = []
        for x in self.schedule:
            key = f"{x['jcd']}-{x['rno']}"
            mins = (x["deadline"] - now).total_seconds() / 60
            if mins > WINDOW_BEFORE or mins < -2:
                continue
            if key in self.store["races"] or x["openapi_has"]:
                continue
            retry = RETRY_SEC if mins > 10 else 40
            if time.time() - self.tried.get(key, 0) < retry:
                continue
            out.append(x)
        return out

    def odds_targets(self, now: datetime) -> list[dict]:
        """締切の LEAD 分前ごろ（ODDS_FROM〜ODDS_TO）で、まだオッズを取っていないレース"""
        out = []
        for x in self.schedule:
            key = f"{x['jcd']}-{x['rno']}"
            mins = (x["deadline"] - now).total_seconds() / 60
            if not (ODDS_TO <= mins <= ODDS_FROM) or key in self.store["odds"]:
                continue
            if time.time() - self.odds_tried.get(key, 0) < 50:
                continue
            out.append(x)
        return out

    def final_targets(self, now: datetime) -> list[dict]:
        """締切1分前ごろで、まだ2回目の2連単オッズを取っていないレース"""
        out = []
        for x in self.schedule:
            key = f"{x['jcd']}-{x['rno']}"
            mins = (x["deadline"] - now).total_seconds() / 60
            rec = self.store["odds"].get(key)
            if not (FINAL_TO <= mins <= FINAL_FROM) or not rec or rec.get("final"):
                continue
            if time.time() - self.final_tried.get(key, 0) < 15:
                continue
            out.append(x)
        return out

    def fetch_exacta(self, x: dict):
        h2 = self.official("odds2tf", x["jcd"], x["rno"])
        try:
            return x, (odds_parse.parse("odds2tf", h2) if h2 else None)
        except Exception as e:  # noqa: BLE001
            log("2連単オッズの読み取り失敗", e)
            return x, None

    EARLY = (("5", 4.4, 5.6), ("3", 2.6, 3.4))   # 記録のみ: 締切5分前・3分前の2連複・2連単オッズ（何分前に判定するのが一番いいかを比べる用）

    def early_targets(self, now: datetime) -> list[tuple]:
        out = []
        early = self.store.setdefault("early", {})
        for x in self.schedule:
            key = f"{x['jcd']}-{x['rno']}"
            mins = (x["deadline"] - now).total_seconds() / 60
            for tag, lo, hi in self.EARLY:
                if lo <= mins <= hi and f"q{tag}" not in early.get(key, {}) and time.time() - self.early_tried.get(key + tag, 0) > 20:
                    out.append((x, tag))
        return out

    def capture_early(self, xs: list[tuple]):
        for x, tag in xs:
            self.early_tried[f"{x['jcd']}-{x['rno']}{tag}"] = time.time()
        res = list(self.pool.map(lambda a: (a[1],) + self.fetch_exacta(a[0]), xs))
        for tag, x, od in res:
            if not od or not od.get("q") or sum(v is not None for v in od["q"]) < 8:
                continue
            key = f"{x['jcd']}-{x['rno']}"
            rec = self.store.setdefault("early", {}).setdefault(key, {})
            rec[f"q{tag}"], rec[f"e{tag}"], rec[f"at{tag}"] = od["q"], od.get("e"), datetime.now(JST).isoformat(timespec="seconds")
            self.dirty = True

    def capture_final(self, xs: list[dict]):
        for x in xs:
            self.final_tried[f"{x['jcd']}-{x['rno']}"] = time.time()
        for x, od in self.pool.map(self.fetch_exacta, xs):
            if not od or not od.get("e") or sum(v is not None for v in od["e"]) < 15:
                continue
            key = f"{x['jcd']}-{x['rno']}"
            now = datetime.now(JST)
            rec = self.store["odds"][key]
            if rec.get("e") and "e0" not in rec:
                rec["e0"], rec["at0"] = rec["e"], rec.get("at")   # 1回目（買い目を決めたとき）の2連単オッズも残す（オッズの動きを調べる用）
                if rec.get("q"):
                    rec["q0"] = rec["q"]                           # 2連複も（記録のみの2連複の答え合わせ用）
            rec.update({"e": od["e"], "at": now.isoformat(timespec="seconds"), "site": od.get("at"), "final": True})
            if od.get("q") and sum(v is not None for v in od["q"]) >= 8:
                rec["q"] = od["q"]
            self.store["updated"] = now.isoformat(timespec="seconds")
            self.dirty = True
            self.stats["odds_final"] = self.stats.get("odds_final", 0) + 1
            log(f"2連単オッズ（締切前の再取得） {key} 締切{x['deadline']:%H:%M}（あと{(x['deadline'] - now).total_seconds() / 60:.1f}分）")

    def soon(self, now: datetime) -> bool:
        """締切2分半以内で、まだ再取得していないレースがあるか（あれば短い間隔で回す）"""
        for x in self.schedule:
            mins = (x["deadline"] - now).total_seconds() / 60
            rec = self.store["odds"].get(f"{x['jcd']}-{x['rno']}")
            if FINAL_TO <= mins <= 2.5 and not (rec and rec.get("final")):
                return True
        return False

    def notify_targets(self, now: datetime) -> list[str]:
        """買い目を決めて知らせるレース: 締切の LEAD 分前ごろに2連単オッズを取れたら、すぐ（締切まで時間があるうちに）"""
        out = []
        for x in self.schedule:
            key = f"{x['jcd']}-{x['rno']}"
            if key in self.store["picks"]:
                continue
            rec = self.store["odds"].get(key) or {}
            mins = (x["deadline"] - now).total_seconds() / 60
            if rec.get("e") and mins > 0.3:
                out.append(key)
        return out

    def deadline_of(self, key: str):
        for x in self.schedule:
            if f"{x['jcd']}-{x['rno']}" == key:
                return x["deadline"]
        return None

    def notify(self, keys: list[str]):
        """ページと同じ計算（tools/pick.mjs）で買い目を決め、買いなら通知（ntfy）する"""
        if not keys or not DAY_JSON.exists():
            return
        # 今のオッズ・直前情報（まだファイルに書いていない分も）を一時ファイルに書いて渡す。
        # （保存前のファイルを渡すと、取ったばかりのオッズが入っておらず「判定できず」になる: 11/26朝の不具合）
        tmp = Path("/tmp") / f"live-pick-{self.day}.json"
        tmp.write_text(json.dumps(self.store, ensure_ascii=False, separators=(",", ":")))
        try:
            r = subprocess.run(["node", str(ROOT / "tools" / "pick.mjs"), str(DAY_JSON), str(tmp), ",".join(keys)],
                               capture_output=True, text=True, timeout=60)
            outs = [json.loads(ln) for ln in r.stdout.splitlines() if ln.strip()]
        except Exception as e:  # noqa: BLE001
            log("買い目の計算に失敗:", e)
            return
        now = datetime.now(JST)
        batch = {}
        for o in outs:
            key = o["key"]
            if o.get("d"):
                dd = o["d"]
                batch[key] = {k: dd.get(k) for k in ("state", "why", "picks", "top", "fav")}
            final = bool((self.store["odds"].get(key) or {}).get("final"))
            self.store["picks"][key] = {"state": o["state"], "picks": o["picks"], "at": now.isoformat(timespec="seconds"), "final": final}
            if o.get("probs"):
                self.store["picks"][key]["probs"] = o["probs"]   # 決めた時の30通りの確率（直前情報込み）
            q = o.get("q") or {}
            if q:
                self.store["picks"][key]["q"] = q                # 2連複（記録のみ・お金はかけない）
            if o.get("k"):
                self.store["picks"][key]["k"] = o["k"]           # 拡連複（記録のみ・通知はしない）
            if o.get("f"):
                self.store["picks"][key]["f"] = o["f"]           # 3連複（記録のみ・通知はしない）
            if o.get("w"):
                self.store["picks"][key]["w"] = o["w"]           # 単勝（記録のみ・通知はしない）
            d = o.get("d") or {}
            if d:
                self.store["picks"][key]["d"] = d                # 2連複「予想と人気が割れた時」（メイン）
            if NOTIFY.get("mode") == "split":   # 通知はこの買い方だけ（docs/notify.json の mode: split）
                self.dirty = True
                race_topic = NOTIFY.get("topic_race") or NOTIFY.get("topic")   # 買い目の通知は別のトピック（まとめと分けて、受け取るかを選べる）
                if d.get("state") != "buy" or not race_topic or not NOTIFY.get("per_race", True):
                    continue   # per_race: false → レースごとの通知はしない（1日の最後のまとめだけ: day_summary）
                t, fav = d["picks"][0], d.get("fav") or {}
                dl = self.deadline_of(key)
                left = f"\n締切まで約{max(1, int((dl - now).total_seconds() // 60))}分" if dl else ""
                msg = {"topic": race_topic, "title": f"2連複 {t['combo']} {t['odds']:.1f}倍｜{o['venue']}{o['rno']}R {o['closedAt']}締切",
                       "message": f"予想の1番 {t['combo']}（確率{t['p'] * 100:.1f}%・{t['odds']:.1f}倍）\n人気の1番 {fav.get('combo', '-')}（{fav.get('odds', 0):.1f}倍）{left}",
                       "tags": ["dart"], "priority": 4, "click": NOTIFY.get("page", "")}
                try:
                    res = self.s.post("https://ntfy.sh/", data=json.dumps(msg, ensure_ascii=False).encode("utf-8"), timeout=15)
                    log(f"通知 {key} 2連複割れ {t['combo']}（{res.status_code}）")
                    self.stats["notify"] = self.stats.get("notify", 0) + 1
                except Exception as e:  # noqa: BLE001
                    log("通知に失敗:", e)
                continue
            self.dirty = True
            qbuy = q.get("state") == "buy"
            qline = ("\n［記録のみ・買わない］2連複 " + " ".join(f"{p['combo']} {p['odds']:.1f}倍" for p in q["picks"])) if qbuy else ""
            if not NOTIFY.get("topic") or (o["state"] != "buy" and not qbuy):
                continue
            if not NOTIFY.get("exacta", True):   # 2連単は隠す設定（docs/notify.json の exacta: false）: 2連複だけ知らせる（2連単の判定は裏で記録を続ける）
                if not qbuy:
                    continue
                det = " / ".join(f"{p['combo']} {p['odds']:.1f}倍・確率{p['p'] * 100:.1f}%・期待値{p['ev']:.2f}" for p in q["picks"])
                dl = self.deadline_of(key)
                left = f"\n締切まで約{max(1, int((dl - now).total_seconds() // 60))}分" if dl else ""
                msg = {"topic": NOTIFY["topic"], "title": f"2連複 {' '.join(p['combo'] for p in q['picks'])}｜{o['venue']}{o['rno']}R {o['closedAt']}締切",
                       "message": f"{det}{left}\n（記録中・お金はかけない）", "tags": ["memo"], "priority": 4, "click": NOTIFY.get("page", "")}
                try:
                    res = self.s.post("https://ntfy.sh/", data=json.dumps(msg, ensure_ascii=False).encode("utf-8"), timeout=15)
                    log(f"通知 {key} 2連複（{res.status_code}）")
                except Exception as e:  # noqa: BLE001
                    log("通知に失敗:", e)
                continue
            if o["state"] != "buy":   # 2連複（記録のみ）だけのレース: 控えめに知らせる
                msg = {"topic": NOTIFY["topic"], "title": f"記録のみ 2連複 {' '.join(p['combo'] for p in q['picks'])}｜{o['venue']}{o['rno']}R {o['closedAt']}締切",
                       "message": "2連複の仮想記録です（買わなくてOK）" + qline.replace("\n", "\n", 1), "tags": ["memo"], "priority": 2, "click": NOTIFY.get("page", "")}
                try:
                    self.s.post("https://ntfy.sh/", data=json.dumps(msg, ensure_ascii=False).encode("utf-8"), timeout=15)
                except Exception as e:  # noqa: BLE001
                    log("通知に失敗:", e)
                continue
            stake = max(100, int(NOTIFY.get("bank", 500000) / 200 / 100) * 100)
            combos = " ".join(p["combo"] for p in o["picks"])
            dl = self.deadline_of(key)
            left = f"\n締切まで約{max(1, int((dl - now).total_seconds() // 60))}分" if dl else ""
            detail = " / ".join(f"{p['combo']} {p['odds']:.1f}倍・確率{p['p'] * 100:.1f}%・期待値{p['ev']:.2f}" for p in o["picks"])
            msg = {"topic": NOTIFY["topic"], "title": f"買い 2連単 {combos}｜{o['venue']}{o['rno']}R {o['closedAt']}締切",
                   "message": f"{detail}\n{stake:,}円（入金{NOTIFY.get('bank', 500000) // 10000}万円の1/200）{left}{qline}",
                   "tags": ["moneybag"], "priority": 4, "click": NOTIFY.get("page", "")}
            try:
                res = self.s.post("https://ntfy.sh/", data=json.dumps(msg, ensure_ascii=False).encode("utf-8"), timeout=15)
                log(f"通知 {key} {combos}（{res.status_code}）")
                self.stats["notify"] = self.stats.get("notify", 0) + 1
            except Exception as e:  # noqa: BLE001
                log("通知に失敗:", e)
        self.send_data(batch)

    def send_data(self, batch: dict):
        """判定（買い・見送り）をサイトにすぐ届ける: 通知とは別の ntfy トピック（誰も購読しない・データ用）に1回の判定分をまとめて1通。
        GitHub Pages の反映（1〜3分）を待たずに、サイトが締切前に判定を出せる。買い目の通知を優先し、回数の上限に当たったら今日は送らない"""
        topic = NOTIFY.get("topic_data")
        if not batch or not topic or self.stats.get("data_off"):
            return
        body = json.dumps({"day": self.day, "d": batch}, ensure_ascii=False, separators=(",", ":"))
        if len(body.encode("utf-8")) > 3900:   # 1通の上限（4KB）に収める
            items = list(batch.items()); half = len(items) // 2
            self.send_data(dict(items[:half])); self.send_data(dict(items[half:]))
            return
        try:
            r = self.s.post(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), headers={"Priority": "1", "Title": "data"}, timeout=10)
            if r.status_code == 429:
                self.stats["data_off"] = 1
                log("判定データの送信: 回数の上限に当たったので今日は止めます")
        except Exception as e:  # noqa: BLE001
            log("判定データの送信に失敗:", e)

    def fetch_odds(self, x: dict):
        html = self.official("odds3t", x["jcd"], x["rno"])
        od = odds_parse.parse("odds3t", html) if html else None
        if od and od.get("t"):
            # 2連単（と2連複）も取る。取れなくても3連単だけで使う
            h2 = self.official("odds2tf", x["jcd"], x["rno"])
            if h2:
                try:
                    o2 = odds_parse.parse("odds2tf", h2)
                    od["e"], od["q"] = o2.get("e"), o2.get("q")
                except Exception as e:  # noqa: BLE001
                    log("2連単オッズの読み取り失敗", e)
            # 単勝（記録のみ）。取れなくても続ける
            hw = self.official("oddstf", x["jcd"], x["rno"])
            if hw:
                try:
                    od["w"] = odds_parse.parse("oddstf", hw).get("w")
                except Exception as e:  # noqa: BLE001
                    log("単勝オッズの読み取り失敗", e)
            # 3連複（記録のみ）。取れなくても続ける
            hf = self.official("odds3f", x["jcd"], x["rno"])
            if hf:
                try:
                    od["f"] = odds_parse.parse("odds3f", hf).get("f")
                except Exception as e:  # noqa: BLE001
                    log("3連複オッズの読み取り失敗", e)
            # 拡連複（記録のみ）。取れなくても続ける
            hk = self.official("oddsk", x["jcd"], x["rno"])
            if hk:
                try:
                    od["k"] = odds_parse.parse("oddsk", hk).get("k")
                except Exception as e:  # noqa: BLE001
                    log("拡連複オッズの読み取り失敗", e)
        return x, od

    def capture_odds(self, xs: list[dict]):
        for x in xs:
            self.odds_tried[f"{x['jcd']}-{x['rno']}"] = time.time()
        for x, od in self.pool.map(self.fetch_odds, xs):
            if not od or not od.get("t") or sum(v is not None for v in od["t"]) < 60:
                continue
            key = f"{x['jcd']}-{x['rno']}"
            now = datetime.now(JST)
            rec = {"at": now.isoformat(timespec="seconds"), "site": od.get("at"), "t": od["t"]}
            if od.get("e") and sum(v is not None for v in od["e"]) >= 15:
                rec["e"] = od["e"]
            if od.get("q") and sum(v is not None for v in od["q"]) >= 8:
                rec["q"] = od["q"]
            if od.get("k") and sum(1 for v in od["k"] if v and v[0] is not None) >= 8:
                rec["k"] = od["k"]   # 拡連複（記録のみ）: 決めた時のオッズ（締切1分前の取り直しでは上書きしない）
            if od.get("f") and sum(v is not None for v in od["f"]) >= 10:
                rec["f"] = od["f"]   # 3連複（記録のみ）: 決めた時のオッズ
            if od.get("w") and sum(v is not None for v in od["w"]) >= 4:
                rec["w"] = od["w"]   # 単勝（記録のみ）: 決めた時のオッズ
            self.store["odds"][key] = rec
            self.store["updated"] = now.isoformat(timespec="seconds")
            self.dirty = True
            self.stats["odds"] = self.stats.get("odds", 0) + 1
            log(f"オッズ {key} 締切{x['deadline']:%H:%M}（あと{(x['deadline'] - now).total_seconds() / 60:.1f}分）")

    def fetch(self, x: dict):
        html = self.official("beforeinfo", x["jcd"], x["rno"])
        return x, (parse_beforeinfo(html) if html else None)

    def capture_many(self, xs: list[dict]):
        for x in xs:
            self.tried[f"{x['jcd']}-{x['rno']}"] = time.time()
        for x, info in self.pool.map(self.fetch, xs):
            if info is not None:
                self.store_info(x, info)

    def store_info(self, x: dict, info: dict):
        key = f"{x['jcd']}-{x['rno']}"
        if not complete(info):
            return
        info["at"] = datetime.now(JST).isoformat(timespec="seconds")
        self.store["races"][key] = info
        self.store["updated"] = info["at"]
        self.dirty = True
        self.stats["captured"] += 1
        mins = (x["deadline"] - datetime.now(JST)).total_seconds() / 60
        log(f"取得 {key} 締切{x['deadline']:%H:%M}（あと{mins:.1f}分）")

    def git(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)

    def merge_saved(self):
        """保存済みのファイル（ほかの実行が書いた分も含む）にあって、手元にないレースを取り込む"""
        p = self.path()
        if not p.exists():
            return
        try:
            saved = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            return
        for sec in ("races", "odds", "picks", "deadlines", "early"):
            mine = self.store.setdefault(sec, {})
            for k, v in (saved.get(sec) or {}).items():
                if k not in mine:
                    mine[k] = v
                elif sec == "odds" and v.get("final") and not mine[k].get("final"):
                    mine[k] = {**mine[k], **v}

    def publish(self):
        """書き出して保存（push）し、ページの公開を依頼する。push できなかった分は次の回にまとめて送る"""
        if self.dirty:
            LIVE_DIR.mkdir(parents=True, exist_ok=True)
            if self.push:
                self.git("pull", "-q", "--rebase", "-X", "theirs")   # 先に最新を取り込み、
            self.merge_saved()                                        # 手元にないレースを足してから書く
            self.path().write_text(json.dumps(self.store, ensure_ascii=False, separators=(",", ":")))
            self.dirty = False
            progs = []
            if getattr(self, "prog_dirty", False) and getattr(self, "prog", None):
                PROG_DIR.mkdir(parents=True, exist_ok=True)
                pp = PROG_DIR / f"{self.prog_day.replace('-', '')}.json"
                pp.write_text(json.dumps(self.prog, ensure_ascii=False, separators=(",", ":")))
                self.prog_dirty = False
                progs.append(str(pp.relative_to(ROOT)))
            if self.push:
                rel = str(self.path().relative_to(ROOT))
                self.git("add", rel, *progs, *getattr(self, "lap_files", []))
                if self.git("diff", "--cached", "--quiet").returncode != 0:
                    self.git("commit", "-q", "-m", f"直前情報 {datetime.now(JST):%H:%M}")
                    self.unpushed = True
        if not self.push or not getattr(self, "unpushed", False):
            return
        for i in range(4):
            pull = self.git("pull", "-q", "--rebase", "-X", "theirs")
            if pull.returncode != 0:
                self.git("rebase", "--abort")
            r = self.git("push", "-q")
            if r.returncode == 0:
                self.unpushed = False
                break
            log("保存に失敗（やり直します）:", (r.stderr or pull.stderr).strip().splitlines()[-1:] )
            time.sleep(3 * (i + 1))
        if self.unpushed:
            return  # 次のループでもう一度
        self.last_push = time.time()
        self.need_deploy = True

    def deploy(self):
        """GitHub Pages に反映（別のワークフローで公開）。失敗したら次のループでもう一度"""
        if not self.need_deploy or not self.push:
            return
        r = subprocess.run(["gh", "workflow", "run", "pages.yml", "--ref", "main"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            log("公開の依頼に失敗（次の回にもう一度）:", r.stderr.strip()[:200])
        else:
            self.need_deploy = False
            log("保存して公開を依頼しました")

    def capture_laps(self, now: datetime, limit: int = 2):
        """オリジナル展示データ（一周・まわり足・直線）: 締切を過ぎたレースから、各場のサイトで1レースずつ取る（data/laps）"""
        try:
            import fetch_laps
        except Exception as e:  # noqa: BLE001
            log("fetch_laps を読み込めません", e); return 0
        ymd = self.day.replace("-", "")
        if getattr(self, "laps_day", None) != ymd:
            self.laps_day = ymd
            lp = fetch_laps.OUT / f"{ymd}.json"; sp = fetch_laps.OUT / "sources.json"
            self.laps = json.loads(lp.read_text()) if lp.exists() else {}
            self.lap_src = json.loads(sp.read_text()) if sp.exists() else {}
            self.lap_skip, self.lap_tried, self.laps_dirty = set(), {}, False
        n = 0
        for x in self.schedule:
            if n >= limit:
                break
            key = f"{x['jcd']}-{x['rno']}"
            if key in self.laps or x["jcd"] in self.lap_skip or now < x["deadline"] + timedelta(minutes=1):
                continue
            tries = self.lap_tried.get(key, 0)
            if tries >= 2:
                continue
            self.lap_tried[key] = tries + 1
            n += 1
            got = fetch_laps.fetch_one(self.s, x["jcd"], x["rno"], ymd, self.lap_src, wait=1.0)
            if got:
                self.laps[key] = got
                self.laps_dirty = True
                self.stats["laps"] = self.stats.get("laps", 0) + 1
            elif str(x["jcd"]) not in self.lap_src and tries >= 1:
                self.lap_skip.add(x["jcd"])   # 読めるページが見つからない場は、今日はもう取りに行かない
        if self.laps_dirty:
            fetch_laps.OUT.mkdir(parents=True, exist_ok=True)
            (fetch_laps.OUT / f"{ymd}.json").write_text(json.dumps(self.laps, ensure_ascii=False, separators=(",", ":"), sort_keys=True))
            (fetch_laps.OUT / "sources.json").write_text(json.dumps(self.lap_src, ensure_ascii=False, indent=1, sort_keys=True))
            self.laps_dirty = False
            self.lap_files = [f"data/laps/{ymd}.json", "data/laps/sources.json"]
            self.dirty = True
        return n

    def day_results(self) -> dict:
        """公開データ（Open API）から今日の結果: {"jcd-rno": (2連複の払戻 {組: 金額}, 返還の艇)}。結果が出たレースだけ"""
        try:
            r = self.s.get(f"{OPENAPI}/{self.day[:4]}/{self.day.replace('-', '')}.json", params={"t": int(time.time())}, timeout=60)
            r.raise_for_status()
            j = r.json()
        except Exception as e:  # noqa: BLE001
            log("結果の取得に失敗:", e)
            return {}
        out = {}
        for jcd, st in (j.get("programs", {}).get("stadiums") or {}).items():
            for rno, rc in (st.get("races") or {}).items():
                res = rc.get("result") or {}
                q = (res.get("payouts") or {}).get("quinella") or []
                if (rc.get("date") or "") != self.day or not q:
                    continue
                out[f"{int(jcd)}-{int(rno)}"] = ({x.get("combination"): x.get("amount") or 0 for x in q}, [int(b) for b in (res.get("refunds") or [])])
        return out

    def day_summary(self, wait_minutes: float = 100):
        """今日の最後のレースが終わったら1回だけ通知: 2連複の割れ狙い（確率20%以上）を買っていたら今日どうだったか（仮想）"""
        if not NOTIFY.get("topic") or not NOTIFY.get("summary") or self.store.get("summary_sent"):
            return
        min_p = float(NOTIFY.get("min_p", 0.2))
        split = {k: v["d"] for k, v in (self.store.get("picks") or {}).items()
                 if (v.get("d") or {}).get("top") and (v["d"].get("state") == "buy" or v["d"].get("why") == "lowp")}
        until = time.time() + wait_minutes * 60
        while True:   # 公開データに結果が出るのを待つ（約10分おきの更新）
            res = self.day_results()
            # 締切から90分たっても結果が無いレースは中止（荒天の打ち切りなど。舟券は返還）とみなして待たない
            now = datetime.now(JST)
            def recent(k):
                hm = (self.store.get("deadlines") or {}).get(k)
                return bool(hm) and datetime.fromisoformat(f"{self.day} {hm}:00").replace(tzinfo=JST) > now - timedelta(minutes=90)
            pending = [k for k in split if k not in res and recent(k)]
            if not pending or time.time() > until:
                break
            log(f"まとめの通知: 結果待ち {len(pending)} レース")
            time.sleep(300)
        stake = max(100, int(NOTIFY.get("bank", 500000) / 200 / 100) * 100)
        dls = self.store.get("deadlines") or {}
        def score(keys):
            n = hits = 0; ret = 0.0; lines = []
            for k in sorted(keys, key=lambda k: dls.get(k, "99:99")):
                d = split[k]; c = d["top"]["combo"]
                if k not in res:
                    lines.append(f"{dls.get(k, '')} {VENUE.get(int(k.split('-')[0]), k)}{k.split('-')[1]}R {c} 結果なし（中止とみなして数えない）"); continue
                pay, refunds = res[k]
                n += 1
                if any(int(b) in refunds for b in c.split("=")):
                    ret += 1; lines.append(f"{dls.get(k, '')} {VENUE.get(int(k.split('-')[0]), k)}{k.split('-')[1]}R {c} 返還"); continue
                a = pay.get(c, 0) / 100
                if a:
                    hits += 1; ret += a
                lines.append(f"{dls.get(k, '')} {VENUE.get(int(k.split('-')[0]), k)}{k.split('-')[1]}R {c} " + (f"◎的中 {a:.1f}倍" if a else "外れ"))
            return n, hits, ret, lines
        hi = [k for k, d in split.items() if d["top"]["p"] >= min_p]
        lo = [k for k, d in split.items() if d["top"]["p"] < min_p]
        n, hits, ret, lines = score(hi)
        ln, lhits, lret, _ = score(lo)
        if n:
            gain = (ret - n) * stake
            title = f"今日の割れ狙い（仮想） {n}点 {hits}本的中 回収{ret / n * 100:.0f}% {'+' if gain >= 0 else ''}{gain:,.0f}円"
        else:
            title = "今日の割れ狙い（仮想） 買いになったレースはありませんでした"
        body = "\n".join(lines)
        body += f"\n\n1点{stake:,}円で計算（自分の賭け金でオッズが下がる分は引く前）"
        if ln:
            body += f"\n確率{min_p * 100:.0f}%未満で見送った分: {ln}点 {lhits}本的中 回収{lret / ln * 100:.0f}%"
        msg = {"topic": NOTIFY["topic"], "title": title, "message": body, "tags": ["bar_chart"], "priority": 3, "click": NOTIFY.get("page", "")}
        try:
            r = self.s.post("https://ntfy.sh/", data=json.dumps(msg, ensure_ascii=False).encode("utf-8"), timeout=15)
            log(f"まとめの通知（{r.status_code}）: {title}")
            if r.status_code == 200:
                self.store["summary_sent"] = datetime.now(JST).isoformat(timespec="seconds")
                self.dirty = True
        except Exception as e:  # noqa: BLE001
            log("まとめの通知に失敗:", e)

    def day_report(self):
        """その日のうちにグラフも更新: まとめの通知の後（結果はそろっている）、今日の公開データを data/openapi に保存して
        答え合わせ（tools/report.mjs）を走らせ、docs/data/report.json を保存する。翌朝の処理でも同じ日をもう一度作り直す"""
        if self.store.get("report_done") or not self.push:
            return
        try:
            import fetch_openapi as fo   # tools/ は import のパスに入っている
            from datetime import date as _date
            d = _date.fromisoformat(self.day)
            j = fo.fetch_day(self.s, d)
            if not j:
                return
            fo.save(d, j)
            r = subprocess.run(["node", str(ROOT / "tools" / "report.mjs"), self.day], cwd=ROOT, capture_output=True, text=True, timeout=1200)
            log("今日の答え合わせ:", (r.stdout or r.stderr).strip().splitlines()[-1:] )
            if r.returncode != 0:
                return
            self.git("add", str(fo.path_for(d).relative_to(ROOT)), "docs/data/report.json", "data/preds")
            if self.git("diff", "--cached", "--quiet").returncode != 0:
                self.git("commit", "-q", "-m", f"答え合わせ {self.day}（当日）")
                self.unpushed = True
            self.store["report_done"] = datetime.now(JST).isoformat(timespec="seconds")
            self.dirty = True
            self.publish()
        except Exception as e:  # noqa: BLE001
            log("今日の答え合わせに失敗:", e)

    def run(self, max_minutes: float, once: bool):
        started = time.time()
        while True:
            now = datetime.now(JST)
            day = now.strftime("%Y-%m-%d")
            if day != self.day:
                self.load(day)
                self.refresh_schedule()
            elif time.time() - self.sched_at > 600:
                self.refresh_schedule()
            # 今日の最後のレースが終わったら終了
            if self.schedule and now > self.schedule[-1]["deadline"] + timedelta(minutes=5):
                for _ in range(80):   # 残りのオリジナル展示データを取ってから終わる
                    if not self.capture_laps(datetime.now(JST), limit=6):
                        break
                log("今日のレースは終わりました")
                if not once:
                    self.day_summary()
                    self.day_report()
                break
            self.capture_final(self.final_targets(now)[:3])  # 締切1分前の2連単オッズを最優先
            if self.dirty:
                self.publish()                                # すぐ届ける（買い目の計算もこのファイルを読む）
            nk = self.notify_targets(datetime.now(JST))
            if nk:
                self.notify(nk)
                self.publish()
            busy = self.soon(datetime.now(JST))               # もうすぐ再取得するレースがあるなら、ほかは少しずつ
            self.capture_odds(self.odds_targets(now)[:3 if busy else 6])
            nk = self.notify_targets(datetime.now(JST))      # オッズが取れたら次の周を待たずにすぐ判定・通知（締切まで時間を残す）
            if nk:
                self.notify(nk)
                self.publish()
            et = self.early_targets(datetime.now(JST))       # 記録のみ（判定の後に回す）
            if et:
                self.capture_early(et[:4])
            self.capture_many(self.targets(now)[:3 if busy else 12])
            if not busy:
                self.capture_laps(datetime.now(JST))
            self.publish()
            self.deploy()
            if once:
                break
            if time.time() - started > max_minutes * 60 and not self.soon(datetime.now(JST)):
                log("時間になったので終了（次の実行に引き継ぎ）")
                Path(os.environ.get("RUNNER_TEMP", "/tmp"), "live_continue").write_text("1")   # ワークフローが次の実行をすぐ予約する
                break
            time.sleep(4 if self.soon(datetime.now(JST)) else 20)
        self.publish()
        self.deploy()
        log("集計:", json.dumps(self.stats, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=330)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--parse", help="保存したHTMLを読み取って表示（確認用）")
    a = ap.parse_args()
    if a.parse:
        print(json.dumps(parse_beforeinfo(Path(a.parse).read_text(encoding="utf-8")), ensure_ascii=False, indent=1))
        return 0
    Live(push=not a.no_push).run(a.max_minutes, a.once)
    return 0


if __name__ == "__main__":
    sys.exit(main())
