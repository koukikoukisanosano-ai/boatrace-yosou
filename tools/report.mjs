// 毎日の成績（答え合わせ）を記録する: docs/data/report.json
// その日の朝に用意した近況と、その日より前までで学習したモデルで予想し直すので、ずるの無い成績になる
//   node tools/report.mjs [YYYY-MM-DD ...]   (省略時は昨日)
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { normalizeDay, Snapshot, prepareModel, predictRace, evPicks, SPLIT_MIN_P } from '../docs/js/core.js';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const OUT = path.join(ROOT, 'docs', 'data', 'report.json');
const jst = (offsetDays = 0) => new Date(Date.now() + 9 * 3600e3 + offsetDays * 86400e3).toISOString().slice(0, 10);
const dates = process.argv.slice(2).filter((a) => /^\d{4}-\d{2}-\d{2}$/.test(a));
if (!dates.length) dates.push(jst(-1));

const model = prepareModel(JSON.parse(fs.readFileSync(path.join(ROOT, 'docs', 'model', 'model.json'), 'utf8')));
const report = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT, 'utf8')) : { days: [] };
const researchFile = path.join(ROOT, 'docs', 'data', 'research.json');
const recs = fs.existsSync(researchFile) ? (JSON.parse(fs.readFileSync(researchFile, 'utf8')).recommend || []) : [];
// 2連単の買い方（学習で選んだ決め方: model.bet）。予想はオッズを混ぜない
const EV_RULES = model.bet ? [{ kind: 'exacta', title: '2連単 期待値の買い目（メイン）', rule: { ...model.bet.rule, alpha: 1 } }] : [];
const QKEY = '2連複（記録のみ）';
const KKEY = '拡連複（記録のみ）';
const FKEY = '3連複（記録のみ）';
const DKEY = '2連複 予想と人気が割れた時';                    // 11/25から確率20%以上だけ（前の日にも同じ条件を当てはめて記録）
const DLKEY = '2連複 割れ狙い（確率20%未満・記録のみ）';
const D1KEY = '2連複 割れ狙い（1号艇を含む）';      // DKEY を買い目に1号艇を含むかで分けたもの（グラフ用）
const D0KEY = '2連複 割れ狙い（1号艇を含まない）';
// 場の上位半分・下位半分: 2026年1〜10月の公平な検証（確定オッズ）で、割れ狙い（確率20%以上）の回収率が高かった12場 / 低かった12場。
// 実際の記録とは別のデータで決めておき、実際の記録で強い場が今も強いかを確かめる（実際の記録で決めると、必ずそう見えてしまうため）
const TOP_VENUES = [10, 22, 24, 2, 18, 23, 8, 15, 6, 3, 4, 20];   // 三国 福岡 大村 戸田 徳山 唐津 常滑 丸亀 浜名湖 江戸川 平和島 若松
const DVHKEY = '2連複 割れ狙い（過去に強かった12場）';
const DVLKEY = '2連複 割れ狙い（過去に弱かった12場）';
const DV1KEY = '2連複 割れ狙い（強かった12場・1号艇を含む）';
const DV6KEY = '2連複 割れ狙い（強かった6場・1号艇を含む）';
const DV6AKEY = '2連複 割れ狙い（強かった6場）';
const DWKEY = '2連複 割れ狙い（平日のみ）';   // 土日・祝日を除く
const DGKEY = '2連複 割れ狙い（平日×1号艇を含む×7倍未満）';   // 12/1に、それまでの実際の記録で良かった側の条件を全部重ねたもの（後から選んだ条件なので、12/1までは良く見えて当たり前）
const HKEY = '2連複 割れ狙い（ハイブリッド・参考）';
const HBKEY = '2連複 割れ狙い（比べる用・今のモデルを同じ計算で）';   // tools/hybrid.py の base: ハイブリッドと同じ計算の仕方で今の作り   // 別のモデル（tools/hybrid.py）で同じルールを当てはめた記録。本番の買い目とは別
const HOLIDAYS = new Set(['2026-01-01', '2026-01-12', '2026-02-11', '2026-02-23', '2026-03-20', '2026-04-29', '2026-05-03', '2026-05-04', '2026-05-05', '2026-05-06',
  '2026-07-20', '2026-08-11', '2026-09-21', '2026-09-22', '2026-09-23', '2026-10-12', '2026-11-03', '2026-11-23',
  '2027-01-01', '2027-01-11', '2027-02-11', '2027-02-23', '2027-03-21', '2027-03-22', '2027-04-29', '2027-05-03', '2027-05-04', '2027-05-05',
  '2027-07-19', '2027-08-11', '2027-09-20', '2027-09-23', '2027-10-11', '2027-11-03', '2027-11-23']);   // 国民の祝日・振替休日（2027年まで）
const isWeekday = (ymd) => { const w = new Date(`${ymd}T12:00:00+09:00`).getUTCDay(); return w !== 0 && w !== 6 && !HOLIDAYS.has(ymd); };   // TOP_VENUES の上位6場（三国 福岡 大村 戸田 徳山 唐津）     // 割れていて5倍以上だが確率20%未満（買わない）
const WKEY = '単勝（記録のみ）';
const LIST = { trifecta: 'trifecta', trio: 'trio', exacta: 'exacta', quinella: 'quinella', quinella_place: 'wide', win: 'win', place: 'place' };

for (const ymd of dates) {
  const compact = ymd.replace(/-/g, '');
  // モデルがこの日を学習済み（月曜の学習し直しの後など）: 予想し直す成績は記録しない（ずるになる）。
  // 締切前に実際に決めた買い目（docs/live の picks）の成績は、その時のモデルで決めたものなので記録する
  const liveOnly = !!(model.trained_until && model.trained_until >= ymd);
  if (liveOnly) console.error(`${ymd}: モデルがこの日を学習済みなので、締切前に決めた買い目の記録だけ`);
  const stateFile = path.join(ROOT, 'docs', 'data', 'state', `${compact}.json`);
  const dayFile = path.join(ROOT, 'data', 'openapi', ymd.slice(0, 4), `${compact}.json.gz`);
  if (!fs.existsSync(stateFile) || !fs.existsSync(dayFile)) { console.error(`${ymd}: 近況か結果のデータがありません`); continue; }
  const st = JSON.parse(fs.readFileSync(stateFile, 'utf8'));
  const snap = new Snapshot(st.snapshot || st);
  const races = normalizeDay(JSON.parse(zlib.gunzipSync(fs.readFileSync(dayFile)).toString('utf8')));
  // その日に締切前に取ったオッズ（ページと同じように予想に混ぜる）
  const liveFile = path.join(ROOT, 'docs', 'live', `${compact}.json`);
  const live = fs.existsSync(liveFile) ? JSON.parse(fs.readFileSync(liveFile, 'utf8')) : null;
  const hybFile = path.join(ROOT, 'docs', 'live', 'hybrid', `${compact}.json`);
  const hyb = fs.existsSync(hybFile) ? JSON.parse(fs.readFileSync(hybFile, 'utf8')) : null;
  if (live && live.odds) for (const r of races) { const o = live.odds[`${r.jcd}-${r.rno}`]; if (o && o.t) r.odds = { t: o.t, e: o.e }; }
  const preds = {};   // その日のモデルで出した2連単の確率（オッズを混ぜる前）: 締切前オッズの動きの検証用（tools/odds_drift.py）
  const s = { date: ymd, model: model.version, races: 0, top1: 0, tri1: 0, tri1Ret: 0, tri5: 0, tri5Ret: 0, ex1: 0, ex1Ret: 0, withOdds: 0, rec: {} };
  for (const r of races) {
    if (!r.hasResult || r.preview === 'none') continue;
    const tp = r.payouts.trifecta || [];
    if (!tp.length) continue;
    const pay = (list, combo) => { const x = list.find((p) => p.combo === combo); return x ? x.amount : 0; };
    const refundsN = (r.refunds || []).map(Number);
    // 2連複（記録のみ・お金はかけない）: 締切約2〜3分前に実際に決めた買い目（docs/live の picks[].q）
    const lq = live && live.picks && live.picks[`${r.jcd}-${r.rno}`];
    if (lq && lq.q && lq.q.state) {
      const x = s.rec[QKEY] || (s.rec[QKEY] = { bets: 0, hits: 0, ret: 0, races: 0, hitOdds: [] });
      x.races++;
      const n = (lq.q.picks || []).length;
      for (const t of lq.q.picks || []) {
        x.bets++;
        if (t.combo.split('=').map(Number).some((b) => refundsN.includes(b))) { x.ret += 100; continue; }
        const a = pay(r.payouts.quinella || [], t.combo);
        if (a) { x.hits++; x.ret += a; x.hitOdds.push([a / 100, n]); }   // 当たった目の払戻倍率と、そのレースで買った点数（自分の賭け金でオッズが下がる分を後で差し引く用）
      }
    }
    // 拡連複（記録のみ）: 同じく実際に決めた買い目（docs/live の picks[].k）。当たりは1レースで複数ありうる
    if (lq && lq.k && lq.k.state) {
      const x = s.rec[KKEY] || (s.rec[KKEY] = { bets: 0, hits: 0, ret: 0, races: 0, hitOdds: [] });
      x.races++;
      const n = (lq.k.picks || []).length;
      for (const t of lq.k.picks || []) {
        x.bets++;
        if (t.combo.split('=').map(Number).some((b) => refundsN.includes(b))) { x.ret += 100; continue; }
        const a = pay(r.payouts.quinella_place || [], t.combo);
        if (a) { x.hits++; x.ret += a; x.hitOdds.push([a / 100, n]); }
      }
    }
    // 2連複「予想と人気が割れた時」（メイン）: docs/live の picks[].d。確率20%以上 → DKEY、20%未満 → DLKEY（記録のみ）
    if (lq && lq.d && lq.d.state && lq.d.top) {
      const d = lq.d;
      const split = d.state === 'buy' || d.why === 'lowp';
      const key = split ? (d.top.p >= SPLIT_MIN_P ? DKEY : DLKEY) : DKEY;
      const x = s.rec[key] || (s.rec[key] = { bets: 0, hits: 0, ret: 0, races: 0, hitOdds: [] });
      x.races++;
      if (split) {
        const c = d.top.combo;
        if (key === DKEY) {   // 1号艇を含むかで分けた記録も同じように付ける
          const has1 = c.split('=').includes('1');
          const subs = [has1 ? D1KEY : D0KEY, TOP_VENUES.includes(r.jcd) ? DVHKEY : DVLKEY];
          if (has1 && TOP_VENUES.includes(r.jcd)) subs.push(DV1KEY);
          if (has1 && TOP_VENUES.slice(0, 6).includes(r.jcd)) subs.push(DV6KEY);
          if (TOP_VENUES.slice(0, 6).includes(r.jcd)) subs.push(DV6AKEY);
          if (isWeekday(ymd)) subs.push(DWKEY);
          if (isWeekday(ymd) && has1 && d.top.odds < 7) subs.push(DGKEY);
          for (const sk of subs) {
            const y = s.rec[sk] || (s.rec[sk] = { bets: 0, hits: 0, ret: 0, races: 0, hitOdds: [], seq: [] });
            y.bets++;
            if (c.split('=').map(Number).some((b) => refundsN.includes(b))) { y.ret += 100; y.seq.push([r.closedAt || '', 1]); }
            else { const a = pay(r.payouts.quinella || [], c); if (a) { y.hits++; y.ret += a; y.hitOdds.push([a / 100, 1]); } y.seq.push([r.closedAt || '', a / 100]); }
          }
        }
        x.bets++;
        const seq = x.seq || (x.seq = []);   // 1点ごとの記録 [締切, 払戻の倍率（外れ0・返還1）]（1点ごとのグラフ用）
        if (c.split('=').map(Number).some((b) => refundsN.includes(b))) { x.ret += 100; seq.push([r.closedAt || '', 1]); }
        else {
          const a = pay(r.payouts.quinella || [], c);
          if (a) { x.hits++; x.ret += a; x.hitOdds.push([a / 100, 1]); }
          seq.push([r.closedAt || '', a / 100]);
        }
      }
    }
    // ハイブリッド（参考）: 本番が判定した瞬間のオッズで、別のモデルの買い目を当てはめたもの（tools/hybrid.py → docs/live/hybrid）
    for (const [hk, part] of [[HKEY, 'picks'], [HBKEY, 'base']]) {
      const hp = hyb && hyb[part] && hyb[part][`${r.jcd}-${r.rno}`];
      if (!hp || !hp.state || !hp.top) continue;
      const x = s.rec[hk] || (s.rec[hk] = { bets: 0, hits: 0, ret: 0, races: 0, hitOdds: [], seq: [] });
      x.races++;
      if (hp.state === 'buy') {
        const c = hp.top.combo;
        x.bets++;
        if (c.split('=').map(Number).some((b) => refundsN.includes(b))) { x.ret += 100; x.seq.push([r.closedAt || '', 1]); }
        else { const a = pay(r.payouts.quinella || [], c); if (a) { x.hits++; x.ret += a; x.hitOdds.push([a / 100, 1]); } x.seq.push([r.closedAt || '', a / 100]); }
      }
    }
    // 単勝（記録のみ）: docs/live の picks[].w
    if (lq && lq.w && lq.w.state) {
      const x = s.rec[WKEY] || (s.rec[WKEY] = { bets: 0, hits: 0, ret: 0, races: 0, hitOdds: [] });
      x.races++;
      for (const t of lq.w.picks || []) {
        x.bets++;
        if (refundsN.includes(Number(t.combo))) { x.ret += 100; continue; }
        const a = pay(r.payouts.win || [], t.combo);
        if (a) { x.hits++; x.ret += a; x.hitOdds.push([a / 100, 1]); }
      }
    }
    // 3連複（記録のみ）: 確率1番目の組で期待値1.2以上（docs/live の picks[].f）
    if (lq && lq.f && lq.f.state) {
      const x = s.rec[FKEY] || (s.rec[FKEY] = { bets: 0, hits: 0, ret: 0, races: 0, hitOdds: [] });
      x.races++;
      const n = (lq.f.picks || []).length;
      for (const t of lq.f.picks || []) {
        x.bets++;
        if (t.combo.split('=').map(Number).some((b) => refundsN.includes(b))) { x.ret += 100; continue; }
        const a = pay(r.payouts.trio || [], t.combo);
        if (a) { x.hits++; x.ret += a; x.hitOdds.push([a / 100, n]); }
      }
    }
    if (liveOnly) { s.races++; continue; }
    const pr = predictRace(r, model, snap);
    if (!pr) continue;
    s.races++;
    if (pr.base) {
      const ex = {}; const B = pr.boats;
      const perms = []; for (let a = 0; a < B.length; a++) for (let b = 0; b < B.length; b++) if (b !== a) for (let c = 0; c < B.length; c++) if (c !== a && c !== b) perms.push([a, b]);
      pr.base.forEach((p, k) => { const key = `${B[perms[k][0]].waku}-${B[perms[k][1]].waku}`; ex[key] = (ex[key] || 0) + p; });
      preds[`${r.jcd}-${r.rno}`] = Object.fromEntries(Object.entries(ex).map(([k, v]) => [k, +v.toPrecision(5)]));
    }
    const winner = r.boats.find((b) => b.place === 1);
    const best = pr.probs.win.indexOf(Math.max(...pr.probs.win));
    if (winner && pr.boats[best].waku === winner.waku) s.top1++;
    const t1 = pay(tp, pr.trifecta[0].combo);
    if (t1) { s.tri1++; s.tri1Ret += t1; }
    let hit5 = false;
    for (const t of pr.trifecta.slice(0, 5)) { const a = pay(tp, t.combo); if (a) { hit5 = true; s.tri5Ret += a; } }
    if (hit5) s.tri5++;
    const e1 = pay(r.payouts.exacta || [], pr.exacta[0].combo);
    if (e1) { s.ex1++; s.ex1Ret += e1; }
    if (pr.withOdds) s.withOdds++;
    // 期待値の買い方の成績（締切前に取ったオッズで選び、払戻で答え合わせ）
    for (const er of EV_RULES) {
      const res = evPicks(pr, r, er.rule, er.kind);
      if (!res) continue;
      const x = s.rec[er.title] || (s.rec[er.title] = { bets: 0, hits: 0, ret: 0, races: 0 });
      x.races++;
      for (const t of res.picks) {
        x.bets++;
        if (t.combo.split('-').map(Number).some((b) => refundsN.includes(b))) { x.ret += 100; continue; }
        const a = pay(r.payouts[er.kind] || [], t.combo);
        if (a) { x.hits++; x.ret += a; }
      }
    }
    // おすすめの買い方の成績
    for (const rc of (model.bet ? [] : recs)) {
      const list = pr[LIST[rc.bet]] || [];
      if (!list.length || list[0].p < (rc.rule.conf || 0)) continue;
      const x = s.rec[rc.title] || (s.rec[rc.title] = { bets: 0, hits: 0, ret: 0 });
      const paid = r.payouts[rc.bet] || [];
      const refunds = (r.refunds || []).map(Number);
      for (const t of list.slice(0, rc.rule.k)) {
        x.bets++;
        if (t.combo.split(/[-=]/).map(Number).some((b) => refunds.includes(b))) { x.ret += 100; continue; }
        const a = pay(paid, t.combo);
        if (a) { x.hits++; x.ret += a; }
      }
    }
  }
  if (!s.races) { console.error(`${ymd}: 対象レースなし`); continue; }
  if (liveOnly) {   // 前に記録した分（予想し直した成績）は残し、締切前に決めた買い目の記録だけ入れ替える
    const prev = report.days.find((d) => d.date === ymd);
    const merged = prev ? { ...prev, rec: { ...(prev.rec || {}), ...s.rec } } : { ...s, liveOnly: true };
    report.days = report.days.filter((d) => d.date !== ymd).concat([merged]).sort((a, b) => (a.date < b.date ? -1 : 1)).slice(-120);
    console.log(`${ymd}: 締切前に決めた買い目の記録 ${Object.entries(s.rec).map(([k, v]) => `${k} ${v.bets}点`).join(' / ')}`);
    continue;
  }
  const pdir = path.join(ROOT, 'data', 'preds', ymd.slice(0, 4));
  fs.mkdirSync(pdir, { recursive: true });
  fs.writeFileSync(path.join(pdir, `${compact}.json.gz`), zlib.gzipSync(JSON.stringify({ model: model.version, rule: model.bet ? model.bet.rule : null, exacta: preds })));
  report.days = report.days.filter((d) => d.date !== ymd).concat([s]).sort((a, b) => (a.date < b.date ? -1 : 1)).slice(-120);
  console.log(`${ymd}: ${s.races}レース 1着的中 ${(100 * s.top1 / s.races).toFixed(1)}% 3連単上位5点 的中 ${(100 * s.tri5 / s.races).toFixed(1)}% 回収 ${(s.tri5Ret / (s.races * 500) * 100).toFixed(0)}%`);
}
report.updated = new Date().toISOString();
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(report));
