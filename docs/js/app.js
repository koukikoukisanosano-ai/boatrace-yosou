// 予想ページ: データを読み込んで、スマホの中で予想を計算して表示する
// 古いファイルがスマホに残らないよう、ページと同じ版の印（?v=）を付けて読む
const { normalizeDay, prepareModel, predictRace, Snapshot, previewState, exactaMap, quinellaMap, oddsMap, evPicks, QUINELLA_RULE, WIDE_RULE, TRIO_RULE, WIN_RULE, SPLIT_MIN_ODDS, SPLIT_MIN_P, splitBuy, formation, FEATURE_INDEX, RANK_LABEL } = await import(`./core.js${new URL(import.meta.url).search}`);

const OPENAPI = 'https://boatraceopenapi.github.io/api/v1';
const REFRESH_MS = 60 * 1000;
const WIND = ['', '北', '北北東', '北東', '東北東', '東', '東南東', '南東', '南南東', '南', '南南西', '南西', '西南西', '西', '西北西', '北西', '北北西', '無風'];
const WEATHER = { 1: '晴', 2: '曇り', 3: '雨', 4: '雪', 5: '台風', 6: '霧' };
const MARKS = ['◎', '○', '▲', '△'];

const state = {
  date: jstToday(), model: null, snap: null, snapNote: '', races: [], preds: new Map(),
  openApiAt: null, liveAt: null, liveCount: 0, view: 'upcoming', venue: 0, open: new Set(),
  error: '', liveError: false, loading: false, loadedAt: null, report: null, snapExact: true, research: null, ev: null, exa: null, sim: null, fair: null, drift: null,
  mode: 'roi',
  simMode: loadPref('simMode', 'day') === 'bet' ? 'bet' : 'day',
  simKey: loadPref('simKey', ''),
  site: loadPref('site', 'split') === 'tri' ? 'tri' : 'split', forms: {}, formsDate: '',
  bank: +loadPref('bank2', '500000') || 500000,
};
function loadPref(k, d) { try { return localStorage.getItem(k) || d; } catch (e) { return d; } }
function savePref(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* 保存できなくても動く */ } }
// 予想の重み: 展示最重視（枠＋展示航走のモデルを強く混ぜる）/ 総合（的中率がいちばん高い混ぜ方）
// 予想の重み: 回収率重視（2連単の買い目を選ぶのと同じ予想）/ 展示最重視（枠＋展示航走のモデルを強く混ぜる）
// 1レースの購入額: 資金の1/200（過去の検証で一番大きかった連敗の落ち込み 約170点分に耐える額）を100円単位。上限なし
const MAX_STAKE = Infinity;
const stake = () => Math.min(MAX_STAKE, Math.max(100, Math.floor(state.bank / 200 / 100) * 100));   // 1レースの購入額
const perPoint = (n) => Math.max(100, Math.floor(stake() / n / 100) * 100);                          // 何点か買うときの1点の額
const buyText = (n) => (n > 1 ? `各${yen(perPoint(n))}×${n}点` : yen(stake()));
const yen = (v) => `${Math.round(v).toLocaleString()}円`;
const exhibitW = () => (state.mode === 'exhibit' ? (state.model && state.model.exhibit_w) || 0.85 : 0);

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function jstToday() { return new Date(Date.now() + 9 * 3600e3).toISOString().slice(0, 10); }
function addDays(ymd, n) { const d = new Date(`${ymd}T00:00:00Z`); d.setUTCDate(d.getUTCDate() + n); return d.toISOString().slice(0, 10); }
const compact = (ymd) => ymd.replace(/-/g, '');
// 締切時刻が分からないレース: 結果が出ていれば終わったもの（0:00 扱い）、まだなら最後に回す
function deadline(r) { return new Date(`${r.date}T${r.closedAt || (r.hasResult ? '00:00' : '23:59')}:00+09:00`); }
function minsLeft(r) { return (deadline(r) - Date.now()) / 60000; }
function hhmm(d) { if (!d) return '--:--'; const x = new Date(d.getTime() + 9 * 3600e3); return x.toISOString().slice(11, 16); }
const pct = (p, digits = 0) => (p * 100).toFixed(digits);

async function getJSON(url, cache = 'no-store') {
  const r = await fetch(url, { cache });
  if (!r.ok) { const e = new Error(`HTTP ${r.status}`); e.status = r.status; throw e; }
  const lm = r.headers.get('last-modified');
  return { json: await r.json(), lastModified: lm ? new Date(lm) : null };
}

// ------------------------------------------------------------------ 読み込み
async function loadModel() {
  if (state.model) return;
  const { json } = await getJSON('model/model.json', 'no-cache');
  state.model = prepareModel(json);
}

async function loadSnapshot(ymd) {
  try {
    const { json } = await getJSON(`data/state/${compact(ymd)}.json`, 'no-cache');
    state.snap = new Snapshot(json.snapshot || json);
    state.snapNote = '';
    state.snapExact = true;
  } catch (e) {
    state.snapExact = false;
    try {
      const { json } = await getJSON('data/state/latest.json', 'no-cache');
      state.snap = new Snapshot(json.snapshot || json);
      state.snapNote = json.date ? `選手の近況は ${json.date} 時点` : '';
    } catch (e2) {
      state.snap = new Snapshot(null);
      state.snapNote = '選手の近況データなし';
    }
  }
}

async function loadDay(ymd) {
  let res;
  try {
    res = await getJSON(`${OPENAPI}/${ymd.slice(0, 4)}/${compact(ymd)}.json?t=${Date.now()}`);
  } catch (e) {
    if (ymd === jstToday() && e.status === 404) res = await getJSON(`${OPENAPI}/today.json?t=${Date.now()}`);
    else throw e;
  }
  state.openApiAt = res.lastModified;
  await patchPrograms(ymd, res.json);
  return normalizeDay(res.json);
}

// 出走表の穴埋め: 公開データで途中から一部のレースの出走表（締切時刻・選手）が抜けることがあるため、
// 自動判定が残した控え（data/programs）で戻す
async function patchPrograms(ymd, j) {
  const st = (j && j.programs && j.programs.stadiums) || {};
  const ok = (rc) => rc.closed_at && Object.values(rc.racers || {}).length && Object.values(rc.racers || {}).every((x) => x.number);
  const bad = [];
  for (const [jcd, v] of Object.entries(st)) for (const [rno, rc] of Object.entries(v.races || {})) if (!ok(rc)) bad.push([`${+jcd}-${+rno}`, rc]);
  if (!bad.length) return;
  let prog = null;
  try { prog = (await getJSON(`data/programs/${compact(ymd)}.json?t=${Date.now()}`)).json; } catch (e) { return; }
  for (const [k, rc] of bad) if (prog[k]) Object.assign(rc, prog[k]);
}

async function loadLive(ymd) {
  try {
    const { json } = await getJSON(`live/${compact(ymd)}.json?t=${Date.now()}`);
    state.liveError = false;
    return json;
  } catch (e) {
    state.liveError = e.status !== 404;
    return null;
  }
}

// 締切時刻の穴埋め: 公開データで途中から締切時刻が抜ける（null になる）ことがあるため、
// 自動判定が覚えている時刻（docs/live の deadlines）→ この端末で前に見た時刻 の順で補う
function fillClosed(races, live) {
  const ck = `closed-${state.date}`;
  let seen = {};
  try { seen = JSON.parse(localStorage.getItem(ck) || '{}'); } catch (e) { seen = {}; }
  const dl = (live && live.deadlines) || {};
  let changed = false;
  for (const r of races) {
    const k = `${r.jcd}-${r.rno}`;
    if (r.closedAt) { if (seen[k] !== r.closedAt) { seen[k] = r.closedAt; changed = true; } continue; }
    r.closedAt = dl[k] || seen[k] || '';
  }
  if (changed) { try { localStorage.setItem(ck, JSON.stringify(seen)); } catch (e) { /* 保存できなくても表示はできる */ } }
  races.sort((a, b) => (deadline(a) - deadline(b)) || (a.jcd - b.jcd) || (a.rno - b.rno));   // 補った時刻で並べ直す
}

// 自前で取った直前情報（公式サイトから数分おき）で、公開データにまだ無い分を埋める
function mergeLive(races, live) {
  fillClosed(races, live);
  state.liveAt = live && live.updated ? new Date(live.updated) : null;
  state.liveCount = 0;
  if (!live) return;
  for (const r of races) {
    const o = live.odds && live.odds[`${r.jcd}-${r.rno}`];
    if (o && (o.t || o.e)) r.odds = { t: o.t || null, e: o.e || null, q: o.q || null, at: o.at ? new Date(o.at) : null, site: o.site || '', final: !!o.final };
    const f = fastCache.get(`${r.jcd}-${r.rno}`);
    if (f && (!r.odds || !r.odds.at || f.at > r.odds.at)) r.odds = f;
    const bp = (live.picks && live.picks[`${r.jcd}-${r.rno}`]) || botCache.get(`${r.jcd}-${r.rno}`);
    if (bp) r.botPick = bp;
  }
  if (!live.races) return;
  for (const r of races) {
    const L = live.races[`${r.jcd}-${r.rno}`];
    if (!L || r.preview === 'full') continue;
    for (const b of r.boats) {
      const x = L.boats && L.boats[b.waku];
      if (!x) continue;
      b.exCourse = x.course ?? null; b.exST = x.st ?? null; b.exTime = x.time ?? null; b.tilt = x.tilt ?? null;
      b.exWeight = x.weight ?? null; b.weightAdj = x.adj ?? null; b.propNew = x.prop ? 1 : 0; b.parts = x.parts || [];
    }
    for (const k of ['wind', 'windDir', 'wave', 'weather', 'airTemp', 'waterTemp']) if (L[k] !== undefined && L[k] !== null) r[k] = L[k];
    const before = r.preview;
    r.preview = previewState(r);
    if (r.preview !== before) { r.previewFrom = 'live'; r.previewAt = L.at ? new Date(L.at) : null; state.liveCount++; }
  }
}

async function refresh(full = false) {
  if (state.loading) return;
  state.loading = true;
  renderStatus();
  try {
    await loadModel();
    if (full || !state.snap) { await loadSnapshot(state.date); predKey.clear(); }
    if (full || !state.report) { try { state.report = (await getJSON('data/report.json', 'no-cache')).json; } catch (e) { state.report = null; } }
    if (!state.drift) { try { state.drift = (await getJSON('data/drift.json', 'no-cache')).json; } catch (e) { state.drift = null; } }
    if (!state.fair) { try { state.fair = (await getJSON('data/fair.json', 'no-cache')).json; } catch (e) { state.fair = null; } }
    if (!state.exa) { try { state.exa = (await getJSON('data/research_exacta.json', 'no-cache')).json; } catch (e) { state.exa = null; } }
    const [races, live] = await Promise.all([loadDay(state.date), loadLive(state.date)]);
    mergeLive(races, live);
    state.races = races;
    await predictAll();
    state.error = '';
    state.loadedAt = new Date();
  } catch (e) {
    console.error(e);
    state.error = e.status === 404 ? 'この日のデータはまだありません。' : '公開データを読み込めませんでした。1分ごとに自動で読み込み直します。';
  } finally {
    state.loading = false;
    render();
  }
}

// 予想の計算は重いので、入力（直前情報・オッズ・重み）が変わったレースだけ計算し直す
const predKey = new Map();
let predRun = 0;
async function predictAll() {
  const run = ++predRun;
  const keep = new Map();
  // 締切の近いレースから計算し、少しずつ画面を止めずに進める
  const order = state.races.slice().sort((a, b) => (a.hasResult - b.hasResult) || (deadline(a) - deadline(b)));
  let t = performance.now(); let shown = t;
  for (const r of order) {
    const key = JSON.stringify([state.mode, r.preview, r.odds ? r.odds.site || String(r.odds.at) : '', r.boats.map((b) => [b.exCourse, b.exST, b.exTime, b.tilt, b.weightAdj, b.propNew, (b.parts || []).length, b.place ?? null]), r.wind, r.wave, r.windDir]);
    if (predKey.get(r.id) === key && state.preds.has(r.id)) { keep.set(r.id, state.preds.get(r.id)); continue; }
    try { const p = predictRace(r, state.model, state.snap, { exhibitW: exhibitW() }); if (p) { keep.set(r.id, p); predKey.set(r.id, key); } } catch (e) { console.error(r.id, e); }
    if (performance.now() - t > 40) {
      // 計算の途中でも、できた分から表示する（締切の近いレースが先）
      if (performance.now() - shown > 700 && state.races.length) {
        state.preds = new Map([...state.preds, ...keep]);
        if (!state.loading || state.preds.size) render();
        shown = performance.now();
      }
      await new Promise((res) => setTimeout(res, 0));
      if (run !== predRun) return false;
      t = performance.now();
    }
  }
  if (run !== predRun) return false;
  state.preds = keep;
  return true;
}

// ------------------------------------------------------------------ 表示
function chip(w, cls = '') { return `<span class="chip w${w} ${cls}">${w}</span>`; }
function comboHtml(combo) {
  const parts = combo.split(/([-=])/);
  return `<span class="combo">${parts.map((x) => (x === '-' || x === '=' ? `<span class="sep">${x === '-' ? '–' : '='}</span>` : chip(+x))).join('')}</span>`;
}

function renderStatus() {
  const el = $('#status');
  const bits = [];
  if (state.loading) bits.push('<span><span class="spin"></span> 更新中</span>');
  if (state.openApiAt) bits.push(`<span>公開データ ${hhmm(state.openApiAt)}</span>`);
  if (state.liveAt) bits.push(`<span>直前情報の自動取得 ${hhmm(state.liveAt)}</span>`);
  else if (state.date === jstToday()) bits.push(`<span${state.liveError ? ' class="bad"' : ''}>直前情報の自動取得 ${state.liveError ? '読み込み失敗' : '未開始'}</span>`);
  if (state.snapNote) bits.push(`<span>${esc(state.snapNote)}</span>`);
  el.innerHTML = bits.join('') || '&nbsp;';
  const d = state.date;
  $('#dateLabel').textContent = `${+d.slice(5, 7)}/${+d.slice(8, 10)}${d === jstToday() ? ' 今日' : ''}`;
}

// 締切前: これから締切のレースと、締切から30分以内のレース（結果が出るまで見やすいように残す）
const KEEP_MIN = 30;
function filtered() {
  let rs = state.races.filter((r) => state.venue === 0 || r.jcd === state.venue);
  if (state.view === 'upcoming') rs = rs.filter((r) => minsLeft(r) > -KEEP_MIN);
  else rs = rs.filter((r) => minsLeft(r) <= -KEEP_MIN || (r.hasResult && minsLeft(r) <= 0)).reverse();
  // 絞った表示: 見送りのレースは隠す（「見送りも表示」で出す）
  const wbuy = (r) => r.botPick && r.botPick.w && r.botPick.w.state === 'buy';
  // 締切前のタブでは、見送りでも結果が出るまでは残す（締切2〜3分前の判定で消えると、レース中に予想を見られなくなるため）。開いているレースも残す
  if (SPLIT() && !state.showPass) rs = rs.filter((r) => state.open.has(r.id) || (state.view === 'upcoming' && !r.hasResult)
    || (!(r.botPick && r.botPick.d && !splitBuy(r.botPick.d)) && !(r.hasResult && !(r.botPick && r.botPick.d))));
  return rs;
}

function leftText(r) {
  if (r.hasResult) return '確定';
  const m = minsLeft(r);
  if (m <= 0) return '締切';
  const c = Math.ceil(m);   // 先に分へ丸めてから時間に分ける（「1時間60分」にならないように）
  if (c < 60) return `あと${c}分`;
  return `あと${Math.floor(c / 60)}時間${c % 60}分`;
}

function exactaResult(r) {
  const ex = r.payouts.exacta || [];
  return ex.length ? ex : null;
}
function topHit(r, pr) {
  const ex = (exactaResult(r) || []).map((x) => x.combo);
  const winner = r.boats.find((b) => b.place === 1);
  const best = pr.probs.win.indexOf(Math.max(...pr.probs.win));
  return { win: winner ? pr.boats[best].waku === winner.waku : null, ex1: ex.length ? ex.includes(pr.exacta[0].combo) : null };
}
function betResult(r, x) {
  if (x.state !== 'buy' || !r.hasResult) return null;
  const ex = exactaResult(r) || [];
  const h = x.picks.map((p) => ex.find((e) => e.combo === p.combo)).find(Boolean);
  return { hit: !!h, amount: h ? h.amount : 0, cost: x.picks.length * 100 };
}

function raceRow(r) {
  const pr = state.preds.get(r.id);
  const open = state.open.has(r.id);
  const left = leftText(r);
  const soon = !r.hasResult && minsLeft(r) > 0 && minsLeft(r) <= 10;
  let strip = '<span class="strip"></span>';
  let picks = '';
  if (pr) {
    const segs = pr.boats.map((b, i) => ({ w: b.waku, p: pr.probs.win[i] }));
    strip = `<span class="strip" aria-label="1着の確率">${segs.map((s) => `<span class="w${s.w}" style="width:${(s.p * 100).toFixed(2)}%">${s.p >= 0.16 ? `${s.w} ${pct(s.p)}%` : s.p >= 0.07 ? s.w : ''}</span>`).join('')}</span>`;
    const order = pr.boats.map((b, i) => [b.waku, pr.probs.win[i]]).sort((a, b) => b[1] - a[1]);
    const marks = order.slice(0, 4).map(([w], i) => `${MARKS[i]}${w}`).join(' ');
    const t = pr.exacta[0];
    const xb = exactaPicks(r, pr);
    const br = betResult(r, xb);
    const betTag = xb.state === 'buy' ? `<span class="bet buy">買い ${formation(xb.picks.map((p) => p.combo)).join(' ')} ${buyText(xb.picks.length)}</span>${br ? `<span class="hitmark ${br.hit ? 'yes' : 'no'}">${br.hit ? `的中 +${yen(br.amount * perPoint(xb.picks.length) / 100 - perPoint(xb.picks.length) * xb.picks.length)}` : '外れ'}</span>` : ''}`
      : xb.state === 'pass' ? '<span class="bet pass">見送り</span>' : '';
    const pv = r.preview === 'none' ? '<span class="pv none">展示前</span>' : '';
    picks = `<span class="picks"><span class="marks">${marks}</span><span>本命 <b class="num">${t.combo}</b> ${pct(t.p, 1)}%</span>${SHOW_EXACTA ? betTag : quinellaTag(r)}${pv}</span>`;
  } else {
    picks = '<span class="picks">予想できません</span>';
  }
  if (SPLIT()) picks = `<span class="picks">${splitTag(r)}</span>`;
  else picks = `<span class="picks">${triTag(r, pr)}</span>`;
  return `<article class="race${(SPLIT() ? splitBuy(r.botPick && r.botPick.d) : getForm(r.id).f.some((x) => x.length)) ? ' is-buy' : ''}${SPLIT() && r.botPick && r.botPick.d && !splitBuy(r.botPick.d) ? ' is-pass' : ''}" id="r-${r.id}">
    <button type="button" class="race-head" aria-expanded="${open}" data-id="${r.id}">
      <span class="rh-time"><span class="t">${r.closedAt || '--:--'}</span><span class="r">${r.rno}R</span></span>
      <span class="rh-name"><span class="v">${esc(r.venue)}</span><span class="sub">${esc(r.subtitle || '')}</span></span>
      <span class="rh-left${soon ? ' soon' : ''}" data-deadline="${r.id}">${left}</span>
      ${strip}
      ${picks}
    </button>
    ${open ? `<div class="race-body">${SPLIT() ? splitDetail(r, pr) : triDetail(r, pr)}</div>` : ''}
  </article>`;
}

function fx(pr, i, name) { const v = pr.X[i][FEATURE_INDEX[name]]; return Number.isFinite(v) ? v : null; }
const fmtST = (v) => (v === null || v === undefined ? '-' : v < 0 ? `F${Math.abs(v).toFixed(2).slice(1)}` : v.toFixed(2).slice(v < 1 ? 1 : 0));

function raceDetail(r, pr) {
  if (!pr) return '';
  const cond = [];
  if (r.weather) cond.push(`天候 <b>${WEATHER[r.weather] || '-'}</b>`);
  if (r.wind !== null && r.wind !== undefined) cond.push(`風 <b>${r.wind}m</b>${r.windDir && r.windDir !== 17 ? ` ${WIND[r.windDir]}` : ''}`);
  if (r.wave !== null && r.wave !== undefined) cond.push(`波 <b>${r.wave}cm</b>`);
  if (r.waterTemp) cond.push(`水温 ${r.waterTemp}℃`);
  cond.push(r.preview === 'none' ? '展示前' : '直前情報 反映済み');
  const boats = pr.boats;
  const rows = r.boats.map((b) => {
    const i = boats.findIndex((x) => x.waku === b.waku);
    if (i < 0) return `<div class="boat absent">${chip(b.waku)}<div><div class="bn">${esc(b.name)}<small>欠場</small></div></div><div></div></div>`;
    const exRank = fx(pr, i, 'exTimeRank');
    const stRank = fx(pr, i, 'exSTRank');
    const course = pr.course[i];
    const pre = [];
    if (r.preview !== 'none') {
      pre.push(`進入<span class="${course !== b.waku ? 'warn' : 'hl'}">${course}</span>`);
      pre.push(`展示ST <span class="${b.exST !== null && b.exST < 0 ? 'warn' : stRank === 1 ? 'hl' : ''}">${fmtST(b.exST)}</span>`);
      pre.push(`展示 <span class="${exRank === 1 ? 'hl' : ''}">${b.exTime !== null ? b.exTime.toFixed(2) : '-'}</span>${exRank ? `(${exRank}位)` : ''}`);
      if (b.tilt !== null && b.tilt !== undefined) pre.push(`チルト${b.tilt > 0 ? '+' : ''}${b.tilt}`);
      if (b.parts && b.parts.length) pre.push(`<span class="warn">部品交換 ${esc(b.parts.join('・'))}</span>`);
      if (b.propNew) pre.push('<span class="warn">新プロペラ</span>');
      if (pr.exhibit) {
        const ex = pr.exhibit[i]; const exMax = Math.max(...pr.exhibit);
        pre.push(`展示評価 <span class="${ex === exMax ? 'hl' : ''}">${pct(ex)}%</span>`);
      }
    }
    const f2 = (v) => (v === null || v === undefined ? '-' : v.toFixed(2));
    const stats = [`勝率 ${f2(b.natWin)}`, `当地 ${f2(b.locWin)}`, `モーター ${b.motor2 !== null ? b.motor2.toFixed(1) : '-'}%`, `平均ST ${fmtST(b.avgST)}`];
    if (b.F) stats.push(`<span class="warn">F${b.F}</span>`);
    const p1 = pr.probs.win[i], p2 = pr.probs.top2[i];
    const bar = (label, p) => `<div class="bar"><span>${label}</span><span class="track"><i style="width:${(p * 100).toFixed(1)}%"></i></span><span class="bv">${pct(p)}%</span></div>`;
    return `<div class="boat">${chip(b.waku)}
      <div><div class="bn">${esc(b.name)}<small>${RANK_LABEL[b.rank] || ''} ${b.age ?? ''}歳 ${esc(b.branch)}</small></div>
        ${pre.length ? `<div class="bx">${pre.map((x) => `<span class="nb">${x}</span>`).join(' ')}</div>` : ''}
        <div class="bx">${stats.map((x) => `<span class="nb">${x}</span>`).join(' ')}</div></div>
      <div class="bp"><div class="big">${pct(p1)}<small>%</small></div>
        <div class="bars">${bar('1着', p1)}${bar('2連', p2)}</div></div>
    </div>`;
  }).join('');

  // 2連単: 確率の高い順（オッズがあれば期待値）
  const paid = (exactaResult(r) || []).map((x) => x.combo);
  const om = r.odds && r.odds.e ? exactaMap(r.odds.e) : null;
  const bets = pr.exacta.slice(0, 10).map((t) => {
    const hit = paid.includes(t.combo);
    const o = om && om[t.combo];
    const right = o ? `<b>${o.toFixed(1)}</b>倍 期待値<b class="${o * t.p >= 1 ? 'good' : ''}">${(o * t.p).toFixed(2)}</b>` : `目安 <b>${(1 / t.p).toFixed(1)}</b>倍`;
    return `<div class="${hit ? 'hit' : ''}">${comboHtml(t.combo)}</div><div class="p ${hit ? 'hit' : ''}">${pct(t.p, 1)}%</div><div class="o ${hit ? 'hit' : ''}">${right}</div>`;
  }).join('');
  const oddsAt = om ? `オッズ ${r.odds.site ? esc(r.odds.site) : r.odds.at ? hhmm(r.odds.at) : ''}時点${r.odds.final ? '（締切1分前）' : ''}` : '目安＝つり合いの倍率';
  // 2連複: 確率の高い順（2連複のオッズがあれば期待値）
  const qpaid = ((r.payouts && r.payouts.quinella) || []).map((x) => x.combo);
  const qm = r.odds && r.odds.q ? quinellaMap(r.odds.q) : null;
  const qbets = (pr.quinella || []).slice(0, 8).map((t) => {
    const hit = qpaid.includes(t.combo);
    const o = qm && qm[t.combo];
    const right = o ? `<b>${o.toFixed(1)}</b>倍 期待値<b class="${o * t.p >= 1 ? 'good' : ''}">${(o * t.p).toFixed(2)}</b>` : `目安 <b>${(1 / t.p).toFixed(1)}</b>倍`;
    return `<div class="${hit ? 'hit' : ''}">${comboHtml(t.combo)}</div><div class="p ${hit ? 'hit' : ''}">${pct(t.p, 1)}%</div><div class="o ${hit ? 'hit' : ''}">${right}</div>`;
  }).join('');
  const qAt = qm ? oddsAt : '目安＝つり合いの倍率';

  let result = '';
  if (r.hasResult) {
    const order = r.boats.filter((b) => b.place).sort((a, b) => a.place - b.place).map((b) => b.waku);
    const pay = (exactaResult(r) || [])[0];
    result = `<h3>結果</h3><div class="result">${comboHtml(order.slice(0, 2).join('-'))}${pay ? `<span>2連単 <span class="pay">${pay.amount.toLocaleString()}</span>円</span>` : ''}</div>`;
  }

  return `<div class="cond">${cond.map((c) => `<span>${c}</span>`).join('')}</div>
    ${evHtml(r, pr)}
    ${qbets ? `<h3>2連複の確率<small>${qAt}</small></h3><div class="bets">${qbets}</div>` : ''}
    <h3>2連単の確率<small>${oddsAt}</small></h3>
    <div class="bets">${bets}</div>
    ${rows}
    ${tenkaiHtml(pr)}
    <h3>予想の根拠</h3>
    <ul class="reasons">${reasons(r, pr).map((x) => `<li>${x}</li>`).join('')}</ul>
    ${result}`;
}

// 展開: 誰が・どの決まり手で勝つか、その展開での2着
function tenkaiHtml(pr) {
  if (!pr.scenarios || !pr.scenarios.length) return '';
  const top = pr.scenarios.slice(0, 5);
  const max = top[0].p;
  const rows = top.map((s) => `<div class="sc">
      <div class="sc-h">${chip(s.waku)}<span class="sc-n">${s.course}コース <b>${esc(s.name)}</b></span><span class="sc-p num">${pct(s.p)}%</span></div>
      <div class="sc-bar"><i style="width:${(s.p / max * 100).toFixed(1)}%"></i></div>
      <div class="sc-f">2着 ${s.follow.map((f) => `${chip(f.waku)}<span class="p">${pct(f.p)}%</span>`).join('　')}</div>
    </div>`).join('');
  return `<h3>展開の予想</h3>${rows}`;
}

// 2連単の買い目: 学習で選んだ決め方（model.bet）で、締切前の2連単オッズから選ぶ。確率にオッズは混ぜない
const DEFAULT_BET = { t: 1.2, minp: 0.02, maxo: 60, k: 2, edge: 1, alpha: 1 };
function betRule() {
  const b = state.model && state.model.bet;
  return b ? { rule: { ...b.rule, alpha: 1 }, info: b } : { rule: DEFAULT_BET, info: null };
}
function exactaPicks(r, pr) {
  // 締切約2〜3分前に自動で決めた買い目（通知したもの）があれば、それに従う
  if (r.botPick && (r.botPick.state === 'buy' || r.botPick.state === 'pass')) return { state: r.botPick.state, picks: r.botPick.picks || [], top: [], bot: true };
  if (!pr || r.preview === 'none' || !pr.base) return { state: 'none' };
  if (!r.odds || !r.odds.e) return { state: 'wait' };
  const res = evPicks(pr, r, betRule().rule, 'exacta');
  if (!res) return { state: 'wait' };
  return { state: res.picks.length ? 'buy' : 'pass', ...res };
}
function ruleText(rule) {
  return `期待値${rule.t}以上${rule.minp ? `・確率${pct(rule.minp)}%以上` : ''}${rule.edge > 1 ? `・市場の${rule.edge}倍以上` : ''}・${rule.mino ? `${rule.mino}倍超〜` : ''}${rule.maxo}倍${rule.mino ? '' : '以下'}・${rule.k}点`;
}
function evHtml(r, pr) {
  if (r.preview === 'none' || !pr.base) return '';
  const { rule, info } = betRule();
  const F = state.fair && state.fair.total;
  const past = F ? `<small>公平な検証 回収${pct(F.roi)}%（±${pct(F.se)}）</small>` : info ? `<small>検証 回収${pct(info.hold.roi)}%</small>` : '';
  const x = exactaPicks(r, pr);
  let body;
  if (x.state === 'buy') {
    const combos = x.picks.map((p) => p.combo);
    const br = betResult(r, x);
    const hit = br ? `<span class="hitmark ${br.hit ? 'yes' : 'no'}">${br.hit ? `的中 払戻${yen(br.amount * perPoint(combos.length) / 100)}` : '外れ'}</span>` : '';
    body = `<div class="ev-sum"><b class="num big-bet">${formation(combos).join('　')}</b><b class="num big-bet">${buyText(combos.length)}</b>${x.picks.map((p) => `<span>${pct(p.p, 1)}%・${p.odds.toFixed(1)}倍・期待値 <b class="good">${p.ev.toFixed(2)}</b></span>`).join('')} ${hit}</div>`;
  } else if (x.state === 'pass') {
    body = '<div class="ev-sum"><b>見送り</b></div>';
  } else {
    const list = pr.exacta.filter((p) => p.p >= (rule.minp || 0)).slice(0, 3);
    body = `<div class="ev-sum">オッズ待ち　${list.map((p) => `${comboHtml(p.combo)} <b class="num">${Math.max(rule.t / p.p, (rule.mino || 0) + 0.1, 1).toFixed(1)}</b>倍以上で買い`).join('　')}</div>`;
  }
  if (!SHOW_EXACTA) return quinellaHtml(r);
  return `<div class="rec main-bet"><div class="rec-h"><b>2連単の買い目${x.bot ? '（約2〜3分前に決定・通知）' : ''}</b>${past}</div>${body}<div class="rule">${esc(ruleText(rule))}</div></div>${quinellaHtml(r)}`;
}
// 2連複「予想と人気が割れた時」: 一覧の札・詳細・当たり外れ
function splitResult(r) {
  const d = r.botPick && r.botPick.d;
  if (!splitBuy(d) || !r.hasResult) return null;
  const paid = (r.payouts && r.payouts.quinella) || [];
  const a = (paid.find((x) => x.combo === d.picks[0].combo) || {}).amount || 0;
  return { hit: a > 0, odds: a / 100 };
}
function splitTag(r) {
  const d = r.botPick && r.botPick.d;
  if (!d) return r.hasResult ? '<span class="bet pass">判定なし</span>' : minsLeft(r) > 3 ? '<span class="bet pass">締切約2分前に判定</span>' : '<span class="bet pass">判定中</span>';
  if (!splitBuy(d)) return `<span class="bet pass">見送り（${d.why === 'same' ? '予想と人気が同じ' : d.why === 'low' ? `${SPLIT_MIN_ODDS}倍未満` : d.why === 'no-odds' ? 'オッズなし' : `確率${pct(SPLIT_MIN_P)}%未満`}）</span>`;
  const t = d.picks[0], res = splitResult(r);
  const mark = res ? `<span class="hitmark ${res.hit ? 'yes' : 'no'}">${res.hit ? `的中 ${res.odds.toFixed(1)}倍 +${yen(res.odds * stake() - stake())}` : '外れ'}</span>` : '';
  return `<span class="bet buy">買い 2連複 <b class="num">${t.combo}</b> ${t.odds.toFixed(1)}倍 ${yen(stake())}</span>${mark}`;
}
function splitDetail(r, pr) {
  const d = r.botPick && r.botPick.d;
  let head = '<div class="note">締切の約2分前に、その時のオッズで判定して通知します。</div>';
  if (d) {
    const t = d.top, f = d.fav || {};
    const res = splitResult(r);
    const paid = (r.payouts && r.payouts.quinella) || [];
    const came = r.hasResult && paid.length ? `<div class="k">結果の2連複: <b class="num">${paid.map((x) => x.combo).join(' ')}</b> ${paid.map((x) => `${(x.amount / 100).toFixed(1)}倍`).join(' ')}</div>` : '';
    head = `<div class="rec main-bet"><div class="rec-h"><b>${splitBuy(d) ? '買い' : '見送り'}</b>${res ? `<span class="hitmark ${res.hit ? 'yes' : 'no'}">${res.hit ? '的中' : '外れ'}</span>` : ''}</div>
    <div class="ev-sum"><span>予想の1番 <b class="num">${t.combo}</b> 確率${pct(t.p, 1)}%・${t.odds ? t.odds.toFixed(1) : '-'}倍</span><span>人気の1番 <b class="num">${f.combo || '-'}</b> ${f.odds ? f.odds.toFixed(1) : '-'}倍</span></div>
    ${came}<div class="rule">予想の1番と人気の1番が違い、予想の1番が${SPLIT_MIN_ODDS}倍以上・確率${pct(SPLIT_MIN_P)}%以上なら1点買い（締切約2分前のオッズで判定）</div></div>`;
  }
  if (!pr) return head;
  // どの艇が来やすいか: 1着と2着以内（2連複に効くのは2着以内）の確率
  const bar = (label, p) => `<div class="bar"><span>${label}</span><span class="track"><i style="width:${(p * 100).toFixed(1)}%"></i></span><span class="bv">${pct(p)}%</span></div>`;
  const boats = r.boats.map((b) => {
    const i = pr.boats.findIndex((x) => x.waku === b.waku);
    if (i < 0) return `<div class="fboat absent">${chip(b.waku)}<div class="fn">${esc(b.name)} <small>欠場</small></div></div>`;
    const p1 = pr.probs.win[i], p2 = pr.probs.top2[i];
    const fb = (label, p, cls) => `<div class="fbar ${cls}"><span>${label}</span><span class="track"><i class="w${b.waku}" style="width:${(p * 100).toFixed(1)}%"></i></span><b>${pct(p)}%</b></div>`;
    return `<div class="fboat">${chip(b.waku)}<div><div class="fn">${esc(b.name)} <small>${RANK_LABEL[b.rank] || ''}</small></div>${fb('2着内', p2, 'main')}${fb('1着', p1, 'sub')}</div></div>`;
  }).join('');
  // どの2連複が来ると見ているか: 予想の確率・今のオッズ・期待値（＝確率×オッズ。1を超えるとオッズが予想より甘い）
  const qm = r.odds && r.odds.q ? quinellaMap(r.odds.q) : null;
  const qpaid = ((r.payouts && r.payouts.quinella) || []).map((x) => x.combo);
  const favc = d && d.fav ? d.fav.combo : (qm ? Object.entries(qm).filter(([, o]) => o > 0).sort((a, b) => a[1] - b[1])[0]?.[0] : null);
  const pick = splitBuy(d) ? d.picks[0].combo : null;
  const qrows = (pr.quinella || []).slice(0, 10).map((t) => {
    const o = qm && qm[t.combo];
    const ev = o ? o * t.p : null;
    const tags = `${t.combo === pick ? '<span class="tag buy">買い目</span>' : ''}${t.combo === favc ? '<span class="tag">人気1番</span>' : ''}`;
    const hit = qpaid.includes(t.combo);
    return `<div class="${hit ? 'hit' : ''}">${comboHtml(t.combo)}${tags}</div><div class="p ${hit ? 'hit' : ''}">${pct(t.p, 1)}%</div>
      <div class="o ${hit ? 'hit' : ''}">${o ? `<b>${o.toFixed(1)}</b>倍 期待値<b class="${ev >= 1 ? 'good' : ''}">${ev.toFixed(2)}</b>` : `目安 <b>${(1 / t.p).toFixed(1)}</b>倍`}</div>`;
  }).join('');
  const at = qm ? `オッズ ${r.odds.at ? hhmm(r.odds.at) : ''}時点` : 'オッズ取得前（目安＝つり合いの倍率）';
  return `${head}
    <h3>来やすい艇<small>2連複に効くのは「2着内」</small></h3><div class="fboats">${boats}</div>
    <h3>2連複の予想と期待値<small>${at}・期待値＝確率×オッズ</small></h3><div class="bets">${qrows}</div>`;
}
// 単勝（記録のみ）: 一覧の札と詳細
function winResult(r) {
  const w = r.botPick && r.botPick.w;
  if (!w || w.state !== 'buy' || !r.hasResult) return null;
  const paid = (r.payouts && r.payouts.win) || [];
  const a = w.picks.map((p) => (paid.find((x) => x.combo === p.combo) || {}).amount || 0).reduce((x, y) => x + y, 0);
  return { hit: a > 0, odds: a / 100 };
}
function winTag(r) {
  const w = r.botPick && r.botPick.w;
  if (!w || w.state !== 'buy') return '';
  const res = winResult(r);
  return `<span class="bet">単勝 <b class="num">${w.picks.map((p) => p.combo).join(' ')}</b> ${w.picks.map((p) => `${p.odds.toFixed(1)}倍`).join(' ')}（記録）</span>${res ? `<span class="hitmark ${res.hit ? 'yes' : 'no'}">${res.hit ? `的中 ${res.odds.toFixed(1)}倍` : '外れ'}</span>` : ''}`;
}
function winDetail(r) {
  const w = r.botPick && r.botPick.w;
  if (!w) return '';
  const body = w.state === 'buy' ? w.picks.map((p) => `<span>単勝 <b class="num">${p.combo}</b> 確率${pct(p.p, 1)}%・${p.odds.toFixed(1)}倍・期待値${p.ev.toFixed(2)}</span>`).join('') : '<b>見送り</b>';
  return `<div class="rec"><div class="rec-h"><b>単勝（記録のみ・1点200円）</b></div><div class="ev-sum">${body}</div><div class="rule">期待値2以上・5倍以上10倍未満</div></div>`;
}

function splitScore(rs) {
  let bets = 0, hits = 0, ret = 0, n = 0;
  for (const r of rs) {
    const d = r.botPick && r.botPick.d;
    if (!d || !r.hasResult) continue;
    n++;
    const x = splitResult(r);
    if (x) { bets++; hits += x.hit ? 1 : 0; ret += x.odds; }
  }
  if (!n) return '';
  return `<section class="score"><h2>今日の答え合わせ（判定${n}レース）</h2><div class="grid">
    <div><div class="k">買い</div><div class="v">${bets}<small>点</small></div></div>
    <div><div class="k">的中</div><div class="v">${hits}<small>本</small></div><div class="k">${bets ? `${pct(hits / bets)}%` : ''}</div></div>
    <div><div class="k">回収率（1点${yen(stake())}）</div><div class="v">${bets ? pct(ret / bets) : '-'}<small>%</small></div><div class="k">${bets ? `${ret * stake() - bets * stake() >= 0 ? '+' : ''}${yen(ret * stake() - bets * stake())}` : ''}</div></div>
  </div></section>`;
}

// ------------------------------------------------------------------ 3連単: フォーメーションを自分で選んで、的中率を見る
// 選んだフォーメーションは日付ごとにこの端末に保存（{f: [[1着の艇],[2着],[3着]], at: 最後に変えた時刻}）
function forms() {
  if (state.formsDate !== state.date) {
    try { state.forms = JSON.parse(localStorage.getItem(`forms-${state.date}`) || '{}'); } catch (e) { state.forms = {}; }
    state.formsDate = state.date;
  }
  return state.forms;
}
function getForm(id) { const x = forms()[id]; return x && Array.isArray(x.f) && x.f.length === 3 ? x : { f: [[], [], []], at: 0 }; }
function setForm(id, f, r) {
  const all = forms();
  const sorted = f.map((s) => [...new Set(s)].sort((a, b) => a - b));
  if (sorted.every((s) => !s.length)) delete all[id];
  else all[id] = { f: sorted, at: Date.now(), late: !!(r && (r.hasResult || minsLeft(r) <= 0)) };
  try { localStorage.setItem(`forms-${state.date}`, JSON.stringify(all)); } catch (e) { /* 保存できなくても表示はできる */ }
}
// フォーメーションに含まれる3連単（同じ艇が重なる組み合わせは除く）
function formCombos(f) {
  const out = [];
  for (const a of f[0]) for (const b of f[1]) if (b !== a) for (const c of f[2]) if (c !== a && c !== b) out.push(`${a}-${b}-${c}`);
  return out;
}
const formText = (f) => f.map((s) => s.join('')).join('-');
const triMemo = new WeakMap();
function triProb(pr) {   // {'1-2-3': 確率}
  if (!triMemo.has(pr)) triMemo.set(pr, { map: Object.fromEntries(pr.trifecta.map((t) => [t.combo, t.p])) });
  return triMemo.get(pr);
}
function formStats(r, pr, f) {
  const combos = formCombos(f);
  const pm = triProb(pr).map;
  const om = r.odds && r.odds.t ? oddsMap(r.odds.t) : null;
  let p = 0, er = 0, inv = 0, k = 0, gami = 0, lo = Infinity, hi = 0;
  for (const c of combos) {
    const q = pm[c] || 0; p += q;
    const o = om && om[c];
    if (o > 0) { er += q * o; inv += 1 / o; k++; lo = Math.min(lo, o); hi = Math.max(hi, o); if (o < combos.length) gami++; }
  }
  const odds = om && k && k === combos.length ? { ret: er / combos.length, syn: 1 / inv, lo, hi, gami } : null;
  return { combos, n: combos.length, p, odds };
}
// おまかせ: 点数が max 点以内で、的中率（予想の確率の合計）がいちばん高いフォーメーションを全部試して探す
const AUTO_N = [1, 3, 6, 10, 16, 24];
function autoForms(pr) {
  const memo = triProb(pr);
  if (memo.auto) return memo.auto;
  const W = pr.boats.map((b) => b.waku); const n = W.length;
  const at = new Map(W.map((w, i) => [w, i]));
  const T = new Float64Array(n * n * n);
  for (const t of pr.trifecta) { const [a, b, c] = t.combo.split('-').map((x) => at.get(+x)); T[(a * n + b) * n + c] = t.p; }
  const M = 1 << n;
  const best = AUTO_N.map(() => null);
  const sc = new Float64Array(n), cc = new Int32Array(n);
  const S3 = new Float64Array(M), K3 = new Int32Array(M);
  const low = new Int32Array(M); for (let m = 1; m < M; m++) low[m] = 31 - Math.clz32(m & -m);
  for (let m1 = 1; m1 < M; m1++) for (let m2 = 1; m2 < M; m2++) {
    sc.fill(0); cc.fill(0);
    for (let a = 0; a < n; a++) if (m1 >> a & 1) for (let b = 0; b < n; b++) if (b !== a && (m2 >> b & 1)) for (let c = 0; c < n; c++) if (c !== a && c !== b) { sc[c] += T[(a * n + b) * n + c]; cc[c]++; }
    for (let m3 = 1; m3 < M; m3++) {   // 3着の組の合計は、1艇少ない組の合計に1艇足して作る
      const c = low[m3], rest = m3 & (m3 - 1);
      const s = (S3[m3] = S3[rest] + sc[c]), k = (K3[m3] = K3[rest] + cc[c]);
      if (!k) continue;
      for (let j = 0; j < AUTO_N.length; j++) {
        if (k > AUTO_N[j]) continue;
        const B = best[j];
        if (!B || s > B.p + 1e-9 || (Math.abs(s - B.p) <= 1e-9 && k < B.n)) best[j] = { p: s, n: k, m: [m1, m2, m3] };
      }
    }
  }
  const toF = (m) => m.map((x) => W.filter((_, i) => x >> i & 1));
  memo.auto = best.map((B, j) => (B ? { max: AUTO_N[j], p: B.p, n: B.n, f: toF(B.m) } : null)).filter(Boolean);
  return memo.auto;
}
function triResult(r) { const t = ((r.payouts && r.payouts.trifecta) || [])[0]; return r.hasResult && t ? { combo: t.combo, odds: t.amount / 100 } : null; }
function triTag(r, pr) {
  if (!pr) return '予想できません';
  const res = triResult(r);
  const F = getForm(r.id);
  const pv = r.preview === 'none' ? '<span class="pv none">展示前</span>' : '';
  if (F.f.some((x) => x.length)) {
    const st = formStats(r, pr, F.f);
    const hit = res && st.combos.includes(res.combo);
    const per = perPoint(Math.max(st.n, 1));
    const mark = res ? `<span class="hitmark ${hit ? 'yes' : 'no'}">${hit ? `的中 ${res.odds.toFixed(1)}倍 ${res.odds * per - per * st.n >= 0 ? '+' : ''}${yen(res.odds * per - per * st.n)}` : `外れ（${res.combo}）`}</span>` : '';
    return `<span class="bet buy">3連単 <b class="num">${formText(F.f)}</b> ${st.n}点 的中率${pct(st.p)}%</span>${mark}${pv}`;
  }
  const t = pr.trifecta[0];
  const b6 = autoForms(pr).find((x) => x.max === 6);
  const mark = res ? `<span class="hitmark ${res.combo === t.combo ? 'yes' : 'no'}">結果 ${res.combo} ${res.odds.toFixed(1)}倍</span>` : '';
  return `<span>本命 <b class="num">${t.combo}</b> ${pct(t.p, 1)}%</span>${b6 ? `<span>6点なら ${pct(b6.p)}%</span>` : ''}${mark}${pv}`;
}
function triDetail(r, pr) {
  if (!pr) return '<div class="note">このレースは予想できません。</div>';
  const res = triResult(r);
  const F = getForm(r.id); const f = F.f;
  const idx = new Map(pr.boats.map((b, i) => [b.waku, i]));
  // 来やすい艇: 1着・2着内・3着内
  const boats = r.boats.map((b) => {
    const i = idx.get(b.waku);
    if (i === undefined) return `<div class="fboat absent">${chip(b.waku)}<div class="fn">${esc(b.name)} <small>欠場</small></div></div>`;
    const fb = (label, p, cls) => `<div class="fbar ${cls}"><span>${label}</span><span class="track"><i class="w${b.waku}" style="width:${(p * 100).toFixed(1)}%"></i></span><b>${pct(p)}%</b></div>`;
    return `<div class="fboat">${chip(b.waku)}<div><div class="fn">${esc(b.name)} <small>${RANK_LABEL[b.rank] || ''}</small></div>${fb('1着', pr.probs.win[i], 'main')}${fb('2着内', pr.probs.top2[i], 'main')}${fb('3着内', pr.probs.top3[i], 'main')}</div></div>`;
  }).join('');
  // フォーメーション: 着ごとの確率（ちょうどその着になる確率）の表。押して選ぶ
  const exact = (i, pos) => (pos === 0 ? pr.probs.win[i] : pos === 1 ? pr.probs.top2[i] - pr.probs.win[i] : pr.probs.top3[i] - pr.probs.top2[i]);
  const place = res ? Object.fromEntries(r.boats.filter((b) => b.place).map((b) => [b.waku, b.place])) : {};
  const grid = pr.boats.map((b, i) => `<div class="fg-b">${chip(b.waku)}</div>${[0, 1, 2].map((pos) => {
    const p = exact(i, pos), on = f[pos].includes(b.waku);
    return `<button type="button" class="fg-c${on ? ' on' : ''}${place[b.waku] === pos + 1 ? ' came' : ''}" data-fcell="${pos},${b.waku}" aria-pressed="${on}" style="--a:${Math.min(1, p / 0.6).toFixed(2)}"><span>${pct(p)}%</span></button>`;
  }).join('')}`).join('');
  const st = formStats(r, pr, f);
  const per = perPoint(Math.max(st.n, 1));
  const hit = res && st.combos.includes(res.combo);
  let sum = '<div class="fs-empty">表のマスを押して、1着・2着・3着に入れる艇を選んでください。下の「おまかせ」でも選べます。</div>';
  if (f.some((x) => x.length)) {
    const O = st.odds;
    sum = `<div class="fs-main"><span class="fs-f num">${formText(f.map((x) => (x.length ? x : ['?'])))}</span><span><b class="num">${st.n}</b>点</span><span>的中率 <b class="num big">${pct(st.p, 1)}</b>%</span></div>
      ${st.n ? `<div class="fs-sub"><span>1点${yen(per)}・計${yen(per * st.n)}</span>${O ? `<span>合成オッズ <b class="num">${O.syn.toFixed(1)}</b>倍</span><span>当たれば <b class="num">${O.lo.toFixed(1)}〜${O.hi.toFixed(1)}</b>倍</span><span>回収率の目安 <b class="num ${O.ret >= 1 ? 'good' : ''}">${pct(O.ret)}</b>%</span>${O.gami ? `<span class="warn">${O.gami}点はトリガミ</span>` : ''}` : '<span>オッズは締切約2〜3分前から</span>'}</div>` : '<div class="fs-sub">まだ1点もできていません（同じ艇は2つの着に入れません）</div>'}
      ${res ? `<div class="fs-sub"><span class="hitmark ${hit ? 'yes' : 'no'}">${hit ? `的中 ${res.odds.toFixed(1)}倍` : '外れ'}</span>${F.late ? '<span>締切後に選んだので成績には数えません</span>' : ''}</div>` : ''}`;
  }
  const auto = autoForms(pr).map((a) => `<button type="button" class="fp${formText(a.f) === formText(f) ? ' on' : ''}" data-fpreset="${a.max}"><b class="num">${a.n}点</b> ${pct(a.p)}%<small>${formText(a.f)}</small></button>`).join('');
  // 3連単の上位: 確率・オッズ・期待値
  const om = r.odds && r.odds.t ? oddsMap(r.odds.t) : null;
  const inForm = new Set(st.combos);
  const rows = pr.trifecta.slice(0, 15).map((t) => {
    const o = om && om[t.combo]; const ev = o ? o * t.p : null; const h = res && res.combo === t.combo;
    return `<div class="${h ? 'hit' : ''}">${comboHtml(t.combo)}${inForm.has(t.combo) ? '<span class="tag buy">選択中</span>' : ''}</div><div class="p ${h ? 'hit' : ''}">${pct(t.p, 1)}%</div>
      <div class="o ${h ? 'hit' : ''}">${o ? `<b>${o.toFixed(1)}</b>倍 期待値<b class="${ev >= 1 ? 'good' : ''}">${ev.toFixed(2)}</b>` : `目安 <b>${(1 / t.p).toFixed(1)}</b>倍`}</div>`;
  }).join('');
  const cum = pr.trifecta.slice(0, 15).reduce((a, t) => a + t.p, 0);
  const came = res ? `<div class="note">結果 3連単 <b class="num">${res.combo}</b> ${res.odds.toFixed(1)}倍（予想では${(pr.trifecta.findIndex((t) => t.combo === res.combo) + 1) || '-'}番目・${pct(triProb(pr).map[res.combo] || 0, 1)}%）</div>` : '';
  return `${came}
    <h3>来やすい艇<small>1着・2着以内・3着以内に入る確率</small></h3><div class="fboats">${boats}</div>
    <h3>フォーメーション<small>マスは「ちょうどその着になる確率」。押して選ぶ</small></h3>
    <div class="fgrid"><div></div><div class="fg-h">1着</div><div class="fg-h">2着</div><div class="fg-h">3着</div>${grid}</div>
    <div class="fsum">${sum}</div>
    <div class="fpre"><span class="k">おまかせ（その点数以内で的中率がいちばん高い形）</span><div class="fps">${auto}<button type="button" class="fp" data-fpreset="clear">クリア</button></div></div>
    <h3>3連単の予想<small>${om ? `オッズ ${r.odds.at ? hhmm(r.odds.at) : ''}時点` : 'オッズ取得前（目安＝つり合いの倍率）'}・上位15点で${pct(cum)}%</small></h3><div class="bets">${rows}</div>`;
}
// 答え合わせ: 締切前に選んだフォーメーションだけで
function triScore(rs) {
  let n = 0, pts = 0, hits = 0, cost = 0, ret = 0, expHits = 0, late = 0, top1 = 0, all = 0;
  for (const r of rs) {
    const pr = state.preds.get(r.id); const res = triResult(r);
    if (!pr || !res) continue;
    all++; if (pr.trifecta[0].combo === res.combo) top1++;
    const F = getForm(r.id);
    if (!F.f.some((x) => x.length)) continue;
    if (F.late) { late++; continue; }
    const st = formStats(r, pr, F.f);
    if (!st.n) continue;
    const per = perPoint(st.n);
    n++; pts += st.n; cost += per * st.n; expHits += st.p;
    if (st.combos.includes(res.combo)) { hits++; ret += res.odds * per; }
  }
  if (!all) return '';
  const body = n ? `<div class="grid">
      <div><div class="k">買ったレース</div><div class="v">${n}<small>R ${pts}点</small></div></div>
      <div><div class="k">的中（表示の的中率から見込み${expHits.toFixed(1)}本）</div><div class="v">${hits}<small>本</small></div><div class="k">${pct(hits / n)}%</div></div>
      <div><div class="k">回収率</div><div class="v">${pct(ret / cost)}<small>%</small></div><div class="k">${ret - cost >= 0 ? '+' : ''}${yen(ret - cost)}</div></div></div>`
    : '<div class="k">締切前にフォーメーションを選んだレースはまだありません。</div>';
  return `<section class="score"><h2>今日の3連単（自分で選んだフォーメーション）</h2>${body}
    <div class="k" style="margin-top:6px">予想の本命（確率1番の1点）は ${all}レース中 ${top1}本的中${late ? `。締切後に選んだ${late}レースは数えていません` : ''}</div></section>`;
}

// 一覧の札: 2連複の買い目（自動で決めたもの）と当たり外れ
function quinellaTag(r) {
  const q = r.botPick && r.botPick.q;
  if (!q || !q.state) return '';
  if (q.state !== 'buy') return '<span class="bet pass">見送り</span>';
  const paid = (r.payouts && r.payouts.quinella) || [];
  const hit = r.hasResult ? q.picks.map((p) => (paid.find((x) => x.combo === p.combo) || {}).amount || 0).reduce((a, b) => a + b, 0) : null;
  return `<span class="bet buy">2連複 ${q.picks.map((p) => p.combo).join(' ')}</span>${hit === null ? '' : `<span class="hitmark ${hit ? 'yes' : 'no'}">${hit ? `的中 ${(hit / 100).toFixed(1)}倍` : '外れ'}</span>`}`;
}

// 2連複（記録のみ・お金はかけない）: 締切約2〜3分前に自動で決めた買い目
function quinellaHtml(r) {
  const q = r.botPick && r.botPick.q;
  if (!q || !q.state) return '';
  let body = '<b>見送り</b>';
  if (q.state === 'buy') {
    const paid = (r.payouts && r.payouts.quinella) || [];
    const hit = r.hasResult ? q.picks.map((p) => (paid.find((x) => x.combo === p.combo) || {}).amount || 0).reduce((a, b) => a + b, 0) : null;
    const mark = hit === null ? '' : `<span class="hitmark ${hit ? 'yes' : 'no'}">${hit ? `的中 ${(hit / 100).toFixed(1)}倍` : '外れ'}</span>`;
    body = `<b class="num">${q.picks.map((p) => p.combo).join('　')}</b>${q.picks.map((p) => `<span>${pct(p.p, 1)}%・${p.odds.toFixed(1)}倍・期待値 ${p.ev.toFixed(2)}</span>`).join('')} ${mark}`;
  }
  return `<div class="rec main-bet"><div class="rec-h"><b>2連複の買い目（約2〜3分前に決定・通知／記録のみ）</b></div><div class="ev-sum">${body}</div><div class="rule">${esc(ruleText(QUINELLA_RULE))}</div></div>${wideHtml(r)}`;
}
// 拡連複（記録のみ・通知なし）: 同じ時に決めた買い目。オッズは幅の下限で見る
function wideHtml(r) {
  const q = r.botPick && r.botPick.k;
  if (!q || !q.state) return '';
  let body = '<b>見送り</b>';
  if (q.state === 'buy') {
    const paid = (r.payouts && r.payouts.quinella_place) || [];
    const hit = r.hasResult ? q.picks.map((p) => (paid.find((x) => x.combo === p.combo) || {}).amount || 0).reduce((a, b) => a + b, 0) : null;
    const mark = hit === null ? '' : `<span class="hitmark ${hit ? 'yes' : 'no'}">${hit ? `的中 計${(hit / 100).toFixed(1)}倍` : '外れ'}</span>`;
    body = `<b class="num">${q.picks.map((p) => p.combo).join('　')}</b>${q.picks.map((p) => `<span>${pct(p.p, 1)}%・${p.odds.toFixed(1)}倍〜・期待値 ${p.ev.toFixed(2)}</span>`).join('')} ${mark}`;
  }
  return `<div class="rec"><div class="rec-h"><b>拡連複の買い目（記録のみ・通知なし）</b></div><div class="ev-sum">${body}</div><div class="rule">${esc(ruleText(WIDE_RULE))}</div></div>${trioHtml(r)}`;
}
// 3連複（記録のみ・通知なし）: 確率が一番高い組で、期待値1.2以上なら買い
function trioHtml(r) {
  const q = r.botPick && r.botPick.f;
  if (!q || !q.state) return '';
  let body = '<b>見送り</b>';
  if (q.state === 'buy') {
    const paid = (r.payouts && r.payouts.trio) || [];
    const hit = r.hasResult ? q.picks.map((p) => (paid.find((x) => x.combo === p.combo) || {}).amount || 0).reduce((a, b) => a + b, 0) : null;
    const mark = hit === null ? '' : `<span class="hitmark ${hit ? 'yes' : 'no'}">${hit ? `的中 ${(hit / 100).toFixed(1)}倍` : '外れ'}</span>`;
    body = `<b class="num">${q.picks.map((p) => p.combo).join('　')}</b>${q.picks.map((p) => `<span>${pct(p.p, 1)}%・${p.odds.toFixed(1)}倍・期待値 ${p.ev.toFixed(2)}</span>`).join('')} ${mark}`;
  }
  return `<div class="rec"><div class="rec-h"><b>3連複の買い目（記録のみ・通知なし）</b></div><div class="ev-sum">${body}</div><div class="rule">確率が一番高い組で、期待値1.2以上なら買い（10倍以下も含む）</div></div>`;
}

// 根拠: 特徴量の値から、目立つ点を文章にする
function reasons(r, pr) {
  const out = [];
  const B = pr.boats;
  const idx = B.map((_, i) => i).sort((a, b) => pr.probs.win[b] - pr.probs.win[a]);
  const name = (i) => `${chip(B[i].waku)} ${esc((B[i].name || '').split(/\s/)[0])}`;
  const c1 = pr.course.indexOf(1);
  if (r.preview !== 'none') {
    const moved = B.map((b, i) => [b, pr.course[i]]).filter(([b, c]) => c !== b.waku);
    if (moved.length) out.push(`進入が枠と違う: ${moved.map(([b, c]) => `${chip(b.waku)}→${c}コース`).join('　')}`);
    const exBest = B.findIndex((_, i) => fx(pr, i, 'exTimeRank') === 1);
    if (exBest >= 0) out.push(`展示タイム1位 ${name(exBest)}（${B[exBest].exTime?.toFixed(2)}）`);
    const stBest = B.findIndex((_, i) => fx(pr, i, 'exSTRank') === 1);
    if (stBest >= 0) out.push(`スタート展示で一番早い ${name(stBest)}（${fmtST(B[stBest].exST)}）`);
    const flying = B.filter((b) => b.exST !== null && b.exST < 0);
    if (flying.length) out.push(`スタート展示でフライング: ${flying.map((b) => chip(b.waku)).join(' ')}`);
  }
  if (c1 >= 0) {
    const vc = fx(pr, c1, 'vcWin'); const own = fx(pr, c1, 'pCourseWin');
    if (vc !== null) out.push(`${esc(r.venue)}の1コース1着率 ${pct(vc)}%${own !== null ? `／${name(c1)}の1コース1着率 ${pct(own)}%` : ''}`);
  }
  const top = idx[0];
  const nw = fx(pr, top, 'natWinRank'); const mr = fx(pr, top, 'motor2Rank'); const sa = fx(pr, top, 'pSetsuAvg');
  const good = [];
  if (nw === 1) good.push('勝率がレース内1位');
  if (mr === 1) good.push('モーター2連率がレース内1位');
  if (sa !== null && fx(pr, top, 'pSetsuN') >= 2 && sa <= 2.5) good.push(`今節の平均着順 ${sa.toFixed(1)}`);
  if (good.length) out.push(`本命 ${name(top)}: ${good.join('、')}`);
  for (const i of idx.slice(1, 3)) {
    const sv = fx(pr, i, 'exSTvsInner');
    if (sv !== null && sv <= -0.05 && pr.course[i] >= 2) out.push(`${name(i)} は内側の艇より展示STが ${Math.abs(sv).toFixed(2)} 早い`);
  }
  const fs = B.filter((b) => b.F > 0);
  if (fs.length) out.push(`F持ち: ${fs.map((b) => chip(b.waku)).join(' ')}`);
  return out;
}

function renderScore(rs) {
  const done = rs.filter((r) => r.hasResult && state.preds.get(r.id) && exactaResult(r));
  if (!done.length) return '';
  let win = 0, ex1 = 0, bets = 0, ret = 0, hits = 0;
  for (const r of done) {
    const pr = state.preds.get(r.id);
    const h = topHit(r, pr);
    win += h.win ? 1 : 0; ex1 += h.ex1 ? 1 : 0;
    const br = betResult(r, exactaPicks(r, pr));
    if (SHOW_EXACTA) {
      if (br) { bets += br.cost / 100; ret += br.amount; hits += br.hit ? 1 : 0; }
      continue;
    }
    const q = r.botPick && r.botPick.q;   // 2連複（自動で決めた買い目）
    if (q && q.state === 'buy') {
      const paid = (r.payouts && r.payouts.quinella) || [];
      for (const t of q.picks) { bets++; const a = (paid.find((x) => x.combo === t.combo) || {}).amount || 0; ret += a; hits += a ? 1 : 0; }
    }
  }
  return `<section class="score"><h2>答え合わせ（${done.length}レース）</h2><div class="grid">
    <div><div class="k">1着の的中</div><div class="v">${pct(win / done.length)}<small>%</small></div></div>
    <div><div class="k">2連単 本命の的中</div><div class="v">${pct(ex1 / done.length)}<small>%</small></div></div>
    <div><div class="k">${SHOW_EXACTA ? '' : '2連複 '}買い目 ${bets}点 的中${hits}（1点${yen(stake())}）</div><div class="v">${bets ? pct(ret / (bets * 100)) : '-'}<small>%回収</small></div><div class="k">${bets ? `${ret / 100 * stake() - bets * stake() >= 0 ? '+' : ''}${yen(ret / 100 * stake() - bets * stake())}` : ''}</div></div>
  </div></section>`;
}

// 毎日の記録（その日の朝の時点の近況とモデルで予想し直した成績）
const REC_KEY = '2連単 期待値の買い目（メイン）';
function renderRecord() {
  const days = ((state.report && state.report.days) || []).filter((d) => d.rec && d.rec[REC_KEY]);
  if (!days.length) return '';
  const recent = days.slice(-14).reverse();
  const tot = days.slice(-30).reduce((a, d) => { const x = d.rec[REC_KEY]; a.b += x.bets; a.h += x.hits; a.ret += x.ret; return a; }, { b: 0, h: 0, ret: 0 });
  const rows = recent.map((d) => { const x = d.rec[REC_KEY]; return `<tr><td>${+d.date.slice(5, 7)}/${+d.date.slice(8)}</td><td>${x.bets}</td><td>${x.hits}</td><td>${pct(x.ret / Math.max(x.bets * 100, 1))}%</td><td>${pct((d.ex1 || 0) / d.races)}%</td></tr>`; }).join('');
  return `<section class="score"><h2>毎日の記録（直近${Math.min(days.length, 30)}日 ${tot.b}点 回収${pct(tot.ret / Math.max(tot.b * 100, 1))}%）</h2>
    <table class="rec"><thead><tr><th>日付</th><th>買い目</th><th>的中</th><th>回収</th><th>本命的中</th></tr></thead><tbody>${rows}</tbody></table></section>`;
}

// 2連複（記録のみ）の仮想損益: 11/18 から、締切約2〜3分前に実際に決めた買い目だけで
const QKEY = '2連複（記録のみ）';
const SHOW_EXACTA = false;
// この買い方だけに絞った表示（2連複「予想と人気が割れた時」）。ほかの情報は隠す（判定と記録は裏で続けている）
const SPLIT = () => state.site === 'split';   // 2連複の割れ狙い（通知もこれ）/ 3連単（フォーメーションを自分で選ぶ）
const DKEY = '2連複 予想と人気が割れた時';
const D1KEY = '2連複 割れ狙い（1号艇を含む）';
const D0KEY = '2連複 割れ狙い（1号艇を含まない）';
const DVHKEY = '2連複 割れ狙い（過去に強かった12場）';
const DVLKEY = '2連複 割れ狙い（過去に弱かった12場）';
const DV1KEY = '2連複 割れ狙い（強かった12場・1号艇を含む）';
const DV6KEY = '2連複 割れ狙い（強かった6場・1号艇を含む）';
const DV6AKEY = '2連複 割れ狙い（強かった6場）';
const DWKEY = '2連複 割れ狙い（平日のみ）';
const DGKEY = '2連複 割れ狙い（平日×1号艇を含む×7倍未満）';
const HKEY = '2連複 割れ狙い（ハイブリッド・参考）';
const HBKEY = '2連複 割れ狙い（比べる用・今のモデルを同じ計算で）';
// 割れ狙いのグラフの選択肢（プルダウン）: [記録の名前, 表示名, 説明]
const D_SIMS = [
  [DKEY, '全体（今の買い方）', '締切約2分前に実際に決めた買い目とその時のオッズで計算。2連複の売上を1レース20万円と仮定して、自分の賭け金でオッズが下がる分を差し引いています（その日の結果は夜のまとめの通知の後に記録）'],
  [D1KEY, '買い目に1号艇を含む', '全体のうち、1号艇が入っている目（1=2・1=3など）だけ'],
  [D0KEY, '買い目に1号艇を含まない', '全体のうち、1号艇が入っていない目（2=3・3=4など）だけ。過去10か月の検証では回収率98%と、1号艇を含む目（129%）より弱め'],
  [DWKEY, '平日のみ（土日祝を除く）', '全体のうち、土曜・日曜・祝日を除いた日だけ。過去10か月の検証では、土日（111%）は平日（132%）より弱め'],
  [DVHKEY, '過去に強かった12場', '三国・福岡・大村・戸田・徳山・唐津・常滑・丸亀・浜名湖・江戸川・平和島・若松。2026年1〜10月の検証（確定オッズ）で割れ狙いの回収率が高かった半分。場の分け方は実際の記録とは別のデータで決めています'],
  [DVLKEY, '過去に弱かった12場', '下関・鳴門・桐生・多摩川・住之江・尼崎・宮島・芦屋・津・蒲郡・びわこ・児島。上と同じ検証で回収率が低かった半分'],
  [DV6AKEY, '過去に強かった6場', '過去の検証で特に強かった6場（三国・福岡・大村・戸田・徳山・唐津）だけ。1号艇を含むかは問わない'],
  [DV1KEY, '強かった12場 × 1号艇を含む', '過去に強かった12場で、買い目に1号艇が入っているものだけ'],
  [DGKEY, '平日 × 1号艇を含む × 7倍未満', '全体のうち、平日で、買い目に1号艇が入っていて、判定した時のオッズが7倍未満のものだけ。12/1に、それまでの実際の記録（158点）で成績が良かった側の条件を全部重ねたもの。後から選んだ条件なので11/20〜12/1は良く見えて当たり前で、本当に強いかは12/2以降の伸び方で判断します'],
  [HKEY, 'ハイブリッド（別のモデル・参考）', '本番の買い目とは別に、改良した展開モデル（v2rank+S）とオリジナル展示を入れた全体モデルを半々にしたモデルで、同じルール（予想≠人気・5倍以上・確率20%以上）を当てはめたもの。判定は本番と同じ締切約2分前のオッズ。「比べる用」と同じ計算の仕方なので、良し悪しはそちらと比べるのが公平。通知はせず、毎晩まとめて記録（11/20〜11/30は11/19までのデータで学習したモデルで後から計算）'],
  [HBKEY, '比べる用：今のモデル（ハイブリッドと同じ計算）', '今のモデル（展開 v1 ＋ 全体モデル）を、ハイブリッドと同じ計算の仕方・同じ判定の瞬間のオッズで当てはめたもの。ページの本番の計算とは細かい所が違うため、本番の買い目とは8割ほどしか一致しません。ハイブリッドとの差が、モデルを変えた効果です'],
  [DV6KEY, '強かった6場 × 1号艇を含む', '過去の検証で特に強かった6場（三国・福岡・大村・戸田・徳山・唐津）で、買い目に1号艇が入っているものだけ。点数がかなり少なくなるので、ぶれが大きい'],
];
const D_SIM_FROM = '2026-11-20';
// 単勝（記録のみ）: 売上がとても少ない（1レース数万円）ので、1点200円・売上4万円と仮定して自分の賭け金でオッズが下がる分を差し引く
const WKEY = '単勝（記録のみ）';
const W_POOL = 40000, W_STAKE = 200;
const W_SIM_FROM = '2026-11-20';   // 2連単の買い目・損益は一旦隠す（2連複の記録に集中。2連単の判定は裏で記録を続けている）
const Q_SIM_FROM = '2026-11-18';
const Q_LIVE_FROM = '2026-11-18';
// 自分の賭け金でオッズが下がる分: 2連複の売上は公開データに無いので、1レース20万円と仮定（券種別の売上の割合 0.5〜1.6% から）
// 当たった目の確定倍率 O、その目への他の人の票 x = 0.75T/O に自分の st が加わると → 0.75(T+自分の全額)/(x+st)
const Q_POOL = 200000, TAKE = 0.75;
// 拡連複: 売上は2連複よりさらに少ない（券種別の割合 0.3% ほど）ので、1レース10万円と厳しめに仮定
const KKEY = '拡連複（記録のみ）';
const K_POOL = 100000;
const K_SIM_FROM = '2026-11-19';
// 3連複: 売上は券種別の割合 1.7% ほど。1レース50万円と控えめに仮定
const FKEY = '3連複（記録のみ）';
const F_POOL = 500000;
const F_SIM_FROM = '2026-11-20';
function qAdjRet(r, st, pool = Q_POOL) {   // 1日分の払戻（100円あたりの合計）を、自分の賭け金で下がった倍率で計算し直す
  if (!r.hitOdds) return r.ret;
  const refunds = r.ret - r.hitOdds.reduce((a, [o]) => a + o * 100, 0);
  return refunds + r.hitOdds.reduce((a, [o, n]) => a + 100 * TAKE * (pool + n * st) / (TAKE * pool / o + st), 0);
}
// 仮想の損益: 入金額から始めて、採用した買い方を機械的に買い続けた場合の残高（1レース＝残高の1/200、100円単位）
const SIM_FROM = '2026-11-06';
function simulate(start, key = REC_KEY, from = SIM_FROM, liveFrom = '') {
  const fixed = key === WKEY ? W_STAKE : 0;
  const pts = []; let bank = start; let peak = start; let dd = 0; let bets = 0; let cost = 0; let ret = 0; let raw = 0; let last = '';
  const push = (d, seg) => { if (d !== last) { pts.push({ d, bank, seg }); last = d; } else pts[pts.length - 1].bank = bank; };
  pts.push({ d: '', bank, seg: 2 });
  const step = (n, payPer100, d, seg) => {
    const st = fixed || Math.min(MAX_STAKE, Math.floor(bank / 200 / 100) * 100);
    if (st < 100) return;
    for (let i = 0; i < n; i++) { bank -= st; cost += st; bets++; }
    bank += st * payPer100; ret += st * payPer100;
    peak = Math.max(peak, bank); dd = Math.max(dd, peak - bank);
    push(d, seg);
  };
  // 実際の記録（締切前のオッズで選んだ買い目）だけ。SIM_FROM の日から
  const days = ((state.report && state.report.days) || []).filter((x) => x.rec && x.rec[key] && x.date >= from);
  const lastSim = '';
  for (const x of days) {
    const d = x.date.replace(/-/g, '');
    if (d <= lastSim) continue;
    const r = x.rec[key];
    if (!r.bets) continue;
    // 1日分をまとめて: 点数ぶん買って、払戻の合計（100円あたり）
    const st = fixed || Math.min(MAX_STAKE, Math.floor(bank / 200 / 100) * 100);
    if (st < 100) break;
    const rr = key === QKEY || key === DKEY ? qAdjRet(r, st) : key === KKEY ? qAdjRet(r, st, K_POOL) : key === FKEY ? qAdjRet(r, st, F_POOL) : key === WKEY ? qAdjRet(r, st, W_POOL) : r.ret;
    bank += st * (rr / 100 - r.bets); cost += st * r.bets; ret += st * rr / 100; bets += r.bets; raw += st * r.ret / 100;
    peak = Math.max(peak, bank); dd = Math.max(dd, peak - bank);
    push(d, liveFrom && x.date < liveFrom ? 1 : 2);
  }
  return { pts, bank, dd, bets, roi: cost ? ret / cost : 0, rawRoi: cost ? raw / cost : 0 };
}
// 1点ごと: その日の記録の seq（締切順）を1点ずつ買っていく。賭け金は買う時点の残高の1/200
function simulateBets(start, key, from, liveFrom) {
  const pts = [{ d: '', bank: start, seg: 2 }]; let bank = start, peak = start, dd = 0, bets = 0, cost = 0, ret = 0, raw = 0;
  const days = ((state.report && state.report.days) || []).filter((x) => x.rec && x.rec[key] && x.date >= from);
  for (const x of days) {
    const seq = (x.rec[key].seq || []).slice().sort((a, b) => (a[0] < b[0] ? -1 : 1));
    for (const [t, o] of seq) {
      const st = Math.min(MAX_STAKE, Math.floor(bank / 200 / 100) * 100);
      if (st < 100) break;
      const oo = o > 1 ? TAKE * (Q_POOL + st) / (TAKE * Q_POOL / o + st) : o;
      bank += st * (oo - 1); cost += st; ret += st * oo; raw += st * o; bets++;
      peak = Math.max(peak, bank); dd = Math.max(dd, peak - bank);
      pts.push({ d: x.date.replace(/-/g, ''), t, bank, seg: liveFrom && x.date < liveFrom ? 1 : 2, hit: o > 1 });
    }
  }
  return { pts, bank, dd, bets, roi: cost ? ret / cost : 0, rawRoi: cost ? raw / cost : 0, perBet: true };
}
function renderSim(key = REC_KEY, title = '損益', from = SIM_FROM, liveFrom = '', note = '', showRaw = false) {
  const start = state.bank;
  const perBet = D_SIMS.some((x) => x[0] === key) && state.simMode === 'bet';
  const S = perBet ? simulateBets(start, key, from, liveFrom) : simulate(start, key, from, liveFrom);
  const sw = D_SIMS.some((x) => x[0] === key) ? `<div class="simsw" role="group" aria-label="グラフの単位"><button type="button" data-simmode="day" aria-pressed="${!perBet}">1日ごと</button><button type="button" data-simmode="bet" aria-pressed="${perBet}">1点ごと</button></div>` : '';
  const SIM_FROM = from;
  if (S.pts.length < 3) return `<section class="score"><h2>${title}（${+SIM_FROM.slice(5, 7)}/${+SIM_FROM.slice(8)}から・入金${yen(start)}）</h2>${note}<div class="k">${S.pts.length === 2 ? `1日目 ${S.bank - start >= 0 ? '+' : ''}${yen(S.bank - start)}（${S.bets}点）` : '毎朝、前日の分を記録します'}</div></section>`;
  const W = 340, H = 170, L = 16, T = 10, B = 20;
  const vals = S.pts.map((p) => p.bank);
  const lo = Math.min(start, ...vals), hi = Math.max(start, ...vals);
  const x = (i) => L + (W - L * 2) * i / (S.pts.length - 1);
  const y = (v) => T + (H - T - B) * (1 - (v - lo) / Math.max(hi - lo, 1));
  const segs = [[], [], []];
  for (let i = 1; i < S.pts.length; i++) { const k = S.pts[i].seg; if (!segs[k].length) segs[k].push(i - 1); segs[k].push(i); }
  segs.forEach((a, k) => { segs[k] = a.map((i) => `${x(i).toFixed(1)},${y(S.pts[i].bank).toFixed(1)}`); });
  const cls = ['sim-dev', 'sim-hold', 'sim-live'];
  const lines = segs.map((pp, k) => (pp.length > 1 ? `<polyline class="${cls[k]}" points="${pp.join(' ')}"/>` : '')).join('');
  // 1日＝1つの点。日付は点の真下に（多い日は間引く）。左端の点は記録を始める前の入金額
  const lab = (i) => { const d = S.pts[i].d; return d ? `${+d.slice(4, 6)}/${+d.slice(6, 8)}` : '開始'; };
  let dots, xt;
  if (S.perBet) {   // 1点ごと: 当たった点だけ印。日付は各日の最初の点の下（多い時は間引く）、日の境目に薄い縦線
    dots = S.pts.map((p, i) => (i && p.hit ? `<circle class="${cls[p.seg]}-dot" cx="${x(i).toFixed(1)}" cy="${y(p.bank).toFixed(1)}" r="2"/>` : '')).join('');
    const firsts = S.pts.map((p, i) => i).filter((i) => i > 0 && S.pts[i].d !== S.pts[i - 1].d);
    const every = Math.max(1, Math.ceil(firsts.length / 6));
    xt = firsts.map((i, j) => `<line class="dayline" x1="${x(i - 0.5).toFixed(1)}" x2="${x(i - 0.5).toFixed(1)}" y1="${T}" y2="${H - B}"/>${j % every === 0 ? `<text x="${x(i).toFixed(1)}" y="${H - 5}" text-anchor="start">${lab(i)}</text>` : ''}`).join('');
  } else {
    const every = Math.max(1, Math.ceil((S.pts.length - 1) / 7));
    dots = S.pts.map((p, i) => (i ? `<circle class="${cls[p.seg]}-dot" cx="${x(i).toFixed(1)}" cy="${y(p.bank).toFixed(1)}" r="2.6"/>` : '')).join('');
    xt = S.pts.map((p, i) => ((i === 0 || i === S.pts.length - 1 || (i % every === 0 && S.pts.length - 1 - i >= every / 2)) ? `<text x="${x(i).toFixed(1)}" y="${H - 5}" text-anchor="middle">${lab(i)}</text>` : '')).join('');
  }
  const gain = S.bank - start;
  return `<section class="score"><h2>${title}（${+SIM_FROM.slice(5, 7)}/${+SIM_FROM.slice(8)}から・入金${yen(start)}）</h2>${sw}
    <div class="grid">
      <div><div class="k">残高</div><div class="v">${Math.round(S.bank / 1000).toLocaleString()}<small>千円</small></div><div class="k">${gain >= 0 ? '+' : ''}${yen(gain)}</div></div>
      <div><div class="k">回収率（${S.bets.toLocaleString()}点）</div><div class="v">${pct(S.roi)}<small>%</small></div>${showRaw ? `<div class="k">差し引く前 ${pct(S.rawRoi)}%</div>` : ''}</div>
      <div><div class="k">最大の落ち込み</div><div class="v">${Math.round(S.dd / 1000).toLocaleString()}<small>千円</small></div></div>
    </div>
    <svg class="sim" viewBox="0 0 ${W} ${H}" role="img" aria-label="残高の推移"><line class="base" x1="${L}" x2="${W - L}" y1="${y(start).toFixed(1)}" y2="${y(start).toFixed(1)}"/>${lines}${dots}${xt}</svg>${note}

  </section>`;
}

// 2連単の買い方の比較（research_exacta.json）
function renderResearch() {
  const E = state.exa;
  if (!E) return '<div class="note">比較の結果はまだありません。</div>';
  const pt = (E.prob_table || []).filter((x) => x.gamma === 1 || x.name.startsWith('市場'));
  const nameOf = (n) => ({ tenkai: '展開モデル（標準）', tenkai_big: '展開モデル（大きめ）', gbm: '機械学習', clogit: '条件付きロジット', ce: '枠＋展示航走だけ' }[n] || n);
  const probRows = pt.map((x) => `<tr class="${x.name === E.best.prob ? 'chosen' : ''}"><td class="l">${esc(nameOf(x.name))}${x.name === E.best.prob ? '<br><b>← 採用</b>' : ''}</td><td>${x.dev_ll.toFixed(3)}</td><td>${x.hold_ll.toFixed(3)}</td><td>${pct(x.hold_top1, 1)}</td></tr>`).join('');
  const seen = new Set();
  const top = (E.top || []).filter((c) => { const k = `${c.prob}|${c.gamma}|${c.hold.bets}|${c.hold.roi}`; if (seen.has(k)) return false; seen.add(k); return true; }).slice(0, 8);
  const rows = top.map((c) => `<tr class="${c === E.top[0] ? 'chosen' : ''}"><td class="l">${esc(c.label.replace('2連単 ', ''))}<br><small>${esc(nameOf(c.prob))}${c.gamma !== 1 ? ` γ${c.gamma}` : ''}</small></td><td>${pct(c.dev.roi)}%</td><td>${pct(c.hold.roi)}%<br><small>±${pct(c.hold.se)}</small></td><td>${pct(c.hold.hit, 1)}%</td><td>${(c.hold.bets / Math.max(1, E.hold_days || 120)).toFixed(0)}</td></tr>`).join('');
  const months = Object.entries(E.best.hold_months || {}).map(([m, v]) => `${+m.slice(5)}月 ${pct(v)}%`).join('・');
  const FA = state.fair;
  const fairHtml = FA ? `<section class="score research"><h2>公平な検証（${FA.months.length}か月・${FA.total.bets.toLocaleString()}点）</h2>
    <p class="explain">月ごとに、その月より前のデータだけで学習し、買い方もその月より前の成績だけで選んで、その月を答え合わせ（確定オッズ）。</p>
    <div class="grid"><div><div class="k">回収率</div><div class="v">${pct(FA.total.roi)}<small>%</small></div><div class="k">±${pct(FA.total.se)}</div></div>
    <div><div class="k">95%の範囲</div><div class="v">${pct(FA.total.ci95[0])}〜${pct(FA.total.ci95[1])}<small>%</small></div></div>
    <div><div class="k">100%を下回る確率</div><div class="v">${pct(FA.total.p_below_100)}<small>%</small></div></div></div>
    <table class="rec-t"><thead><tr><th class="l">月</th><th>点数</th><th>回収</th></tr></thead><tbody>${FA.months.map((x) => `<tr><td class="l">${+x.month.slice(5)}月<br><small>${esc(x.chosen.label)}</small></td><td>${x.test.bets}</td><td>${x.test.roi === null ? '-' : pct(x.test.roi) + '%'}</td></tr>`).join('')}</tbody></table></section>` : '';
  const DR = state.drift;
  const mv = (m) => (m ? `中央値 ${m.median.toFixed(2)}倍・ふつうの動き ${pct(Math.exp(m.abs_log_median) - 1)}%` : '-');
  const cr = (c) => (c && c.bets ? `${pct(c.roi)}%（${c.bets}点）` : '-');
  const driftHtml = DR && DR.days ? `<section class="score research"><h2>締切前オッズの検証（${DR.days}日・${DR.races.toLocaleString()}レース）</h2>
    <table class="rec-t"><tbody>
      <tr><td class="l">確定 ÷ 締切1分前</td><td>${mv(DR.move && DR.move.t1_to_final)}</td></tr>
      <tr><td class="l">確定 ÷ 約5分前</td><td>${mv(DR.move && DR.move.early_to_final)}</td></tr>
      <tr><td class="l">今の買い方 約5分前のオッズで選ぶ（通知と同じ）</td><td>${cr(DR.current && DR.current.early)}</td></tr>
      <tr><td class="l">今の買い方 締切1分前のオッズで選ぶ</td><td>${cr(DR.current && DR.current.t1)}</td></tr>
      <tr><td class="l">今の買い方 確定オッズで選ぶ（検証と同じ）</td><td>${cr(DR.current && DR.current.final)}</td></tr>
    </tbody></table>
    <p class="explain">${DR.adopt ? '十分たまったので、学習し直しのときに約5分前のオッズで選んだ買い方を使います。' : `30日たまったら、約5分前のオッズで買い方を選び直します（今${DR.days}日）。`}</p></section>` : '';
  return `${driftHtml}${fairHtml}<section class="score research"><h2>2連単の買い方の比較（${esc(E.when || '')}）</h2>
    <p class="explain">開発 ${esc((E.dev || []).join('・'))} で選び、本番 ${esc((E.hold || []).join('・'))} で確認（確定オッズ）。</p>
    <h3>確率の当たり具合</h3>
    <table class="rec-t"><thead><tr><th class="l">予想</th><th>開発<br>logloss</th><th>本番<br>logloss</th><th>本番<br>本命的中</th></tr></thead><tbody>${probRows}</tbody></table>
    <h3>買い方</h3>
    <table class="rec-t"><thead><tr><th class="l">買い方</th><th>開発<br>回収</th><th>本番<br>回収</th><th>的中</th><th>1日の<br>点数</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="explain">採用した買い方の月別: ${months}</p></section>`;
}

function render() {
  renderStatus();
  const venues = [...new Map(state.races.map((r) => [r.jcd, r.venue])).entries()].sort((a, b) => a[0] - b[0]);
  $('#venues').innerHTML = state.view === 'research' ? '' : [[0, 'すべて'], ...venues].map(([j, v]) => `<button type="button" data-venue="${j}" aria-pressed="${state.venue === j}">${esc(v)}</button>`).join('');
  document.querySelectorAll('.tabs button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === state.view)));
  document.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === state.mode)));
  document.querySelectorAll('[data-site]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.site === state.site)));
  $('#bankRow').hidden = state.view === 'research';
  const list = $('#list');
  if (state.view === 'research') { list.innerHTML = renderResearch(); renderFooter(); return; }
  if (state.error && !state.races.length) { list.innerHTML = `<div class="note bad">${esc(state.error)}</div>`; return; }
  if (!state.races.length) { list.innerHTML = state.loading ? '' : '<div class="note">この日のレースはありません。</div>'; return; }
  const rs = filtered();
  let html = state.error ? `<div class="note bad">${esc(state.error)}</div>` : '';
  if (SPLIT() && state.view === 'done') {
    const sel = D_SIMS.find((x) => x[0] === state.simKey) || D_SIMS[0];
    const pick = `<label class="simsel">グラフ <select data-simkey>${D_SIMS.map(([k, n]) => `<option value="${esc(k)}"${k === sel[0] ? ' selected' : ''}>${esc(n)}</option>`).join('')}</select></label>`;
    html += splitScore(state.races.filter((r) => state.venue === 0 || r.jcd === state.venue))
      + renderSim(sel[0], `2連複 割れ狙いの仮想損益: ${sel[1]}`, D_SIM_FROM, '2026-11-25', `<div class="k">${esc(sel[2])}</div>`, true).replace('<section class="score">', `<section class="score">${pick}`);
  }
  else if (state.view === 'done' && !SPLIT()) html += triScore(state.races.filter((r) => state.venue === 0 || r.jcd === state.venue));
  else if (state.view === 'done') html += renderScore(rs) + (SHOW_EXACTA ? renderSim() : '') + renderSim(QKEY, '2連複の仮想損益（自分の賭け金でオッズが下がる分を差し引き済み）', Q_SIM_FROM, Q_LIVE_FROM,
    '<div class="k">締切約2〜3分前に実際に決めた買い目と、その時のオッズだけで計算します（その日の結果は夜のまとめの通知の後に記録）。自分の賭け金で2連複のオッズが下がる分を差し引き済み（2連複の売上を1レース20万円と仮定）</div>', true) + renderSim(KKEY, '拡連複の仮想損益（自分の賭け金でオッズが下がる分を差し引き済み）', K_SIM_FROM, K_SIM_FROM,
    '<div class="k">締切約2〜3分前に実際に決めた買い目と、その時のオッズ（幅の下限）で計算。拡連複は売上がとても少ないので、1レース10万円と厳しめに仮定して差し引いています（その日の結果は夜のまとめの通知の後に記録）</div>', true) + renderSim(FKEY, '3連複の仮想損益（自分の賭け金でオッズが下がる分を差し引き済み）', F_SIM_FROM, F_SIM_FROM,
    '<div class="k">確率が一番高い3連複で期待値1.2以上のときだけ。締切約2〜3分前に実際に決めた買い目とその時のオッズで計算し、3連複の売上を1レース50万円と仮定して差し引いています（その日の結果は夜のまとめの通知の後に記録）</div>', true) + (SHOW_EXACTA ? renderRecord() : '');
  if (!rs.length) html += `<div class="note">${SPLIT() && !state.showPass ? (state.view === 'upcoming' ? 'これから締切の買いのレースはありません（判定は締切約2〜3分前）。' : '買いになったレースはまだありません。') : state.view === 'upcoming' ? 'これから締切のレースはありません。' : 'まだ終わったレースはありません。'}</div>`;
  if (SPLIT()) {
    const nPass = state.races.filter((r) => (state.venue === 0 || r.jcd === state.venue) && r.botPick && r.botPick.d && !splitBuy(r.botPick.d)).length;
    html += `<div class="note"><button type="button" class="linkish" id="togglePass">${state.showPass ? '見送りのレースを隠す' : `見送りのレースも表示（今日${nPass}レース）`}</button></div>`;
  }
  html += rs.map(raceRow).join('');
  list.innerHTML = html;
  renderFooter();
}

function renderFooter() {
  const m = state.model;
  if (!m) return;
  const lines = [];
  if (SPLIT()) {
    lines.push(`買い方: 予想の確率1番の2連複が、オッズの1番人気と違い、${SPLIT_MIN_ODDS}倍以上で、確率が${pct(SPLIT_MIN_P)}%以上なら1点買う（締切約2〜3分前に判定・通知）。確率${pct(SPLIT_MIN_P)}%以上の条件は11/25から（過去の検証の前半・後半と、11/20〜24の実際の記録で、${pct(SPLIT_MIN_P)}%未満は回収率が低かったため）。損益のグラフは11/24までも同じ条件を後から当てはめた分（青の線）で、11/25からが本番（緑の線）です。`);
    lines.push(`予想モデル: ${m.trained_until || '-'} まで学習。予想は参考情報です。舟券の購入は20歳以上、余裕のある範囲で。`);
    $('#foot').innerHTML = lines.map((x) => `<p>${x}</p>`).join('');
    return;
  }
  if (state.site === 'tri') {
    lines.push('3連単: 各艇の1着・2着・3着の確率と、選んだフォーメーションの的中率（＝含まれる3連単の予想の確率の合計）を出しています。11/5〜22の2,570レースで確かめると、予想の確率は実際とよく合っていて、的中率の表示はわずかに控えめでした（例: 上位6点 表示38%→実際42%、上位20点 70%→72%）。');
    lines.push('オッズと期待値は締切約2〜3分前に取ったもの。締切までにオッズは下がりがちなので、期待値は甘めに見てください。通知は2連複の割れ狙いだけです。成績は締切前に選んだフォーメーションだけで数えます（この端末に保存）。');
    lines.push(`予想モデル: ${m.trained_until || '-'} まで学習。予想は参考情報です。舟券の購入は20歳以上、余裕のある範囲で。`);
    $('#foot').innerHTML = lines.map((x) => `<p>${x}</p>`).join('');
    return;
  }
  const F = state.fair && state.fair.total;
  lines.push(`予想モデル: ${m.trained_until || '-'} まで学習。${m.bet ? `2連単の買い方: ${esc(ruleText(m.bet.rule))}` : ''}${F ? `（公平な検証 回収${pct(F.roi)}%、95%の範囲 ${pct(F.ci95[0])}〜${pct(F.ci95[1])}%）` : ''}`);
  lines.push('予想は参考情報です。舟券の購入は20歳以上、余裕のある範囲で。');
  lines.push(state.view === 'research' ? '' : '<button type="button" class="linkish" data-view="research">方法の比較・検証の詳細</button>');
  $('#foot').innerHTML = lines.map((x) => `<p>${x}</p>`).join('');
}

// ------------------------------------------------------------------ 操作
document.addEventListener('change', (e) => {
  const sk = e.target.closest('[data-simkey]');
  if (sk) { state.simKey = sk.value; savePref('simKey', state.simKey); render(); }
});
document.addEventListener('click', (e) => {
  const sm = e.target.closest('[data-simmode]');
  if (sm) { state.simMode = sm.dataset.simmode; savePref('simMode', state.simMode); render(); return; }
  const sb = e.target.closest('[data-site]');
  if (sb) { state.site = sb.dataset.site; savePref('site', state.site); render(); window.scrollTo({ top: 0 }); return; }
  const fc = e.target.closest('[data-fcell], [data-fpreset]');
  if (fc) {
    const id = fc.closest('.race').id.slice(2);
    const r = state.races.find((x) => x.id === id); const pr = state.preds.get(id);
    if (!r || !pr) return;
    let f = getForm(id).f.map((x) => x.slice());
    if (fc.dataset.fcell) {
      const [pos, w] = fc.dataset.fcell.split(',').map(Number);
      f[pos] = f[pos].includes(w) ? f[pos].filter((x) => x !== w) : [...f[pos], w];
    } else if (fc.dataset.fpreset === 'clear') f = [[], [], []];
    else { const b = autoForms(pr).find((x) => x.max === +fc.dataset.fpreset); if (b) f = b.f.map((x) => x.slice()); }
    setForm(id, f, r);
    const art = document.getElementById(`r-${id}`);
    if (art) art.outerHTML = raceRow(r);
    return;
  }
  const head = e.target.closest('.race-head');
  if (head) {
    const id = head.dataset.id;
    if (state.open.has(id)) state.open.delete(id); else state.open.add(id);
    const r = state.races.find((x) => x.id === id);
    const art = document.getElementById(`r-${id}`);
    if (r && art) art.outerHTML = raceRow(r);
    return;
  }
  const body = e.target.closest('.race-body');
  if (body && !e.target.closest('a, button, input, .fgrid, .fsum, .fpre')) {
    const art = body.closest('.race');
    const id = art.id.slice(2);
    state.open.delete(id);
    const r = state.races.find((x) => x.id === id);
    if (r) art.outerHTML = raceRow(r);
    const el = document.getElementById(`r-${id}`);
    if (el && el.getBoundingClientRect().top < 0) el.scrollIntoView({ block: 'start' });
    return;
  }
  if (e.target.closest('#togglePass')) { state.showPass = !state.showPass; render(); return; }
  const vb = e.target.closest('[data-venue]');
  if (vb) { state.venue = +vb.dataset.venue; render(); return; }
  const mb = e.target.closest('[data-mode]');
  if (mb) {
    state.mode = mb.dataset.mode; savePref('mode2', state.mode);
    document.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mode === state.mode)));
    predictAll().then((ok) => { if (ok) render(); });
    return;
  }
  const tb = e.target.closest('[data-view]');
  if (tb) { state.view = tb.dataset.view; render(); window.scrollTo({ top: 0 }); return; }
});
$('#prev').addEventListener('click', () => { state.date = addDays(state.date, -1); state.races = []; state.open.clear(); state.view = 'done'; refresh(true); });
$('#next').addEventListener('click', () => {
  const n = addDays(state.date, 1);
  if (n > addDays(jstToday(), 1)) return;
  state.date = n; state.races = []; state.open.clear(); state.view = n >= jstToday() ? 'upcoming' : 'done'; refresh(true);
});
$('#reload').addEventListener('click', () => refresh(false));
// 通知（ntfy）: 買い目が決まったら（締切約2〜3分前）スマホに知らせる
let notifyCfg = null;
let notifyKind = '';
async function renderNotify() {
  if (!notifyCfg) { try { notifyCfg = (await getJSON('notify.json', 'no-cache')).json; } catch (e) { return; } }
  const el = $('#notifyPanel');
  const race = notifyKind === 'race';
  const topic = race ? (notifyCfg.topic_race || notifyCfg.topic) : notifyCfg.topic;
  const minp = Math.round((notifyCfg.min_p || 0.2) * 100);
  const what = race
    ? (notifyCfg.per_race === false ? '買い目の通知は今は止めています。' : `締切の約2分前に、2連複の割れ狙い（確率${minp}%以上）の買い目が決まるたびに通知します（1日10点前後）。今は仮想で記録中なので、買うかどうかはご自身で。`)
    : `毎晩、その日の最後のレースの結果が出たら1回だけ、2連複の割れ狙い（確率${minp}%以上）を買っていたらどうだったか（的中・回収率・損益）を通知します。`;
  el.innerHTML = `<p><b>${race ? '買い目の通知' : 'まとめの通知'}</b>: ${what}ページを開いていなくても届きます。</p>
    <ol><li>App Store で「ntfy」アプリを入れる（無料）</li>
    <li>アプリの「＋」で、トピック名に <b class="num">${esc(topic)}</b> を入れて登録</li></ol>
    <p>やめたいときは、アプリでこのトピックを消すだけです。両方登録すれば両方届きます。<br><a href="https://ntfy.sh/${encodeURIComponent(topic)}" target="_blank" rel="noopener">ブラウザで通知の一覧を見る</a>　金額は入金${Math.round(notifyCfg.bank / 10000)}万円で計算しています。</p>`;
}
document.querySelectorAll('[data-notify]').forEach((btn) => btn.addEventListener('click', () => {
  const el = $('#notifyPanel');
  const k = btn.dataset.notify;
  el.hidden = !el.hidden && notifyKind === k;
  notifyKind = k;
  document.querySelectorAll('[data-notify]').forEach((x) => x.setAttribute('aria-pressed', String(!el.hidden && x.dataset.notify === notifyKind)));
  if (!el.hidden) renderNotify();
}));

// 締切直前のオッズ: 開いているレースが締切3分前〜締切のあいだは、15秒ごとに GitHub から直接読む（公開の反映を待たない）
const LIVE_API = 'https://api.github.com/repos/koukikoukisanosano-ai/boatrace-yosou/contents/docs/live';
let fastBusy = false;
let fastPauseUntil = 0;
const botCache = new Map();
const fastCache = new Map();
async function fastOdds() {
  if (fastBusy || document.visibilityState !== 'visible' || state.date !== jstToday()) return;
  // 開いているレース（締切3分前から）と、一覧に出ている締切直前のレース（締切1分半前から）
  if (Date.now() < fastPauseUntil) return;
  const shown = state.view === 'upcoming' ? new Set(filtered().map((r) => r.id)) : new Set();
  const near = state.races.filter((r) => !(r.odds && r.odds.final) && minsLeft(r) > -0.5
    && ((state.open.has(r.id) && minsLeft(r) <= 6) || (shown.has(r.id) && minsLeft(r) <= 6 && minsLeft(r) >= 4.5 && !r.botPick)));
  if (!near.length) return;
  fastBusy = true;
  try {
    const res = await fetch(`${LIVE_API}/${compact(state.date)}.json?ref=main&t=${Date.now()}`, { headers: { Accept: 'application/vnd.github.raw' }, cache: 'no-store' });
    if (res.status === 403 || res.status === 429) { fastPauseUntil = Date.now() + 10 * 60000; return; }   // 読み込み回数の上限: 10分休む
    if (!res.ok) return;
    const live = await res.json();
    let changed = false;
    for (const r of near) {
      const o = live.odds && live.odds[`${r.jcd}-${r.rno}`];
      if (!o || !(o.t || o.e)) continue;
      const at = o.at ? new Date(o.at) : null;
      if (r.odds && r.odds.at && at && +r.odds.at === +at) continue;
      r.odds = { t: o.t || null, e: o.e || null, at, site: o.site || '', final: !!o.final };
      fastCache.set(`${r.jcd}-${r.rno}`, r.odds);
      changed = true;
    }
    for (const r of near) {
      const bp = live.picks && live.picks[`${r.jcd}-${r.rno}`];
      if (bp && !r.botPick) { r.botPick = bp; botCache.set(`${r.jcd}-${r.rno}`, bp); changed = true; }
    }
    if (changed) {
      await predictAll();
      for (const r of near) { const art = document.getElementById(`r-${r.id}`); if (art) art.outerHTML = raceRow(r); }
    }
  } catch (e) { console.error(e); } finally { fastBusy = false; }
}
setInterval(fastOdds, 20000);
// 判定をすぐ受け取る: live.py が判定のたびに ntfy のデータ用トピックへ送る（{day, d: {"jcd-rno": 判定}}）。
// GitHub Pages の反映（1〜3分）を待たずに、締切前に「買い / 見送り」を出す。締切4分半前〜締切1分半後で判定がまだのレースがある時だけ読む
let ntfySince = '';
let ntfyBusy = false;
async function ntfyDecisions() {
  if (ntfyBusy || document.visibilityState !== 'visible' || state.date !== jstToday() || !SPLIT()) return;
  if (!notifyCfg) { try { notifyCfg = (await getJSON('notify.json', 'no-cache')).json; } catch (e) { return; } }
  const topic = notifyCfg && notifyCfg.topic_data;
  if (!topic) return;
  const wait = state.races.filter((r) => !(r.botPick && r.botPick.d) && minsLeft(r) <= 4.5 && minsLeft(r) >= -1.5);
  if (!wait.length) return;
  ntfyBusy = true;
  try {
    const res = await fetch(`https://ntfy.sh/${encodeURIComponent(topic)}/json?poll=1&since=${ntfySince || '30m'}`, { cache: 'no-store' });
    if (!res.ok) return;
    const text = await res.text();
    let changed = false;
    for (const line of text.split('\n')) {
      if (!line.trim()) continue;
      let ev; try { ev = JSON.parse(line); } catch (e) { continue; }
      if (ev.event !== 'message') continue;
      if (ev.id) ntfySince = ev.id;
      let m; try { m = JSON.parse(ev.message); } catch (e) { continue; }
      if (!m || m.day !== state.date || !m.d) continue;
      for (const [k, d] of Object.entries(m.d)) {
        const r = state.races.find((x) => `${x.jcd}-${x.rno}` === k);
        if (!r || (r.botPick && r.botPick.d)) continue;
        const bp = { ...(r.botPick || {}), state: (r.botPick && r.botPick.state) || d.state, picks: (r.botPick && r.botPick.picks) || [], d };
        r.botPick = bp; botCache.set(k, bp); changed = true;
      }
    }
    if (changed) {
      for (const r of wait) { const art = document.getElementById(`r-${r.id}`); if (art) art.outerHTML = raceRow(r); }
      renderStatus();
    }
  } catch (e) { /* 読めなければ今まで通り（ページの更新を待つ） */ } finally { ntfyBusy = false; }
}
setInterval(ntfyDecisions, 15000);

setInterval(() => {
  if (document.visibilityState !== 'visible') return;
  if (state.date === jstToday() || state.date === addDays(jstToday(), 1)) refresh(false);
}, REFRESH_MS);
setInterval(() => {
  document.querySelectorAll('[data-deadline]').forEach((el) => {
    const r = state.races.find((x) => x.id === el.dataset.deadline);
    if (r) { el.textContent = leftText(r); el.classList.toggle('soon', !r.hasResult && minsLeft(r) > 0 && minsLeft(r) <= 10); }
  });
}, 15000);
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && state.loadedAt && Date.now() - state.loadedAt > 30000) refresh(false); });

refresh(true);
