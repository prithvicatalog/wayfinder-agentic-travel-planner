/* Wayfinder front end: dependency-free SPA. All dynamic text goes through textContent (never innerHTML)
   because destination names, explanations and itineraries originate from web sources and an LLM. */
(() => {
'use strict';
const MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December'];
const STEP_LABELS = { guardrail: 'Checking your request', understand: 'Understanding your trip', retrieve: 'Searching destinations',
  enrich_one: 'Researching climate and costs', rank: 'Scoring the matches', explain: 'Writing explanations',
  draft: 'Drafting your itinerary', revise: 'Applying your changes', finalize: 'Saving your plan', clarify: 'Asking a question' };
const STEP_ALIAS = { enrich: 'enrich_one' };
const EXAMPLES = ['A week in October from Mumbai, budget $3000, I love beaches and food',
  'Ten days in May, around $2500 for two, culture, history and good wine',
  'Cool and green in July, hiking and scenery, mid-range budget, 8 days'];
const $ = (s, r = document) => r.querySelector(s);
const safeUrl = u => (typeof u === 'string' && /^https?:\/\//i.test(u)) ? u : null;
const money = n => (n == null ? 'n/a' : '$' + Math.round(n).toLocaleString('en-US'));
const pct = x => Math.round((x || 0) * 100);

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const kid of kids.flat()) { if (kid == null || kid === false) continue; el.append(kid); }
  return el;
}
function svg(tag, attrs, ...kids) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
  kids.forEach(k => el.append(k)); return el;
}
const newUser = () => 'u' + ((window.crypto && crypto.randomUUID) ? crypto.randomUUID().replace(/-/g, '').slice(0, 24) : String(Math.random()).slice(2, 26).padEnd(24, '0'));

const S = { cfg: null, user: localStorage.getItem('wf_user') || (() => { const u = newUser(); localStorage.setItem('wf_user', u); return u; })(),
  token: sessionStorage.getItem('wf_token') || '', tripId: null, snap: null, busy: false, steps: [], progressMsg: '', map: null, markers: {} };

// ------------------------------------------------------------------ api + streaming
let loginResolve = null;
function askLogin() {
  return new Promise(res => { loginResolve = res; const d = $('#login'); if (d.showModal && !d.open) d.showModal(); else d.setAttribute('open', ''); $('#login-pw').focus(); });
}
async function api(path, opts = {}) {
  const headers = { 'Content-Type': 'application/json', 'X-Wayfinder-User': S.user, ...(S.token ? { Authorization: 'Bearer ' + S.token } : {}) };
  const r = await fetch(path, { ...opts, headers });
  if (r.status === 401) { await askLogin(); return api(path, opts); }
  if (!r.ok) { let msg = ''; try { msg = (await r.json()).detail; } catch (_) { /* ignore */ } throw new Error(msg || ('Request failed (' + r.status + ')')); }
  return r;
}
async function stream(tripId, body) {
  S.busy = true; S.steps = []; S.progressMsg = ''; renderWorking();
  try {
    const r = await api(`/api/trips/${tripId}/run`, { method: 'POST', body: JSON.stringify(body) });
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = '';
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i; while ((i = buf.indexOf('\n\n')) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        const line = chunk.split('\n').find(l => l.startsWith('data: ')); if (line) onEvent(JSON.parse(line.slice(6)));
      }
    }
  } catch (e) { toast(e.message || 'Something went wrong', null); }
  finally { S.busy = false; render(); }
}
function onEvent(ev) {
  if (ev.type === 'node_start') setStep(ev.node, 'active');
  else if (ev.type === 'node_end') setStep(ev.node, 'done');
  else if (ev.type === 'progress') { S.progressMsg = ev.msg; const p = $('#progress-msg'); if (p) p.textContent = ev.msg; }
  else if (ev.type === 'error') toast(ev.message, () => stream(S.tripId, { retry: true }));
  else if (ev.type === 'snapshot') S.snap = ev;
}
function setStep(node, st) {
  const key = STEP_LABELS[node] ? node : STEP_ALIAS[node]; if (!key) return;
  let s = S.steps.find(x => x.key === key); if (!s) { s = { key, st: 'active' }; S.steps.push(s); }
  if (!(s.st === 'done' && st === 'active')) s.st = st;
  const ul = $('#steps'); if (ul) ul.replaceChildren(...stepItems());
}
const stepItems = () => S.steps.map(s => h('li', { class: s.st }, h('span', { class: 'dot', 'aria-hidden': 'true' }, s.st === 'done' ? '✓' : ''), STEP_LABELS[s.key]));

// ------------------------------------------------------------------ small components
function toast(msg, retry) {
  const t = $('#toast'); t.replaceChildren(h('span', { text: msg }));
  if (retry) t.append(h('button', { type: 'button', onclick: () => { t.hidden = true; retry(); } }, 'Retry'));
  t.append(h('button', { type: 'button', 'aria-label': 'Dismiss', onclick: () => { t.hidden = true; } }, '✕'));
  t.hidden = false; if (!retry) setTimeout(() => { t.hidden = true; }, 9000);
}
const notice = n => n ? h('div', { class: 'notice', role: 'status' }, n) : null;
function ring(score) {
  const r = 22, c = 2 * Math.PI * r;
  return h('div', { class: 'ring', role: 'img', 'aria-label': `Overall fit ${pct(score)} percent` },
    svg('svg', { width: 54, height: 54, viewBox: '0 0 54 54' },
      svg('circle', { cx: 27, cy: 27, r, fill: 'none', stroke: 'var(--line)', 'stroke-width': 5 }),
      svg('circle', { cx: 27, cy: 27, r, fill: 'none', stroke: 'var(--brand)', 'stroke-width': 5, 'stroke-linecap': 'round', 'stroke-dasharray': `${c * Math.max(0, Math.min(1, score))} ${c}` })),
    h('b', null, pct(score) + '%'));
}
function sparkline(temps, month) {
  if (!temps || temps.length !== 12) return null;
  const min = Math.min(...temps), max = Math.max(...temps), W = 240, H = 34, rng = (max - min) || 1;
  const pts = temps.map((t, i) => [4 + i * ((W - 8) / 11), H - 4 - ((t - min) / rng) * (H - 10)]);
  const s = svg('svg', { class: 'spark', viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Monthly average temperature ${min} to ${max} degrees Celsius` },
    svg('polyline', { points: pts.map(p => p.join(',')).join(' '), fill: 'none', stroke: 'var(--muted)', 'stroke-width': 1.6 }));
  if (month) s.append(svg('circle', { cx: pts[month - 1][0], cy: pts[month - 1][1], r: 4, fill: 'var(--brand)' }));
  return s;
}
const sourceChips = urls => h('div', { class: 'sources' }, (urls || []).map(safeUrl).filter(Boolean).map(u =>
  h('a', { class: 'src', href: u, target: '_blank', rel: 'noopener noreferrer' }, new URL(u).hostname.replace(/^www\./, ''))));

// ------------------------------------------------------------------ citations, evidence, retrieval explainer
function citeText(text, evidence) {
  const byId = Object.fromEntries((evidence || []).map(e => [e.id, e]));
  const out = [], src = String(text || ''), re = /\[(E\d+)\]/g; let last = 0, m;
  while ((m = re.exec(src)) !== null) {
    if (m.index > last) out.push(src.slice(last, m.index).replace(/\s+$/, ' '));
    const e = byId[m[1]];
    if (e) {
      const url = safeUrl(e.url), tip = `${e.label}: ${e.text}`;
      out.push(url ? h('a', { class: 'cite', href: url, target: '_blank', rel: 'noopener noreferrer', title: tip }, m[1].slice(1))
                   : h('span', { class: 'cite', tabindex: '0', title: tip }, m[1].slice(1)));
    }
    last = re.lastIndex;
  }
  if (last < src.length) out.push(src.slice(last));
  return out;
}
function host(u) { try { return new URL(u).hostname.replace(/^www\./, ''); } catch (_) { return ''; } }
function evidencePanel(r) {
  const ev = r.evidence || []; if (!ev.length) return null;
  return h('details', { class: 'evidence' }, h('summary', null, `Evidence (${ev.length})`),
    h('ol', { class: 'ev-list' }, ev.map(e => {
      const url = safeUrl(e.url), meta = [url ? h('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, host(url)) : null,
        e.fetched_at ? `fetched ${String(e.fetched_at).slice(0, 10)}` : null, e.license || null].filter(Boolean);
      return h('li', { id: `ev-${r.id}-${e.id}` }, h('b', null, `[${e.id.slice(1)}] ${e.label}`), h('div', { class: 'ev-text' }, e.text),
        meta.length ? h('div', { class: 'ev-meta' }, meta.flatMap((x, i) => i ? [' · ', x] : [x])) : null);
    })));
}
function verifyBadge(meta) {
  if (!meta) return null;
  return meta.mode === 'llm'
    ? h('span', { class: 'vbadge llm', title: 'Every sentence cites evidence and every number was found in it' }, '✓ citations and numbers checked')
    : h('span', { class: 'vbadge template', title: 'The AI text failed verification or was unavailable, so this was assembled directly from the sources' }, 'assembled from sources');
}
function HowISearched(rt) {
  if (!rt) return null;
  const f = rt.filters || {}, ood = rt.ood || {};
  const plan = rt.plan_source === 'llm' ? 'AI-expanded queries' : rt.plan_source === 'rules' ? 'rule-based query expansion' : 'a single query';
  const dropped = rt.dropped || [];
  return h('details', { class: 'how card' }, h('summary', null, 'How I searched'),
    h('div', { class: 'how-body' },
      h('p', null, `I used ${plan}${rt.hyde ? ' plus a hypothetical-guide search' : ''}, then fused ${(rt.queries || []).length} result lists by rank.`),
      h('ul', null, (rt.queries || []).map(q => h('li', null, q))),
      h('p', { class: 'muted' }, [f.max_daily_usd ? `Budget ceiling ${money(f.max_daily_usd)} per person per day. ` : '', f.excluded ? `${f.excluded} excluded by you. ` : '', rt.reranked ? 'Reranked by a relevance model. ' : ''].join('') || 'No extra filters applied.'),
      dropped.length ? h('div', null, h('b', null, 'Filtered out'), h('ul', null, dropped.map(d => h('li', null, `${d.id}: ${d.reason}`)))) : null,
      ood.level && ood.level !== 'ok' ? h('p', { class: 'err' }, `Match confidence: ${String(ood.level).replace(/_/g, ' ')}`) : null));
}

// ------------------------------------------------------------------ views
function Landing() {
  const ta = h('textarea', { id: 'q', placeholder: 'Describe your trip: when, how long, budget, what you love…', 'aria-label': 'Describe your trip', maxlength: 1500 });
  const go = () => { const q = ta.value.trim(); if (q.length < 3) return toast('Tell me a little about the trip first.', null); startTrip(q); };
  ta.addEventListener('keydown', e => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') go(); });
  return h('section', { class: 'hero' },
    h('h1', null, 'Find where to go next.'),
    h('p', { class: 'lead' }, 'Tell me about your trip. I research climate, cost and fit for real destinations, show my reasoning, and let you steer every step before anything is final.'),
    h('div', { class: 'composer' }, ta,
      h('div', { class: 'row' }, h('div', { class: 'chips' }, EXAMPLES.map(x => h('button', { type: 'button', class: 'chip', onclick: () => { ta.value = x; ta.focus(); } }, x.length > 44 ? x.slice(0, 42) + '…' : x))),
        h('button', { id: 'go', class: 'primary', type: 'button', onclick: go }, 'Find destinations'))),
    h('p', { class: 'muted', style: 'margin-top:14px;font-size:13px' }, 'Climate from Open-Meteo, guides from Wikivoyage, places from OpenStreetMap, rates from the ECB. Estimated costs exclude flights.'));
}
async function startTrip(query) {
  try {
    const r = await (await api('/api/trips', { method: 'POST', body: JSON.stringify({ title: query.slice(0, 80) }) })).json();
    S.tripId = r.trip_id; S.snap = { status: null };
    await stream(S.tripId, { query });
  } catch (e) { toast(e.message, null); }
}
function renderWorking() {
  const v = $('#view'); v.replaceChildren(h('section', { class: 'hero' }, h('h2', null, 'Working on it…'),
    h('div', { class: 'card', 'aria-live': 'polite' }, h('ul', { id: 'steps', class: 'steps' }, stepItems()),
      h('p', { id: 'progress-msg', class: 'muted', style: 'margin-top:10px' }, S.progressMsg)),
    h('div', { class: 'stack', style: 'margin-top:16px' }, h('div', { class: 'skeleton' }), h('div', { class: 'skeleton' }), h('div', { class: 'skeleton' }))));
}
function Blocked(b) {
  return h('section', { class: 'hero' }, h('h2', null, 'I can’t help with that one'), h('div', { class: 'card' }, h('p', null, b.reason || 'That request is outside what I can do.'),
    h('button', { class: 'primary', type: 'button', onclick: newTrip }, 'Describe a trip')));
}
function Failed() {
  return h('section', { class: 'hero' }, h('h2', null, 'A step didn’t finish'), h('div', { class: 'card' },
    h('p', null, 'Your progress is saved. You can retry from where it stopped.'),
    h('button', { class: 'primary', type: 'button', onclick: () => stream(S.tripId, { retry: true }) }, 'Retry')));
}
function Clarify(p) {
  const fields = {};
  const inputs = p.questions.map(q => {
    let el;
    if (q.field === 'month') el = h('select', { id: 'f-month' }, h('option', { value: '' }, 'Choose…'), MONTHS.map((m, i) => h('option', { value: i + 1 }, m)));
    else el = h('input', { id: 'f-' + q.field, type: 'number', min: 1, step: 'any', placeholder: q.field === 'budget_total_usd' ? 'e.g. 2500' : 'e.g. 7' });
    fields[q.field] = el;
    return h('div', null, h('label', { for: el.id }, q.question), el);
  });
  const extra = h('textarea', { id: 'f-text', placeholder: 'Anything else I should know? (optional)', style: 'min-height:60px' });
  const submit = () => {
    const out = {}; for (const [k, el] of Object.entries(fields)) if (el.value !== '') out[k] = Number(el.value);
    if (extra.value.trim()) out.text = extra.value.trim();
    if (!Object.keys(out).length) return toast('Answer at least one question.', null);
    stream(S.tripId, { resume: out });
  };
  return h('section', { class: 'hero' }, h('h2', null, 'A few quick questions'), notice(S.snap.notice),
    h('div', { class: 'card' }, h('p', { class: 'muted' }, 'I need these to match climate and cost properly.'),
      h('div', { class: 'field-grid' }, inputs), h('label', { for: 'f-text' }, 'Notes'), extra,
      h('div', { class: 'actions' }, h('button', { class: 'primary', type: 'button', onclick: submit }, 'Continue'))));
}
function DestCard(r, i, month, vmeta) {
  const ms = r.month_stats;
  const bars = [['Climate', r.parts.climate], ['Budget', r.parts.budget], ['Interests', r.parts.interests]].map(([n, v]) =>
    h('div', { class: 'bar' }, n, h('div', { class: 'track', role: 'img', 'aria-label': `${n} ${pct(v)} percent` }, h('div', { class: 'fill', style: `width:${pct(v)}%` })), pct(v) + '%'));
  const card = h('article', { class: 'card dest', id: 'd-' + r.id, 'data-id': r.id },
    h('div', { class: 'rank', 'aria-hidden': 'true' }, i + 1),
    h('div', null,
      h('div', { class: 'dest-head' }, h('div', null, h('h3', null, r.name), h('div', { class: 'country' }, r.country)), ring(r.score)),
      h('div', { class: 'tags' }, r.tags.slice(0, 6).map(t => h('span', { class: 'tag' }, t))),
      h('div', { class: 'facts' },
        h('div', { class: 'fact' }, h('b', null, ms ? ms.temp_mean_c + '°C' : 'n/a'), h('span', null, 'avg in ' + (month ? MONTHS[month - 1] : 'month'))),
        h('div', { class: 'fact' }, h('b', null, ms ? String(ms.rainy_days) : 'n/a'), h('span', null, 'rainy days')),
        h('div', { class: 'fact' }, h('b', null, money(r.est_trip_cost_usd)), h('span', null, 'est. trip cost'))),
      sparkline(r.climate_monthly, month), h('div', { class: 'bars' }, bars),
      h('p', { class: 'why' }, citeText(r.explanation, r.evidence), ' ', verifyBadge(vmeta)),
      evidencePanel(r),
      r.gaps && r.gaps.length ? h('div', { class: 'gaps' }, 'Data gaps: ' + r.gaps.join('; ')) : null,
      sourceChips(r.sources),
      h('div', { class: 'actions' },
        h('button', { class: 'primary', type: 'button', onclick: () => stream(S.tripId, { resume: { action: 'approve', destination_id: r.id } }) }, 'Plan this trip'),
        h('button', { class: 'danger', type: 'button', onclick: () => stream(S.tripId, { resume: { action: 'exclude', destination_ids: [r.id] } }) }, 'Not for me'))));
  card.addEventListener('mouseenter', () => highlight(r.id, true)); card.addEventListener('mouseleave', () => highlight(r.id, false));
  return card;
}
function Shortlist(p) {
  const month = (p.profile || {}).month, w = p.weights || { climate: .35, budget: .3, interests: .35 };
  const sliders = {}, rows = [['climate', 'Climate'], ['budget', 'Budget'], ['interests', 'Interests']].map(([k, label]) => {
    const inp = h('input', { type: 'range', min: 0, max: 10, step: 1, value: Math.round((w[k] || 0) * 10), 'aria-label': label + ' weight' });
    const out = h('span', null, inp.value); inp.addEventListener('input', () => { out.textContent = inp.value; });
    sliders[k] = inp; return h('div', { class: 'slider' }, label, inp, out);
  });
  const rerank = () => { const wt = Object.fromEntries(Object.entries(sliders).map(([k, i]) => [k, Number(i.value)])); if (!Object.values(wt).some(x => x > 0)) return toast('Give at least one factor some weight.', null); stream(S.tripId, { resume: { action: 'reweight', weights: wt } }); };
  const note = h('textarea', { id: 'refine', placeholder: 'e.g. “somewhere cooler”, “less touristy”, “add hiking”', style: 'min-height:64px' });
  const refine = () => { if (!note.value.trim()) return toast('Write what you’d like to change.', null); stream(S.tripId, { resume: { action: 'refine', feedback: note.value.trim() } }); };
  const pr = p.profile || {};
  const profile = h('div', { class: 'profile' }, [pr.month ? MONTHS[pr.month - 1] : null, pr.duration_days ? pr.duration_days + ' days' : null,
    pr.budget_total_usd ? money(pr.budget_total_usd) + ' total' : null, pr.travelers > 1 ? pr.travelers + ' travelers' : null, ...(pr.interests || [])].filter(Boolean).map(x => h('span', { class: 'pill' }, x)));
  const view = h('section', null, h('h2', null, 'Your shortlist'), notice(p.notice), HowISearched(p.retrieval),
    h('p', { class: 'muted' }, 'Ranked by a transparent score (climate, budget, interests). Change the weights, exclude a place, or tell me what to adjust. Nothing is final yet.'),
    h('div', { class: 'grid-2' },
      h('div', { class: 'stack' }, p.ranked.length ? p.ranked.map((r, i) => DestCard(r, i, month, (p.explanation_meta || {})[r.id])) : h('div', { class: 'card' }, 'No destinations left. Try refining your request.')),
      h('aside', { class: 'sticky stack' }, h('div', { id: 'map', role: 'img', 'aria-label': 'Map of the shortlisted destinations' }),
        h('div', { class: 'card' }, h('h3', null, 'Your trip'), profile),
        h('div', { class: 'card' }, h('h3', null, 'What matters most'), rows, h('div', { class: 'actions' }, h('button', { type: 'button', onclick: rerank }, 'Re-rank'))),
        h('div', { class: 'card' }, h('h3', null, 'Refine with a note'), note,
          h('div', { class: 'actions' }, h('button', { type: 'button', onclick: refine }, 'Update search'), h('span', { class: 'muted' }, p.refinements_left + ' refinements left'))))));
  requestAnimationFrame(() => initMap(p.ranked));
  return view;
}
function initMap(ranked) {
  const el = $('#map'); if (!el || !window.L) { if (el) el.hidden = true; return; }
  if (S.map) { S.map.remove(); S.map = null; }
  S.markers = {}; S.map = L.map(el, { scrollWheelZoom: false });
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 12, attribution: '© OpenStreetMap contributors' }).addTo(S.map);
  const pts = ranked.map((r, i) => { const m = L.circleMarker([r.lat, r.lon], { radius: 9, color: '#0d9488', weight: 2, fillOpacity: .8 }).addTo(S.map);
    m.bindTooltip(`${i + 1}. ${r.name}`); m.on('click', () => { const c = $('#d-' + r.id); if (c) c.scrollIntoView({ behavior: 'smooth', block: 'center' }); }); S.markers[r.id] = m; return [r.lat, r.lon]; });
  if (pts.length) S.map.fitBounds(pts, { padding: [28, 28], maxZoom: 6 }); else S.map.setView([20, 0], 1);
}
function highlight(id, on) { const m = S.markers[id]; if (m) m.setStyle({ radius: on ? 13 : 9, fillOpacity: on ? 1 : .8 }); }

function ItineraryBody(it, sources) {
  return h('div', { class: 'stack' },
    h('div', { class: 'card' }, h('h2', null, `${it.destination_name}, ${it.country || ''}`.replace(/, $/, '')), h('p', null, it.summary),
      h('div', { class: 'kpis' }, h('div', { class: 'fact' }, h('b', null, String(it.days.length)), h('span', null, 'days planned')),
        h('div', { class: 'fact' }, h('b', null, money(it.estimated_cost_usd)), h('span', null, 'indicative cost')),
        it.fx_rate && it.currency ? h('div', { class: 'fact' }, h('b', null, `1 USD = ${it.fx_rate} ${it.currency}`), h('span', null, 'ECB reference rate')) : null),
      h('p', { class: 'muted' }, it.cost_note),
      it.unverified_places_removed ? h('p', { class: 'muted' }, `${it.unverified_places_removed} place name(s) removed because they could not be verified against map data.`) : null),
    it.days.map(d => h('article', { class: 'card day' }, h('div', { class: 'daynum' }, d.day),
      h('div', null, h('h3', null, d.title), ['morning', 'afternoon', 'evening'].filter(k => d[k]).map(k => h('div', { class: 'slot' }, h('b', null, k), h('span', null, d[k]))),
        d.places_used && d.places_used.length ? h('div', { class: 'tags' }, d.places_used.map(x => safeUrl((it.attraction_links || {})[x]) ? h('a', { class: 'tag', href: safeUrl(it.attraction_links[x]), target: '_blank', rel: 'noopener noreferrer' }, x) : h('span', { class: 'tag' }, x))) : null))),
    (it.packing && it.packing.length) || (it.tips && it.tips.length) ? h('div', { class: 'card' },
      it.packing && it.packing.length ? [h('h3', null, 'Pack'), h('div', { class: 'tags' }, it.packing.map(x => h('span', { class: 'tag' }, x)))] : null,
      it.tips && it.tips.length ? [h('h3', { style: 'margin-top:10px' }, 'Tips'), h('ul', null, it.tips.map(x => h('li', null, x)))] : null) : null,
    h('div', { class: 'card' }, h('h3', null, 'Sources'), sourceChips(sources)));
}
function ItineraryReview(p) {
  const fb = h('textarea', { id: 'fb', placeholder: 'e.g. “more food experiences”, “slower pace”, “add a day trip”', style: 'min-height:64px' });
  const revise = () => { if (!fb.value.trim()) return toast('Write what you’d like changed.', null); stream(S.tripId, { resume: { action: 'revise', feedback: fb.value.trim() } }); };
  return h('section', null, h('h2', null, 'Review your itinerary'), notice(p.notice),
    h('div', { class: 'grid-2' }, ItineraryBody(p.itinerary, p.sources),
      h('aside', { class: 'sticky stack' }, h('div', { class: 'card' }, h('h3', null, 'Your decision'),
        h('p', { class: 'muted' }, 'Approve to save this plan, or ask for changes. I will not finalize anything without you.'),
        h('div', { class: 'actions' }, h('button', { class: 'primary', type: 'button', onclick: () => stream(S.tripId, { resume: { action: 'approve' } }) }, 'Approve and save')),
        h('label', { for: 'fb', style: 'margin-top:14px' }, 'Request changes'), fb,
        h('div', { class: 'actions' }, h('button', { type: 'button', onclick: revise }, 'Revise'), h('span', { class: 'muted' }, p.revisions_left + ' revisions left')),
        h('div', { class: 'actions' }, h('button', { class: 'ghost', type: 'button', onclick: () => stream(S.tripId, { resume: { action: 'back' } }) }, '← Back to shortlist'))))));
}
function toMarkdown(it, sources) {
  const L = [`# ${it.destination_name}, ${it.country || ''}`, '', it.summary, '', `Indicative cost: ${money(it.estimated_cost_usd)} (${it.cost_note})`, ''];
  it.days.forEach(d => { L.push(`## Day ${d.day}: ${d.title}`); ['morning', 'afternoon', 'evening'].forEach(k => { if (d[k]) L.push(`- **${k}**: ${d[k]}`); }); L.push(''); });
  if (it.packing && it.packing.length) L.push('## Pack', ...it.packing.map(x => `- ${x}`), '');
  if (it.tips && it.tips.length) L.push('## Tips', ...it.tips.map(x => `- ${x}`), '');
  L.push('## Sources', ...(sources || []).map(x => `- ${x}`)); return L.join('\n');
}
function Final(s) {
  const dl = () => { const a = h('a', { href: URL.createObjectURL(new Blob([toMarkdown(s.itinerary, s.sources)], { type: 'text/markdown' })), download: `wayfinder-${s.itinerary.destination_id}.md` }); document.body.append(a); a.click(); a.remove(); };
  return h('section', null, h('div', { class: 'banner', role: 'status' }, h('b', null, '✓ Plan saved'), h('span', { class: 'muted' }, 'Approved by you. You can find it under My trips.')),
    ItineraryBody(s.itinerary, s.sources),
    h('div', { class: 'actions', style: 'margin-top:14px' }, h('button', { class: 'primary', type: 'button', onclick: dl }, 'Download Markdown'),
      h('button', { type: 'button', onclick: () => window.print() }, 'Print'), h('button', { type: 'button', onclick: newTrip }, 'Plan another trip')));
}
function render() {
  const v = $('#view'), s = S.snap; v.replaceChildren();
  if (S.map) { S.map.remove(); S.map = null; }
  if (!S.tripId || !s || (!s.pending && !s.status && !s.blocked && !s.failed)) return v.append(Landing());
  if (s.blocked) return v.append(Blocked(s.blocked));
  const p = s.pending;
  if (p && p.type === 'clarify') v.append(Clarify(p));
  else if (p && p.type === 'review_shortlist') v.append(Shortlist(p));
  else if (p && p.type === 'review_itinerary') v.append(ItineraryReview(p));
  else if (s.status === 'completed' && s.itinerary) v.append(Final(s));
  else if (s.failed) v.append(Failed());
  else v.append(Landing());
  v.focus({ preventScroll: true }); window.scrollTo({ top: 0 });
}
function newTrip() { S.tripId = null; S.snap = null; render(); }

// ------------------------------------------------------------------ trips drawer, theme, login, boot
async function openTrips() {
  const d = $('#drawer'), list = $('#drawer-list'); d.hidden = false; list.replaceChildren(h('p', { class: 'muted' }, 'Loading…'));
  try {
    const trips = await (await api('/api/trips')).json();
    list.replaceChildren(...(trips.length ? trips.map(t => h('button', { type: 'button', class: 'trip', onclick: () => loadTrip(t.id) },
      h('b', null, t.title || 'Untitled trip'), h('br'), h('small', null, `${t.status} · ${String(t.updated_at || '').slice(0, 10)}`))) : [h('p', { class: 'muted' }, 'No trips yet.')]));
  } catch (e) { list.replaceChildren(h('p', { class: 'err' }, e.message)); }
}
async function loadTrip(id) {
  $('#drawer').hidden = true;
  try { const d = await (await api('/api/trips/' + id)).json(); S.tripId = id; S.snap = d.state; render(); } catch (e) { toast(e.message, null); }
}
function applyTheme(t) { document.documentElement.dataset.theme = t; localStorage.setItem('wf_theme', t); }
function renderBadges() {
  const c = S.cfg, b = $('#badges'); if (!c) return;
  b.replaceChildren(...[c.llm === 'demo' ? h('span', { class: 'badge demo', title: 'Offline demo: fake model and fixture data' }, 'Demo mode') : h('span', { class: 'badge' }, c.llm.split('/').pop()),
    h('span', { class: 'badge' }, c.database), h('span', { class: 'badge' }, 'tools: ' + c.tools)]);
}
async function boot() {
  applyTheme(localStorage.getItem('wf_theme') || 'auto');
  $('#btn-theme').addEventListener('click', () => { const cur = document.documentElement.dataset.theme; applyTheme(cur === 'dark' ? 'light' : 'dark'); });
  $('#btn-new').addEventListener('click', newTrip);
  $('#btn-trips').addEventListener('click', openTrips);
  $('#drawer-close').addEventListener('click', () => { $('#drawer').hidden = true; });
  $('#login-form').addEventListener('submit', async e => {
    e.preventDefault();
    try {
      const r = await fetch('/api/login', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ password: $('#login-pw').value }) });
      if (!r.ok) { $('#login-err').textContent = 'Wrong password.'; return; }
      S.token = (await r.json()).token; sessionStorage.setItem('wf_token', S.token); $('#login-err').textContent = '';
      const d = $('#login'); if (d.close) d.close(); else d.removeAttribute('open'); if (loginResolve) loginResolve();
    } catch (_) { $('#login-err').textContent = 'Could not reach the server.'; }
  });
  try { S.cfg = await (await fetch('/api/config')).json(); renderBadges(); } catch (_) { /* badges are optional */ }
  render();
}
window.__wf = { S, render, h, toMarkdown };   // test hook
boot();
})();
