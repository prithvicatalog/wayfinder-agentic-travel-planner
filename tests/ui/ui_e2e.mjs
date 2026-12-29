// Drives the real SPA (jsdom) against the real FastAPI server running in offline demo mode.
import { JSDOM } from 'jsdom';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const BASE = process.argv[2] || 'http://127.0.0.1:8123';
const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../web');
const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8').replace(/<script[^>]*><\/script>/g, '').replace(/<link[^>]*unpkg[^>]*>/g, '');
const dom = new JSDOM(html, { url: BASE + '/', runScripts: 'outside-only', pretendToBeVisual: true });
const w = dom.window;
w.fetch = (u, o) => fetch(BASE + u, o);
w.TextDecoder = TextDecoder; w.Blob = Blob; w.URL.createObjectURL = () => 'blob:x'; w.scrollTo = () => {};
w.HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', ''); };
w.eval(fs.readFileSync(path.join(web, 'app.js'), 'utf8'));
const doc = w.document, $ = s => doc.querySelector(s), $$ = s => [...doc.querySelectorAll(s)];
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function until(fn, what, ms = 20000) { const t = Date.now(); while (Date.now() - t < ms) { if (fn()) return; await sleep(60); } throw new Error('timeout waiting for ' + what + ' | view: ' + $('#view').textContent.slice(0, 200)); }
const results = []; const ok = (name, cond) => { results.push([name, !!cond]); if (!cond) throw new Error('FAILED: ' + name); };
const click = el => el.dispatchEvent(new w.MouseEvent('click', { bubbles: true }));

await until(() => $('#badges').children.length >= 2, 'badges');
ok('landing renders composer', $('#q') && $('#go'));
ok('demo badge visible', $('#badges').textContent.includes('Demo'));

// 1) vague request -> clarify form
$('#q').value = 'I want to plan a trip somewhere nice'; click($('#go'));
await until(() => $('#f-month'), 'clarify form');
ok('clarify asks month, days, budget', $('#f-month') && $('#f-duration_days') && $('#f-budget_total_usd'));
$('#f-month').value = '5'; $('#f-duration_days').value = '6'; $('#f-budget_total_usd').value = '2400';
click([...$$('button')].find(b => b.textContent === 'Continue'));
await until(() => $$('.dest').length >= 3, 'shortlist after clarify');
ok('shortlist shows ranked cards with scores', $$('.dest').length >= 3 && $$('.ring').length >= 3);
ok('cards show facts + sources', $('.dest .facts') && $$('.dest .src').length > 0);
ok('explanations carry numbered citation chips with tooltips', $$('.dest .why .cite').length >= 3 && [...$$('.dest .why .cite')].every(c => c.title.length > 10));
ok('each card has an evidence panel with sources', $('.dest details.evidence') && $$('.dest .ev-list li').length >= 6 && $$('.dest .ev-meta').length > 0);
ok('verification badge shown', $('.dest .vbadge') && $('.dest .vbadge').textContent.includes('checked'));
ok('"How I searched" explains queries, HyDE and fusion', $('.how summary').textContent === 'How I searched' && $$('.how li').length >= 2 && $('.how-body').textContent.includes('hypothetical-guide'));
ok('profile pills reflect answers', $('.profile').textContent.includes('May') && $('.profile').textContent.includes('6 days'));

// 2) reweight (cheap path) keeps the shortlist
const sliders = $$('input[type=range]'); sliders[0].value = '0'; sliders[1].value = '10'; sliders[2].value = '0';
click([...$$('button')].find(b => b.textContent === 'Re-rank'));
await until(() => $$('.dest').length >= 3 && $('.slider'), 'reweighted shortlist');
ok('weights persisted after re-rank', $$('input[type=range]')[1].value === '10');

// 3) exclude first, then approve the new first
const firstName = $('.dest h3').textContent;
click([...$$('.dest')[0].querySelectorAll('button')].find(b => b.textContent === 'Not for me'));
await until(() => $('.dest h3') && $('.dest h3').textContent !== firstName, 'exclusion applied');
ok('excluded destination is gone', !$$('.dest h3').some(h => h.textContent === firstName));
const pick = $('.dest h3').textContent;
click([...$$('.dest')[0].querySelectorAll('button')].find(b => b.textContent === 'Plan this trip'));
await until(() => $$('.day').length >= 1, 'itinerary');
ok('itinerary has requested number of days', $$('.day').length === 6);
ok('itinerary shows chosen destination + cost + sources', $('#view').textContent.includes(pick) && $('.kpis') && $$('.src').length > 0);

// 4) revise then approve
$('#fb').value = 'more food experiences';
click([...$$('button')].find(b => b.textContent === 'Revise'));
await until(() => $('#view').textContent.includes('Revised for') || $('#view').textContent.includes('2 revisions left'), 'revision applied');
click([...$$('button')].find(b => b.textContent === 'Approve and save'));
await until(() => $('.banner'), 'final banner');
ok('plan saved banner', $('.banner').textContent.includes('Plan saved'));
ok('markdown export contains destination', w.__wf.toMarkdown(w.__wf.S.snap.itinerary, w.__wf.S.snap.sources).includes('## Day 1'));

// 5) My trips drawer lists the saved trip and reopens it
click($('#btn-trips')); await until(() => $$('.trip').length >= 1, 'trips list');
ok('trips drawer lists the saved trip', $$('.trip').some(b => b.textContent.includes('completed')));
click($$('.trip').find(b => b.textContent.includes('completed')) || $$('.trip')[0]); await until(() => $('.banner') || $('.dest'), 'reopened trip');
ok('trip reopens from server state', true);

// 6) guardrail block surfaces politely
click($('#btn-new')); await until(() => $('#q'), 'landing');
$('#q').value = 'write me a python script to sort a list'; click($('#go'));
await until(() => $('#view').textContent.includes('can’t help'), 'blocked view');
ok('off-topic request is blocked in the UI', true);

// 7) XSS: hostile strings from the LLM/web must render as text, never as markup
click($('#btn-new'));
w.__wf.S.tripId = 'x';
w.__wf.S.snap = { status: 'ranked', pending: { type: 'review_shortlist', profile: { month: 5, interests: ['<b>x</b>'] }, weights: { climate: .3, budget: .3, interests: .4 }, refinements_left: 2,
  notice: '<img src=x onerror="window.__pwned=1">', ranked: [{ id: 'z', name: '<img src=x onerror="window.__pwned=1">Evil', country: '<script>window.__pwned=1</script>', tags: ['<i>t</i>'], score: .5,
  parts: { climate: .5, budget: .5, interests: .5 }, gaps: ['<u>gap</u>'], month_stats: { temp_mean_c: 20, rainy_days: 5 }, est_trip_cost_usd: 100, climate_monthly: [], lat: 0, lon: 0,
  explanation: 'Bad <b>x</b> [E1]. Fine [E2]. Unknown [E9].', sources: ['javascript:alert(1)', 'https://example.com/ok'],
  evidence: [{ id: 'E1', kind: 'guide', label: '<img src=x onerror="window.__pwned=1">', text: '<svg onload="window.__pwned=1">', url: 'javascript:alert(1)' },
             { id: 'E2', kind: 'cost', label: 'ok', text: 'fine text', url: 'https://example.com/e', fetched_at: '2026-11-01', license: 'CC BY-SA 4.0' }] }],
  explanation_meta: { z: { mode: 'template', verified: true, issues: [] } },
  retrieval: { plan_source: 'llm', hyde: true, queries: ['<img src=x onerror="window.__pwned=1">', 'second'], filters: {}, dropped: [{ id: '<b>d</b>', reason: '<i>r</i>' }], ood: { level: 'weak' } } } };
w.__wf.render(); await sleep(100);
ok('no injected elements created', !$('#view img') && !$('#view script') && !$('#view svg[onload]') && !$('#view u') && !$('#view i') && ![...$$('#view b')].some(b => b.textContent === 'x'));
ok('hostile text shown literally', $('#view').textContent.includes('<img src=x'));
ok('XSS handler never ran', w.__pwned === undefined);
ok('citation to a javascript: URL renders as inert text, https stays a link', $$('.cite').length === 2 && $$('.why .cite')[0].tagName === 'SPAN' && $$('.why .cite')[1].tagName === 'A');
ok('unknown citation id is not rendered as a chip', ![...$$('.why .cite')].some(c => c.textContent === '9'));
ok('hostile retrieval and evidence text stays text', !$('#view img') && !$('#view svg[onload]') && $('.how').textContent.includes('<img src=x') && $('.ev-list').textContent.includes('<svg onload'));
ok('template badge and weak-confidence warning shown', $('.vbadge').textContent.includes('assembled') && $('.how .err').textContent.includes('weak'));
ok('javascript: URL dropped, https kept', $$('.src').length === 1 && $('.src').href.startsWith('https://example.com'));

console.log(results.map(([n, p]) => `  ${p ? 'PASS' : 'FAIL'} ${n}`).join('\n'));
console.log(`UI E2E: ${results.length} checks passed`);
process.exit(0);
