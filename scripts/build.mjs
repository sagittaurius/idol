// Builds data/block.json for the YouTube K-Pop Filter userscript.
//
// Inputs  (data/):
//   manual-en.txt  hand-written regex fragments, one per line, merged as-is
//   manual-ko.txt  same, Hangul
//   context.json   { token: [context words] } — edited by hand only, wins over auto-generated context
//   reviewed.json  { lowercase name: true = ambiguous | false = safe } — model verdict cache, hand-editable
// Outputs (data/):
//   block.json     { updated, en, ko, context } — what the userscript fetches
//                    en/ko   safe names, blocked on their own
//                    context ambiguous idol names tied to their group names (auto) + context.json (manual)
//   review.json    ambiguous names with nothing to tie to (group names, idols without a group)
//                  → add them to context.json with group names or keywords
//   reviewed.json  updated cache

import fs from 'node:fs';
import path from 'node:path';

const DATASET_URL = 'https://raw.githubusercontent.com/castdrian/kdapi/refs/heads/dev/data/dataset.json';
// Alias that follows Google's newest Flash release, so retirements don't break the build.
const MODEL = 'gemini-3.1-flash-lite';
const MODEL_URL = `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent`;
const BATCH_SIZE = 200;
const MAX_REQUESTS = Number(process.env.MAX_REQUESTS ?? 200); // stay under the free daily quota
const REQUEST_GAP_MS = 13000;                                  // ≤ 10 requests/min
const MAX_LEN = 40;
const DATA = 'data';

// The userscript matches these with dedicated boundary rules.
const SCRIPT_HANDLED = new Set(['ive', '&team']);

const HANGUL = /[가-힣]/;

// --------------------------------------------------
// IO
// --------------------------------------------------
async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} → ${res.status}`);
  return res.json();
}

const dataPath = name => path.join(DATA, name);
const readJSON = name => JSON.parse(fs.readFileSync(dataPath(name), 'utf8'));
const writeJSON = (name, value) => fs.writeFileSync(dataPath(name), JSON.stringify(value, null, 2) + '\n');

function readLines(name) {
  return fs.readFileSync(dataPath(name), 'utf8').split('\n').map(l => l.trim()).filter(Boolean);
}

// --------------------------------------------------
// Validation of hand-edited inputs
// --------------------------------------------------
function assertManual(name, fragments) {
  for (const f of fragments) {
    if (SCRIPT_HANDLED.has(f)) throw new Error(`${name}: "${f}" is handled by the userscript, remove it`);
    new RegExp(f); // throws on an invalid fragment
  }
}

function assertContext(context) {
  for (const [token, words] of Object.entries(context)) {
    if (token !== token.toLowerCase()) throw new Error(`context.json: key "${token}" must be lowercase`);
    if (!Array.isArray(words) || !words.length || !words.every(w => typeof w === 'string' && w)) {
      throw new Error(`context.json: "${token}" must map to a non-empty array of strings`);
    }
  }
}

function assertReviewed(reviewed) {
  for (const [name, verdict] of Object.entries(reviewed)) {
    if (typeof verdict !== 'boolean') throw new Error(`reviewed.json: "${name}" must be true or false`);
  }
}

// --------------------------------------------------
// Candidates
// --------------------------------------------------
function normalize(raw) {
  if (typeof raw !== 'string') return null;
  const n = raw.normalize('NFC').trim().replace(/\s+/g, ' '); // kdapi has NFD Hangul; the model answers in NFC
  if (!n || n.length > MAX_LEN) return null;
  if (!/\p{L}/u.test(n)) return null;                 // "+", "257", "1/N"
  if (n.length === 1 && !HANGUL.test(n)) return null;  // "y"; keep "뷔"
  return n;
}

// Map<lowercase name, { name, isGroup, groups: Set<string> }>
// groups = lowercase English + Korean names of every group that an idol with this name belongs to.
function collectCandidates(groups, idols) {
  const groupById = new Map(groups.map(g => [g.id, g]));
  const out = new Map();
  const add = (raw, isGroup, memberOf = []) => {
    const name = normalize(raw);
    if (!name) return;
    const key = name.toLowerCase();
    if (SCRIPT_HANDLED.has(key)) return;
    if (!out.has(key)) out.set(key, { name, isGroup: false, groups: new Set() });
    const candidate = out.get(key);
    candidate.isGroup ||= isGroup;
    memberOf.forEach(g => candidate.groups.add(g));
  };
  for (const g of groups) {
    add(g.name, true);
    add(g.names?.korean, true);
  }
  for (const i of idols) {
    const memberOf = (i.groups ?? [])
      .flatMap(ref => [ref.name, groupById.get(ref.id)?.names?.korean])
      .map(normalize)
      .filter(Boolean)
      .map(n => n.toLowerCase());
    add(i.name, false, memberOf);
    add(i.names?.korean, false, memberOf);
  }
  return out;
}

// Ambiguous idol names are tied to the groups they belong to.
// Ambiguous group names and idols without a group have nothing to tie to → review.json.
function autoContext(candidates, reviewed) {
  const out = {};
  for (const [key, c] of candidates) {
    if (reviewed[key] !== true || c.isGroup) continue;
    const words = [...c.groups].filter(g => g !== key).sort(); // a name tied to itself would block on its own
    if (words.length) out[key] = words;
  }
  return out;
}

// --------------------------------------------------
// Model review
// --------------------------------------------------
const PROMPT = `You review names of K-pop groups and idols, given as a JSON object that maps a number to a name. A userscript hides a YouTube video when its title or channel contains one of these names as a whole word or phrase, so a name that also appears in videos unrelated to K-pop would hide those videos by mistake.
Judge each name as a whole, never a part of it ("Kim Ahyun" is not "Kim").
Flag a name as ambiguous only when a normal YouTube video that has nothing to do with K-pop could plausibly contain it: an ordinary English or Korean word or phrase, a common given name or surname, a place, a brand or product, a unit or technical term, or a name shared with a well-known non-K-pop artist, character or show.
Do not flag a name just because it is short, contains digits, or contains punctuation. A coined or unusual spelling that is unlikely to appear anywhere else is not ambiguous.

Ambiguous examples: Wind, Treasure, Infinite, Jake, Sunny Days, 4K, 4G, 10CM, 소녀
Not ambiguous examples: BLACKPINK, A.C.E, (M)IRROR, 2NISE, 6MIX, A.B.O., Stray Kids, 엔믹스

Reply with JSON only: {"ambiguous": [numbers of the ambiguous names]}. Use an empty array when none are ambiguous.`;

async function askModel(names) {
  const res = await fetch(MODEL_URL, {
    method: 'POST',
    headers: {
      'x-goog-api-key': process.env.GEMINI_API_KEY,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: PROMPT }] },
      contents: [{ role: 'user', parts: [{ text: JSON.stringify(Object.fromEntries(names.map((n, i) => [i + 1, n]))) }] }],
      generationConfig: {
        temperature: 0,
        thinkingConfig: { thinkingLevel: 'low' }, // lowest level gemini-flash-latest accepts
        responseMimeType: 'application/json',
        responseSchema: {
          type: 'OBJECT',
          properties: { ambiguous: { type: 'ARRAY', items: { type: 'INTEGER' } } },
          required: ['ambiguous'],
        },
      },
    }),
  });
  const raw = await res.text();
  if (!res.ok) throw new Error(`model → ${res.status}: ${raw}`);
  const text = JSON.parse(raw).candidates?.[0]?.content?.parts?.[0]?.text;
  if (typeof text !== 'string') throw new Error(`model reply has no text: ${raw}`);
  const { ambiguous } = JSON.parse(text);
  if (!Array.isArray(ambiguous)) throw new Error(`model reply has no "ambiguous" array: ${text}`);

  const invalid = ambiguous.filter(n => !Number.isInteger(n) || n < 1 || n > names.length);
  if (invalid.length) throw new Error(`model returned numbers outside 1..${names.length}: ${invalid.join(', ')}`);
  return new Set(ambiguous.map(n => names[n - 1]));
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

function writeReviewed(reviewed) {
  writeJSON('reviewed.json', Object.fromEntries(Object.entries(reviewed).sort(([a], [b]) => a.localeCompare(b))));
}

// Mutates `reviewed`. Returns the number of names still unreviewed.
async function reviewPending(candidates, reviewed) {
  const pending = [...candidates.values()].filter(c => !(c.name.toLowerCase() in reviewed)).map(c => c.name);
  if (pending.length && !process.env.GEMINI_API_KEY) throw new Error('GEMINI_API_KEY is required to review new names');

  let requests = 0;
  for (let i = 0; i < pending.length && requests < MAX_REQUESTS; i += BATCH_SIZE) {
    if (requests) await sleep(REQUEST_GAP_MS);
    const batch = pending.slice(i, i + BATCH_SIZE);
    const flagged = await askModel(batch);
    requests++;
    for (const n of batch) reviewed[n.toLowerCase()] = flagged.has(n);
    writeReviewed(reviewed); // keep progress if a later batch fails
    console.log(`  reviewed ${Math.min(i + BATCH_SIZE, pending.length)}/${pending.length}`);
  }
  return Math.max(0, pending.length - requests * BATCH_SIZE);
}

// --------------------------------------------------
// Regex assembly
// --------------------------------------------------
// Names are emitted as a character trie: ~14k flat alternatives cost ~1.2 ms
// per test() in the browser, the trie ~0.1 ms.
const escapeChar = c => (c === ' ' ? ' ?' : c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));

function buildTrie(keys) {
  const root = new Map();
  for (const key of keys) {
    let node = root;
    for (const c of key) {
      if (!node.has(c)) node.set(c, new Map());
      node = node.get(c);
    }
    node.set('', null); // end of a name
  }
  return root;
}

function trieToRegex(node) {
  const isEnd = node.has('');
  const branches = [...node.keys()].filter(Boolean).sort().map(c => escapeChar(c) + trieToRegex(node.get(c)));
  if (!branches.length) return '';
  const body = branches.length === 1 ? branches[0] : `(?:${branches.join('|')})`;
  return isEnd ? `(?:${body})?` : body;
}

function buildAlternation(manual, keys) {
  return [...manual, trieToRegex(buildTrie(keys))].filter(Boolean).join('|');
}

// --------------------------------------------------
// Main
// --------------------------------------------------
const manualEn = readLines('manual-en.txt');
const manualKo = readLines('manual-ko.txt');
const context = readJSON('context.json');
const reviewed = readJSON('reviewed.json');
assertManual('manual-en.txt', manualEn);
assertManual('manual-ko.txt', manualKo);
assertContext(context);
assertReviewed(reviewed);

const dataset = await getJSON(DATASET_URL);
const candidates = collectCandidates(dataset.groups, dataset.idols);
console.log(`kdapi ${dataset.generatedAt}: ${candidates.size} candidate names`);

const stillPending = await reviewPending(candidates, reviewed);

const safe = [...candidates.keys()].filter(k => reviewed[k] === false);
const auto = autoContext(candidates, reviewed);
const fullContext = { ...auto, ...context };
const flagged = [...candidates.entries()].filter(([k]) => reviewed[k] === true && !(k in fullContext));

writeJSON('block.json', {
  updated: dataset.generatedAt,
  en: buildAlternation(manualEn, safe.filter(k => !HANGUL.test(k))),
  ko: buildAlternation(manualKo, safe.filter(k => HANGUL.test(k))),
  context: fullContext,
});
writeJSON('review.json', flagged
  .map(([, c]) => ({ name: c.name, isGroup: c.isGroup }))
  .sort((a, b) => a.name.localeCompare(b.name)));

console.log(`safe: ${safe.length}  auto-context: ${Object.keys(auto).length}  for review: ${flagged.length}  pending (next run): ${stillPending}`);
