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
//                    context ambiguous names tied to their group names / members / fandom
//   review.json    ambiguous names with nothing to tie to
//                  → add them to context.json with group names or keywords
//   reviewed.json  updated cache
//
// NOTE: the NewJeans/NJZ whitelist lives in the userscript (NJ_SIGNAL), not here.
// This script does not need to know about it — the userscript's isWhiteSignal
// short-circuits every block path, so a whitelisted name in block.json is inert.
// Keeping the whitelist out of this file keeps the two layers decoupled.

import fs from 'node:fs';
import path from 'node:path';

const DATASET_URL = 'https://raw.githubusercontent.com/castdrian/kdapi/refs/heads/dev/data/dataset.json';
const MODEL = 'gemini-3.1-flash-lite';
const MODEL_URL = `https://generativelanguage.googleapis.com/v1beta/models/${MODEL}:generateContent`;
const BATCH_SIZE = 200;
const MAX_REQUESTS = Number(process.env.MAX_REQUESTS ?? 200);
const REQUEST_GAP_MS = 13000;
const MAX_LEN = 40;
const DATA = 'data';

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
    new RegExp(f);
  }
}

// PATCH 3: context values are literals in the userscript (esc() wraps each),
// so a metacharacter here silently becomes a name that never matches.
function assertContext(context) {
  for (const [token, words] of Object.entries(context)) {
    if (token !== token.toLowerCase()) throw new Error(`context.json: key "${token}" must be lowercase`);
    if (!Array.isArray(words) || !words.length || !words.every(w => typeof w === 'string' && w)) {
      throw new Error(`context.json: "${token}" must map to a non-empty array of strings`);
    }
    for (const w of words) {
      if (/[.*+?^${}()|[\]\\|]/.test(w)) {
        throw new Error(`context.json: "${token}" → "${w}" contains regex metacharacters; use one literal name per entry`);
      }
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
  const n = raw.normalize('NFC').trim().replace(/\s+/g, ' ');
  if (!n || n.length > MAX_LEN) return null;
  if (!/\p{L}/u.test(n)) return null;
  if (n.length === 1 && !HANGUL.test(n)) return null;
  return n;
}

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

// PATCH 1 + 2: reverse index group → member names (en+ko) and fandom.
// Ambiguous groups use this so "twice" gets ["nayeon", ..., "once"] instead of
// landing in review.json forever.
function groupContext(groups, idols) {
  const groupById = new Map(groups.map(g => [g.id, g]));
  const members = new Map();
  const fandom = new Map();

  for (const g of groups) {
    const gk = normalize(g.name)?.toLowerCase();
    if (!gk) continue;
    const fd = g.fandom;
    const fname = typeof fd === 'string' ? fd : fd?.name;
    if (fname) {
      for (const part of fname.split(/[/,&]/)) {
        const n = normalize(part)?.toLowerCase();
        if (n && n !== gk) {
          if (!fandom.has(gk)) fandom.set(gk, new Set());
          fandom.get(gk).add(n);
        }
      }
    }
  }

  for (const i of idols) {
    for (const ref of i.groups ?? []) {
      const g = groupById.get(ref.id);
      const gk = g ? normalize(g.name)?.toLowerCase() : normalize(ref.name)?.toLowerCase();
      if (!gk) continue;
      if (!members.has(gk)) members.set(gk, new Set());
      for (const n of [i.name, i.names?.korean]) {
        const nk = normalize(n)?.toLowerCase();
        if (nk && nk !== gk) members.get(gk).add(nk);
      }
    }
  }

  return { members, fandom };
}

function autoContext(candidates, reviewed, groupCtx) {
  const out = {};
  for (const [key, c] of candidates) {
    if (c.isGroup) {
      const words = [
        ...(groupCtx.members.get(key) ?? []),
        ...(groupCtx.fandom.get(key) ?? []),
      ].filter(w => w !== key).sort();
      if (words.length) out[key] = words;
    } else if (reviewed[key] === true) {
      const words = [...c.groups].filter(g => g !== key).sort();
      if (words.length) out[key] = words;
    }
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
        thinkingConfig: { thinkingLevel: 'low' },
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

async function reviewPending(candidates, reviewed) {
  const pending = [...candidates.values()].filter(c => !c.isGroup).filter(c => !(c.name.toLowerCase() in reviewed)).map(c => c.name);
  if (pending.length && !process.env.GEMINI_API_KEY) throw new Error('GEMINI_API_KEY is required to review new names');

  let requests = 0;
  for (let i = 0; i < pending.length && requests < MAX_REQUESTS; i += BATCH_SIZE) {
    if (requests) await sleep(REQUEST_GAP_MS);
    const batch = pending.slice(i, i + BATCH_SIZE);
    const flagged = await askModel(batch);
    requests++;
    for (const n of batch) reviewed[n.toLowerCase()] = flagged.has(n);
    writeReviewed(reviewed);
    console.log(`  reviewed ${Math.min(i + BATCH_SIZE, pending.length)}/${pending.length}`);
  }
  return Math.max(0, pending.length - requests * BATCH_SIZE);
}

// --------------------------------------------------
// Regex assembly (unchanged)
// --------------------------------------------------
const escapeChar = c => (c === ' ' ? ' ?' : c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));

function buildTrie(keys) {
  const root = new Map();
  for (const key of keys) {
    let node = root;
    for (const c of key) {
      if (!node.has(c)) node.set(c, new Map());
      node = node.get(c);
    }
    node.set('', null);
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
const groupCtx = groupContext(dataset.groups, dataset.idols);
const updatedAt = dataset.generatedAt ?? new Date().toISOString(); // PATCH 5
console.log(`kdapi ${updatedAt}: ${candidates.size} candidate names`);

const stillPending = await reviewPending(candidates, reviewed);

const safe = [...candidates.keys()].filter(k => reviewed[k] === false);

// PATCH 4: names the userscript's (?<![a-z0-9]) / (?![a-z0-9]) guards can't bound cleanly.
const badEdges = safe.filter(k => /^[^a-z0-9가-힣]|[^a-z0-9가-힣]$/i.test(k));
if (badEdges.length) console.warn(`names with non-alnum edges (userscript guards may misbehave): ${badEdges.join(', ')}`);

const auto = autoContext(candidates, reviewed, groupCtx);
const fullContext = { ...auto, ...context }; // hand-edited context.json wins
const flagged = [...candidates.entries()].filter(([k]) => reviewed[k] === true && !(k in fullContext));

writeJSON('block.json', {
  updated: updatedAt,
  en: buildAlternation(manualEn, safe.filter(k => !HANGUL.test(k))),
  ko: buildAlternation(manualKo, safe.filter(k => HANGUL.test(k))),
  context: fullContext,
});
writeJSON('review.json', flagged
  .map(([, c]) => ({ name: c.name, isGroup: c.isGroup }))
  .sort((a, b) => a.name.localeCompare(b.name)));

console.log(`safe: ${safe.length}  auto-context: ${Object.keys(auto).length}  for review: ${flagged.length}  pending (next run): ${stillPending}`);
