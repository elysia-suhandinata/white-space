/* White Space front end — growing map version with polish pass.
 *
 * The map grows as the user clicks. A single click selects a node and
 * opens it in the side panel; a double-click (or the Explore button)
 * expands it, branching its recommendations outward from the clicked
 * node. Nodes that have already settled stay put — new expansions find
 * the largest free angular gap around the expanded node and bloom new
 * children into it. Earlier branches dim, labels hide unless the node
 * is the selected one, one of its neighbours, or expanded.
 *
 * Three views share the same stage:
 *   Blindspot   the growing map on an article
 *   White Space a folder of notes with suggested Wikipedia topics
 *   Model Lab   the headline numbers, charts and result tables
 */

const d3 = window.d3;

/* ============================================================
 * Constants
 * ============================================================ */

const INSPECTOR_W = 360;
const PANEL_W = INSPECTOR_W;  // used for hover-card clamping
// Small, refined node sizes per docs/DESIGN.md.
const ROOT_R = 11;
const EXPANDED_R = 8;
const RANK1_R = 6;
const RANK100_R = 4;

const LINK_DIST = 170;
const BRANCH_SPREAD = Math.PI * 0.55;
const BRANCH_DIST = LINK_DIST * 1.05;
const HOVER_DELAY_MS = 250;
const CAMERA_MS = 800;
const SETTLE_MS = 550;

// Backend label (both / behavioral only / semantic only) -> visual class.
// The CSS class name "semantic" matches the design doc's slate-blue token.
const VIS = {
  "both": "shared",
  "behavioral only": "discovery",
  "semantic only": "semantic",
};
const VIS_NAME = {
  "shared": "Shared",
  "discovery": "Discovery",
  "semantic": "Text match",
};
const METHOD_DISPLAY = {
  "popularity": "Most popular",
  "reverse_clicks": "Reverse clicks",
  "co_target": "Co-target",
  "co_target_weighted": "Co-target (weighted)",
  "tfidf": "TF-IDF",
  "all-MiniLM-L6-v2": "MiniLM",
  "all-mpnet-base-v2": "MPNet",
  "BAAI/bge-small-en-v1.5": "BGE small (text)",
  "bge_small_finetuned": "BGE small (click-trained)",
};
const HIGHLIGHT_METHOD = "bge_small_finetuned";

/* ============================================================
 * State
 * ============================================================ */

const state = {
  view: "landing",
  selectedId: null,
  curiosity: 0.5,            // [0, 1]: 0 Familiar, 0.5 Balanced, 1 Unexpected
  filters: { "both": true, "behavioral only": true, "semantic only": true },
  trail: [],
  blindspotCache: new Map(),  // title -> Map(curiosity -> response)
  whitespaceData: null,       // last loaded My notes payload
  wsShowCard: true,           // show the empty-state card over the map
};

// Explore and My notes each keep their own snapshot of the shared graph
// state so switching tabs no longer leaks one view's nodes into the
// other. A snapshot holds the node objects themselves (not copies), so
// their saved x / y / vx / vy / fx / fy are preserved when the sim
// reinitialises them.
const viewSnapshots = {
  blindspot: null,
  whitespace: null,
};

const nodeMap = new Map();
const nodes = [];
const edges = [];
const edgeKey = (a, b) => `${a}→${b}`;
const edgeIndex = new Map();

/* ============================================================
 * Static data (manifest / titles / clicks_in / pool shards)
 *
 * The server-free build reads everything the Explore view needs from
 * files under ./data/. Pool shards are fetched lazily — one shard per
 * ~400 contiguous article ids — and cached for the session.
 * ============================================================ */

const DATA_BASE = "./data";
const WIKI_SUMMARY_BASE = "https://en.wikipedia.org/api/rest_v1/page/summary/";

const staticData = {
  manifest: null,          // { num_articles, articles_per_shard, top_k_per_model, unexpected_floor, num_shards }
  titles: null,            // Array<string>, index = article id
  titleToIdx: null,        // Map<title, id>
  clicksIn: null,          // Uint32Array, length = num_articles
  surprise: null,          // Float64Array, length = num_articles (matches evaluate.surprise_scores)
  normalisedTitles: null,  // Array<string>, lower(title.replace('_', ' '))
  shardCache: new Map(),   // shardIdx -> Map<articleId, PoolEntry>
  shardInflight: new Map(),
  ready: null,             // Promise resolved once the globals above are populated
};

async function _loadStaticGlobals() {
  const [manifest, titles, clicksBuf] = await Promise.all([
    fetch(`${DATA_BASE}/manifest.json`).then(r => r.json()),
    fetch(`${DATA_BASE}/titles.json`).then(r => r.json()),
    fetch(`${DATA_BASE}/clicks_in.bin`).then(r => r.arrayBuffer()),
  ]);
  const clicksIn = new Uint32Array(clicksBuf);
  // Match evaluate.surprise_scores: -log2((clicks_in + 1) / (sum + N)).
  let sum = 0;
  for (let i = 0; i < clicksIn.length; i++) sum += clicksIn[i];
  const N = clicksIn.length;
  const denom = sum + N;
  const surprise = new Float64Array(N);
  for (let i = 0; i < N; i++) surprise[i] = -Math.log2((clicksIn[i] + 1) / denom);

  const titleToIdx = new Map();
  const normalised = new Array(titles.length);
  for (let i = 0; i < titles.length; i++) {
    titleToIdx.set(titles[i], i);
    normalised[i] = titles[i].replace(/_/g, " ").toLowerCase();
  }

  staticData.manifest = manifest;
  staticData.titles = titles;
  staticData.titleToIdx = titleToIdx;
  staticData.clicksIn = clicksIn;
  staticData.surprise = surprise;
  staticData.normalisedTitles = normalised;
}
staticData.ready = _loadStaticGlobals();

function _shardPath(idx) {
  return `${DATA_BASE}/pools/shard_${String(idx).padStart(4, "0")}.bin`;
}

async function _loadShard(idx) {
  if (staticData.shardCache.has(idx)) return staticData.shardCache.get(idx);
  if (staticData.shardInflight.has(idx)) return staticData.shardInflight.get(idx);
  const p = (async () => {
    const buf = await (await fetch(_shardPath(idx))).arrayBuffer();
    const dv = new DataView(buf);
    const start = dv.getUint32(0, true);
    const end = dv.getUint32(4, true);
    const count = end - start;
    const offsetTable = new Uint32Array(buf, 8, count + 1);
    const floor = staticData.manifest.unexpected_floor;
    const map = new Map();
    for (let i = 0; i < count; i++) {
      const off = offsetTable[i];
      const M = dv.getUint8(off);
      const cids = new Uint32Array(M);
      const rt = new Uint8Array(M);
      const rc = new Uint8Array(M);
      let p = off + 1;
      for (let j = 0; j < M; j++) {
        cids[j] = dv.getUint32(p, true);
        rt[j] = dv.getUint8(p + 4);
        rc[j] = dv.getUint8(p + 5);
        p += 6;
      }
      const floorIdx = new Uint8Array(buf.slice(p, p + floor));
      map.set(start + i, { cids, rt, rc, floorIdx });
    }
    staticData.shardCache.set(idx, map);
    staticData.shardInflight.delete(idx);
    return map;
  })();
  staticData.shardInflight.set(idx, p);
  return p;
}

async function getPool(articleId) {
  await staticData.ready;
  const idx = Math.floor(articleId / staticData.manifest.articles_per_shard);
  const shard = await _loadShard(idx);
  return shard.get(articleId);
}

/* Port of recommend.curiosity_rerank. Operates on pool-local ranks
 * (uint8) so Familiar / Balanced / Unexpected give the same top-k the
 * local app does, including through the tie-break corner case —
 * floorIdx records the 30 articles the Python side's argpartition
 * picked, not a separately-tied subset. */
function curiosityRerank(pool, k = 10) {
  const t = Math.max(0, Math.min(1, state.curiosity));
  const M = pool.cids.length;
  if (t <= 0.5) {
    const w = 2 * t;
    const scores = new Float64Array(M);
    for (let i = 0; i < M; i++) scores[i] = (1 - w) * pool.rt[i] + w * pool.rc[i];
    const order = new Array(M);
    for (let i = 0; i < M; i++) order[i] = i;
    order.sort((a, b) => scores[a] - scores[b] || a - b);
    const out = new Array(Math.min(k, M));
    for (let i = 0; i < out.length; i++) out[i] = pool.cids[order[i]];
    return out;
  }
  const u = 2 * (t - 0.5);
  const F = pool.floorIdx.length;
  const subCids = new Uint32Array(F);
  const subRc = new Float64Array(F);
  const subRt = new Float64Array(F);
  const subSur = new Float64Array(F);
  for (let i = 0; i < F; i++) {
    const pi = pool.floorIdx[i];
    subCids[i] = pool.cids[pi];
    subRc[i] = pool.rc[pi];
    subRt[i] = pool.rt[pi];
    subSur[i] = staticData.surprise[subCids[i]];
  }
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < F; i++) {
    if (subSur[i] < mn) mn = subSur[i];
    if (subSur[i] > mx) mx = subSur[i];
  }
  const span = mx - mn;
  const scores = new Float64Array(F);
  for (let i = 0; i < F; i++) {
    const nov = span > 0 ? (subSur[i] - mn) / span : 0;
    scores[i] = subRc[i] - u * (subRt[i] - subRc[i]) - u * 10 * nov;
  }
  const order = new Array(F);
  for (let i = 0; i < F; i++) order[i] = i;
  order.sort((a, b) => scores[a] - scores[b] || a - b);
  const out = new Array(Math.min(k, F));
  for (let i = 0; i < out.length; i++) out[i] = subCids[order[i]];
  return out;
}

/* Port of recommend.search_titles: exact match first, then prefix,
 * then substring; each group ordered by clicks_in (a strictly monotone
 * stand-in for raw popularity). */
async function titleSearch(query, limit = 20) {
  await staticData.ready;
  const q = query.trim().toLowerCase();
  if (!q) return [];
  const exact = [], prefix = [], other = [];
  const titles = staticData.titles;
  const norm = staticData.normalisedTitles;
  for (let i = 0; i < titles.length; i++) {
    const td = norm[i];
    if (td === q) exact.push(i);
    else if (td.startsWith(q)) prefix.push(i);
    else if (td.indexOf(q) !== -1) other.push(i);
  }
  const clicks = staticData.clicksIn;
  const byPop = arr => arr.sort((a, b) => clicks[b] - clicks[a]);
  const picked = byPop(exact).concat(byPop(prefix), byPop(other)).slice(0, limit);
  return picked.map(i => ({ title: titles[i], display: titles[i].replace(/_/g, " ") }));
}

/* Build the `/api/blindspot` response locally from the pool + surprise
 * tables. `source.intro` / `source.intro_short` are left empty and
 * filled in by a Wikipedia REST summary request when the inspector
 * opens the article. The `rank_difference` chip uses pool-local ranks
 * — small integers 1..~100 instead of the local app's global ranks,
 * but the direction and the top-k are preserved. */
async function buildBlindspot(title, curiosity) {
  await staticData.ready;
  const cache = state.blindspotCache.get(title) ?? new Map();
  if (cache.has(curiosity)) return cache.get(curiosity);

  const srcIdx = staticData.titleToIdx.get(title);
  if (srcIdx === undefined) throw new Error(`Unknown article: ${title}`);
  const pool = await getPool(srcIdx);
  if (!pool) throw new Error(`Missing pool for id ${srcIdx}`);

  const picks = curiosityRerank(pool, 10);

  // Pool-index lookup so we can read rt / rc for any candidate id.
  const poolIdxOf = new Map();
  for (let i = 0; i < pool.cids.length; i++) poolIdxOf.set(pool.cids[i], i);

  const behTopSet = new Set();  // r_click <= 10 ⇔ in the fixed beh top 10
  const semTopSet = new Set();
  for (let i = 0; i < pool.cids.length; i++) {
    if (pool.rc[i] <= 10) behTopSet.add(pool.cids[i]);
    if (pool.rt[i] <= 10) semTopSet.add(pool.cids[i]);
  }

  const recommendations = picks.map(cid => {
    const i = poolIdxOf.get(cid);
    const rt = pool.rt[i], rc = pool.rc[i];
    const inB = behTopSet.has(cid), inS = semTopSet.has(cid);
    const label = inB && inS ? "both"
      : inB ? "behavioral only"
      : inS ? "semantic only"
      : "behavioral only";  // pool default; see api.py blindspot comment
    const displayTitle = staticData.titles[cid];
    return {
      title: displayTitle,
      display: displayTitle.replace(/_/g, " "),
      label,
      behavioral_rank: rc,
      semantic_rank: rt,
      rank_difference: rt - rc,
      // We don't ship sims. 0.5 keeps every edge at the default stroke
      // width (the local app's 1.5px highlight only kicks in above 0.7).
      behavioral_sim: 0.5,
      intro: "",
    };
  });

  const response = {
    source: {
      title,
      display: title.replace(/_/g, " "),
      intro: "",
      intro_short: "",
    },
    curiosity,
    recommendations,
  };
  cache.set(curiosity, response);
  state.blindspotCache.set(title, cache);
  return response;
}

async function fetchBlindspot(title, curiosity) {
  return buildBlindspot(title, curiosity);
}

/* ============================================================
 * DOM references
 * ============================================================ */

const canvasWrap = document.getElementById("canvas-wrap");
const svg = d3.select("#canvas");
const gViewport = svg.select("#viewport");
const gEdges = svg.select("#edges");
const gNodes = svg.select("#nodes");

const appEl = document.getElementById("app");
const landingEl = document.getElementById("landing");
const landingInput = document.getElementById("landing-input");
const landingResults = document.getElementById("landing-results");
const searchInput = document.getElementById("search-input");
const searchResults = document.getElementById("search-results");
const trailEl = { innerHTML: "", appendChild() {} };  // no visible trail; map shows the path
// The inspector is the right-hand editorial column; the old code called
// it the "panel" so the shim names are kept locally for readability.
const panelEmpty = document.getElementById("inspector-empty");
const panelBody = document.getElementById("inspector-body");
const panelMeta = document.getElementById("inspector-meta");
const panelImage = document.getElementById("inspector-image");
const panelTitle = document.getElementById("inspector-title");
const panelIntro = document.getElementById("inspector-intro");
const panelWiki = document.getElementById("inspector-wiki");
const panelExplore = document.getElementById("inspector-explore");
const panelConnection = document.getElementById("inspector-ranks");
const panelSections = document.getElementById("inspector-sections");
const curiositySlider = document.getElementById("curiosity-slider");
const changeCountEl = document.getElementById("change-count");
const hoverCard = document.getElementById("hover-card");
const curiosityTooltip = document.getElementById("curiosity-tooltip");
const curiosityInfo = document.querySelector("#curiosity .info");
const whitespaceControls = document.getElementById("whitespace-controls");
const vaultSampleJazz = document.getElementById("vault-sample-jazz");
const vaultSampleSleep = document.getElementById("vault-sample-sleep");
const vaultOwn = document.getElementById("vault-own");
const vaultOwnFields = document.getElementById("vault-own-fields");
const vaultPath = document.getElementById("vault-path");

// Example collections the My notes card ships with. Keep names/folders
// in one place so collectionDisplayName and loadWhitespace agree.
const EXAMPLE_COLLECTIONS = {
  "sample-jazz":  { folder: "examples/vault", name: "The evolution of jazz" },
  "sample-sleep": { folder: "examples/sleep", name: "Why we sleep" },
};
const hideCoveredInput = document.getElementById("hide-covered");
const whitespaceLoadedBar = document.getElementById("whitespace-loaded-bar");
const wsEmptyError = document.getElementById("ws-empty-error");
const loadVaultBtn = document.getElementById("load-vault");
const wsBarName = document.getElementById("ws-bar-name");
const wsBarCount = document.getElementById("ws-bar-count");
const wsBarPrefix = document.getElementById("ws-bar-prefix");
const wsBarPrefixDot = document.getElementById("ws-bar-prefix-dot");
const wsChangeBtn = document.getElementById("ws-change-btn");
const wsBarInfo = document.getElementById("ws-bar-info");
const wsBarTooltip = document.getElementById("ws-bar-tooltip");
const labEl = document.getElementById("lab");
const filterChips = document.querySelectorAll(".filter-chip");

vaultPath.value = "examples/vault";

/* ============================================================
 * Utilities
 * ============================================================ */

function displayName(title) { return title.replace(/_/g, " "); }
function firstSentence(t) { if (!t) return ""; return t.trim().split(/(?<=[.!?])\s+/)[0] || t; }
// Preview-length truncation that never cuts inside a word. Used for
// the hover tooltip, where splitting by sentence ends up chopping at
// "R." in "Curtis R. Priem…" and other abbreviations.
function truncateToWord(t, max = 140) {
  if (!t) return "";
  t = t.trim();
  if (t.length <= max) return t;
  let cut = t.slice(0, max);
  // Drop the trailing partial word so the ellipsis follows a whole
  // word; `.*\s\S*$` is greedy, so group 1 is everything up to the
  // last whitespace in the slice.
  const m = cut.match(/^(.*)\s\S*$/);
  if (m) cut = m[1];
  cut = cut.replace(/[\s,;:]+$/, "");
  return cut + "…";
}
function ordinal(n) {
  if (n == null) return "—";
  const v = n % 100;
  if (v >= 11 && v <= 13) return n + "th";
  return n + (["th","st","nd","rd"][n % 10] || "th");
}
function wikiUrl(title) { return `https://en.wikipedia.org/wiki/${encodeURIComponent(title)}`; }
function wait(ms) { return new Promise(res => setTimeout(res, ms)); }

/* ============================================================
 * Geometry helpers
 * ============================================================ */

/* Read dimensions off the wrapper <div>, never the <svg> itself. SVG is
 * a replaced element with an intrinsic 300x150 size, and in some browsers
 * `position:absolute` + top/right/bottom/left is not enough to override
 * that — the div, a plain block element, behaves predictably. */
function canvasRect() {
  const r = canvasWrap.getBoundingClientRect();
  return { w: r.width, h: r.height };
}

/* Mirror the wrapper's pixel size onto the SVG's viewBox so one data
 * unit = one screen pixel. Returns true when the size changed; used to
 * gate re-fits. */
let lastViewBox = { w: 0, h: 0 };
function syncSvgSize() {
  const { w, h } = canvasRect();
  if (w <= 1 || h <= 1) return false;
  const W = Math.round(w), H = Math.round(h);
  if (W === lastViewBox.w && H === lastViewBox.h) return false;
  svg.attr("viewBox", `0 0 ${W} ${H}`);
  lastViewBox = { w: W, h: H };
  return true;
}

const canvasResizeObserver = new ResizeObserver(() => {
  const changed = syncSvgSize();
  if (!changed) return;
  if (nodes.length) fitTo(nodes.map(n => n.id), 300);
});
canvasResizeObserver.observe(canvasWrap);

/* Wait for a layout tick, then run cb. If the first read still gives
 * zero (e.g. the element just became visible in the same frame), try
 * one more tick before giving up. */
function afterLayout(cb) {
  requestAnimationFrame(() => {
    if (canvasRect().w > 1) { cb(); return; }
    requestAnimationFrame(cb);
  });
}

function nodeRadius(d) {
  if (d.isCentre) return ROOT_R;
  if (d.expanded) return EXPANDED_R;
  if (d.beh_rank == null) return 8;
  const t = Math.min(1, (d.beh_rank - 1) / 99);
  return RANK1_R - (RANK1_R - RANK100_R) * t;
}

function labelWidthEstimate(d) {
  const label = d.display || displayName(d.id);
  return Math.min(260, label.length * 8.5);
}

function collideRadiusOf(d) {
  // Enough to keep neighbouring circles apart. Labels fade in and out
  // based on selection, so collision only needs to cover the circle plus
  // a comfortable margin.
  return nodeRadius(d) + 14;
}

/* The free direction from a node is the midpoint of the widest angular
 * gap between its placed neighbours (any node in the graph, excluding
 * itself). Used to seed newly-blooming branches so they don't collide
 * with existing structure. */
function freeAngleFrom(centre) {
  const angles = [];
  for (const n of nodes) {
    if (n === centre) continue;
    angles.push(Math.atan2(n.y - centre.y, n.x - centre.x));
  }
  if (!angles.length) return -Math.PI / 2;
  angles.sort((a, b) => a - b);
  let bestGap = -Infinity, bestMid = angles[0] + Math.PI;
  for (let i = 0; i < angles.length; i++) {
    const a1 = angles[i];
    const a2 = i + 1 < angles.length ? angles[i + 1] : angles[0] + 2 * Math.PI;
    const gap = a2 - a1;
    if (gap > bestGap) { bestGap = gap; bestMid = (a1 + a2) / 2; }
  }
  return bestMid;
}

function seedPositionsForChildren(parent, count) {
  const axis = freeAngleFrom(parent);
  const positions = [];
  for (let i = 0; i < count; i++) {
    const t = count > 1 ? (i / (count - 1)) - 0.5 : 0;
    const angle = axis + t * BRANCH_SPREAD;
    positions.push({
      x: parent.x + BRANCH_DIST * Math.cos(angle),
      y: parent.y + BRANCH_DIST * Math.sin(angle),
    });
  }
  return positions;
}

function freezeNodes() {
  // Pin every node at its current position so future expansions only
  // move the newcomers.
  for (const n of nodes) {
    if (n.fx == null) { n.fx = n.x; n.fy = n.y; }
  }
}

function unfreezeAll() {
  for (const n of nodes) { n.fx = null; n.fy = null; }
}

/* ============================================================
 * Node / edge add + remove
 * ============================================================ */

function addNode(opts) {
  if (nodeMap.has(opts.id)) return nodeMap.get(opts.id);
  const n = {
    id: opts.id,
    display: opts.display || displayName(opts.id),
    label: opts.label || null,
    beh_rank: opts.beh_rank ?? null,
    sem_rank: opts.sem_rank ?? null,
    rank_difference: opts.rank_difference ?? null,
    beh_sim: opts.beh_sim ?? 0.5,
    intro_short: opts.intro_short || "",
    addedBy: opts.addedBy || null,
    parentId: opts.parentId || null,
    expanded: false,
    isCentre: !!opts.isCentre,
    isNote: !!opts.isNote,
    isTopic: !!opts.isTopic,
    x: opts.x ?? 0, y: opts.y ?? 0,
    fx: null, fy: null,
  };
  n.r = nodeRadius(n);
  n.collideR = collideRadiusOf(n);
  nodeMap.set(n.id, n);
  nodes.push(n);
  return n;
}

function addEdge(sourceId, targetId, opts = {}) {
  const key = edgeKey(sourceId, targetId);
  if (edgeIndex.has(key)) return edgeIndex.get(key);
  const e = {
    source: sourceId, target: targetId,
    label: opts.label || null,
    beh_sim: opts.beh_sim ?? 0.5,
    ownedBy: opts.ownedBy || sourceId,
  };
  edges.push(e);
  edgeIndex.set(key, e);
  return e;
}

function removeNodeAndIncidentEdges(id) {
  const n = nodeMap.get(id);
  if (!n) return;
  nodeMap.delete(id);
  const i = nodes.indexOf(n); if (i >= 0) nodes.splice(i, 1);
  for (const key of [...edgeIndex.keys()]) {
    const e = edgeIndex.get(key);
    const src = typeof e.source === "string" ? e.source : e.source.id;
    const dst = typeof e.target === "string" ? e.target : e.target.id;
    if (src === id || dst === id) {
      edgeIndex.delete(key);
      const idx = edges.indexOf(e); if (idx >= 0) edges.splice(idx, 1);
    }
  }
}

/* ============================================================
 * Force simulation
 * ============================================================ */

const sim = d3.forceSimulation(nodes)
  .force("link", d3.forceLink(edges).id(d => d.id).distance(LINK_DIST).strength(0.45))
  .force("charge", d3.forceManyBody().strength(-600))
  .force("collide", d3.forceCollide().radius(d => d.collideR).strength(1).iterations(2))
  .alphaDecay(0.045)
  .on("tick", tick);

function restartSim(alpha = 0.9) {
  sim.nodes(nodes);
  sim.force("link").links(edges);
  sim.alpha(alpha).restart();
}

function tick() {
  gNodes.selectAll("g.node").attr("transform", d => `translate(${d.x},${d.y})`);
  gEdges.selectAll("path.edge").attr("d", d => {
    const sx = d.source.x, sy = d.source.y, tx = d.target.x, ty = d.target.y;
    return `M${sx},${sy}L${tx},${ty}`;
  });
}

/* ============================================================
 * Camera
 * ============================================================ */

const zoom = d3.zoom()
  .scaleExtent([0.25, 2.4])
  .filter(ev => ev.type !== "dblclick" && !ev.button)
  .on("zoom", ev => {
    gViewport.attr("transform", ev.transform);
    // Keep labels at roughly a constant screen size (13-18px) no matter
    // how far the user has zoomed into the graph. The circle at the node
    // still scales with zoom; the label text is counter-scaled.
    const k = ev.transform.k;
    const fs = Math.max(13, Math.min(18, 15 / k));
    const sw = Math.max(1.6, 3 / k);
    gNodes.selectAll("g.node text")
      .style("font-size", `${fs}px`)
      .style("stroke-width", `${sw}px`);
  });

svg.call(zoom).on("dblclick.zoom", null);

function panZoomToPoint(cx, cy, scale, duration = CAMERA_MS) {
  const { w, h } = canvasRect();
  const t = d3.zoomIdentity
    .translate(w / 2 - cx * scale, h / 2 - cy * scale)
    .scale(scale);
  svg.transition().duration(duration).ease(d3.easeCubicOut)
    .call(zoom.transform, t);
}

function fitTo(nodeIds, duration = CAMERA_MS) {
  const ns = nodeIds.map(id => nodeMap.get(id)).filter(Boolean);
  if (!ns.length) return;
  if (ns.length === 1) { panZoomToPoint(ns[0].x, ns[0].y, 1.05, duration); return; }
  const xs = ns.map(n => n.x), ys = ns.map(n => n.y);
  const x0 = Math.min(...xs) - 120, x1 = Math.max(...xs) + 120;
  const y0 = Math.min(...ys) - 80,  y1 = Math.max(...ys) + 80;
  const w = x1 - x0, h = y1 - y0;
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const { w: vw, h: vh } = canvasRect();
  const scale = Math.min(vw / w, vh / h, 1.25);
  panZoomToPoint(cx, cy, scale, duration);
}

/* ============================================================
 * Rendering (nodes, edges, selection state)
 * ============================================================ */

function neighbourIdsOf(id) {
  const out = new Set();
  for (const e of edges) {
    const src = typeof e.source === "string" ? e.source : e.source.id;
    const dst = typeof e.target === "string" ? e.target : e.target.id;
    if (src === id) out.add(dst);
    if (dst === id) out.add(src);
  }
  return out;
}

function visibleLabel(d) { return d.isCentre ? "centre" : (VIS[d.label] || "shared"); }

function filterHidden(d) {
  if (!d.label) return false;
  return !state.filters[d.label];
}

function edgeHidden(e) {
  const src = typeof e.source === "string" ? e.source : e.source.id;
  const dst = typeof e.target === "string" ? e.target : e.target.id;
  const s = nodeMap.get(src), t = nodeMap.get(dst);
  if (!s || !t) return true;
  if (filterHidden(s) || filterHidden(t)) return true;
  return false;
}

function nodeClasses(d, selectedNeighbours) {
  const parts = ["node"];
  if (d.isNote) parts.push("note-node");
  if (d.isCentre) parts.push("centre");
  parts.push(visibleLabel(d));
  if (d.expanded) parts.push("expanded");
  if (d.loading) parts.push("loading");
  if (d.id === state.selectedId) parts.push("highlight");
  if (filterHidden(d)) parts.push("filtered-out");
  // Labels: show for selected, its neighbours, expanded nodes, notes and
  // every White Space topic suggestion (always labelled so the view is
  // self-explanatory).
  if (
    d.id === state.selectedId ||
    d.expanded || d.isNote || d.isTopic ||
    selectedNeighbours.has(d.id)
  ) parts.push("show-label");
  // Dim: anything that isn't the selected node, its neighbours or an
  // ancestor on the current trail. Keeps the just-clicked area bright.
  if (
    state.selectedId &&
    d.id !== state.selectedId &&
    !selectedNeighbours.has(d.id) &&
    !d.expanded
  ) parts.push("dim");
  return parts.join(" ");
}

function edgeClasses(e, selectedId) {
  const parts = ["edge"];
  if (e.label) parts.push(VIS[e.label]);
  const src = typeof e.source === "string" ? e.source : e.source.id;
  const dst = typeof e.target === "string" ? e.target : e.target.id;
  if (edgeHidden(e)) parts.push("hidden");
  if (selectedId && (src === selectedId || dst === selectedId)) parts.push("active");
  return parts.join(" ");
}

function renderGraph() {
  const sel = gNodes.selectAll("g.node").data(nodes, d => d.id);
  sel.exit().remove();
  const enter = sel.enter().append("g")
    .attr("data-id", d => d.id)
    .attr("transform", d => `translate(${d.x},${d.y})`)
    .on("click", (ev, d) => {
      ev.stopPropagation();
      if (state.view === "whitespace") wsSelect(d.id);
      else selectNode(d.id);
    })
    .on("dblclick", (ev, d) => {
      ev.stopPropagation();
      if (state.view === "whitespace") return;  // no expansion in My notes
      toggleExpand(d.id);
    })
    .on("mouseenter", (ev, d) => {
      onNodeHover(ev, d, true);
      if (state.view === "whitespace") wsHover(d.id, true);
    })
    .on("mouseleave", (ev, d) => {
      onNodeHover(ev, d, false);
      if (state.view === "whitespace") wsHover(d.id, false);
    });
  // Note nodes get a rect + inside text; everything else gets a circle +
  // below-circle text. Rendered once at enter time.
  enter.each(function(d) {
    const g = d3.select(this);
    if (d.isNote) {
      g.append("rect").attr("width", 0).attr("height", 0);
      g.append("text").attr("text-anchor", "middle").attr("dy", 4);
    } else {
      g.append("circle");
      g.append("text").attr("text-anchor", "middle");
    }
  });

  const neighbours = state.selectedId ? neighbourIdsOf(state.selectedId) : new Set();

  const merged = enter.merge(sel);
  merged.attr("class", d => nodeClasses(d, neighbours));
  merged.each(function(d) {
    const g = d3.select(this);
    if (d.isNote) {
      // sized once based on label length; good enough and avoids re-measuring.
      const w = Math.max(130, Math.min(220, d.display.length * 9 + 24));
      const h = 32;
      g.select("rect").attr("x", -w / 2).attr("y", -h / 2)
        .attr("width", w).attr("height", h).attr("rx", 8).attr("ry", 8);
      g.select("text").text(d.display);
    } else {
      g.select("circle").attr("r", d.r);
      g.select("text").text(d.display).attr("y", d.r + 18);
    }
  });

  const eSel = gEdges.selectAll("path.edge").data(edges, d => {
    const src = typeof d.source === "string" ? d.source : d.source.id;
    const dst = typeof d.target === "string" ? d.target : d.target.id;
    return edgeKey(src, dst);
  });
  eSel.exit().remove();
  eSel.enter().append("path").attr("class", "edge");
  gEdges.selectAll("path.edge")
    .attr("stroke-width", d => d.beh_sim > 0.7 ? 1.5 : 1)
    .attr("class", d => edgeClasses(d, state.selectedId));
}

/* ============================================================
 * Selection + panel
 * ============================================================ */

async function selectNode(id, { pushToTrail = true } = {}) {
  if (!nodeMap.has(id)) return;
  state.selectedId = id;
  if (pushToTrail) pushTrail(id);
  renderGraph();
  renderPanel();
  updateBackButton();
  if (!nodeMap.get(id).isNote) await renderPanelRecommendations();
}

function pushTrail(id) {
  const last = state.trail[state.trail.length - 1];
  if (last && last.id === id) return;
  const n = nodeMap.get(id);
  state.trail.push({ id, display: n.display });
  renderTrail();
  updateBackButton();
}

const backBtn = document.getElementById("back-btn");

function updateBackButton() {
  if (!backBtn) return;
  // Back is enabled only when there is a previous step on the trail and
  // we're in Explore (My notes doesn't use topic history).
  const canGoBack = state.view === "blindspot" && state.trail.length > 1;
  backBtn.disabled = !canGoBack;
}

function pruneTrail(predicate) {
  // Keep only trail entries that still satisfy `predicate` (i.e. whose
  // node still exists on the map). Used by collapseBranch to drop the
  // collapsed topic and any descendants that just left the graph. If the
  // selected node disappears along with them, the selection falls back
  // to the new tail of the trail and the panel re-renders.
  const before = state.trail.length;
  state.trail = state.trail.filter(step => predicate(step));
  if (state.trail.length === before) return;
  const oldSel = state.selectedId;
  if (!state.trail.some(s => s.id === state.selectedId)) {
    const tail = state.trail[state.trail.length - 1];
    state.selectedId = tail ? tail.id : null;
  }
  renderTrail();
  updateBackButton();
  if (state.selectedId !== oldSel) {
    renderPanel();
    if (state.selectedId) renderPanelRecommendations();
  }
}

async function goBack() {
  if (state.view !== "blindspot") return;
  if (state.trail.length < 2) return;
  state.trail.pop();  // drop current
  const prev = state.trail[state.trail.length - 1];
  if (!nodeMap.has(prev.id)) {
    // Shouldn't happen (collapse prunes the trail), but be safe.
    pruneTrail(s => nodeMap.has(s.id));
    return;
  }
  renderTrail();
  await selectNode(prev.id, { pushToTrail: false });
  // Pan the camera to the previous node at the current zoom level, keep
  // the rest of the map where it is.
  const n = nodeMap.get(prev.id);
  if (n) {
    const current = d3.zoomTransform(svg.node());
    const scale = Math.max(current.k, 0.9);
    panZoomToPoint(n.x, n.y, scale, 450);
  }
}

function renderTrail() {
  trailEl.innerHTML = "";
  if (state.view !== "blindspot") return;
  state.trail.forEach((step, i) => {
    const el = document.createElement("span");
    el.className = "crumb" + (i === state.trail.length - 1 ? " current" : "");
    el.textContent = step.display;
    if (i < state.trail.length - 1) {
      el.addEventListener("click", () => {
        state.trail = state.trail.slice(0, i + 1);
        selectNode(step.id);
      });
    }
    trailEl.appendChild(el);
    if (i < state.trail.length - 1) {
      const sep = document.createElement("span");
      sep.className = "crumb-sep"; sep.textContent = "/";
      trailEl.appendChild(sep);
    }
  });
}

function connectionSentence(selected) {
  if (selected.sem_rank == null || selected.beh_rank == null) return null;
  return (
    `Text similarity ranks it ${ordinal(selected.sem_rank)}; ` +
    `the click-trained model ranks it ${ordinal(selected.beh_rank)}.`
  );
}

/* Cache of Wikipedia REST summary payloads, one promise per title.
 * The static site doesn't ship article text, so both the thumbnail and
 * the intro come from this endpoint on demand. A failed request
 * resolves to null, which the inspector reads as "title + View on
 * Wikipedia only". */
const summaryCache = new Map();
function _twoSentences(text) {
  if (!text) return "";
  const parts = text.trim().split(/(?<=[.!?])\s+/, 3);
  return parts.slice(0, 2).join(" ").trim();
}
function fetchWikiSummary(title) {
  if (summaryCache.has(title)) return summaryCache.get(title);
  const p = (async () => {
    try {
      const url = `${WIKI_SUMMARY_BASE}${encodeURIComponent(title)}`;
      const r = await fetch(url);
      if (!r.ok) throw new Error("no summary");
      const d = await r.json();
      return {
        thumbnail: d.thumbnail?.source || null,
        intro: d.extract || "",
        introShort: _twoSentences(d.extract || ""),
      };
    } catch {
      return null;
    }
  })();
  summaryCache.set(title, p);
  return p;
}
async function fetchWikiImage(title) {
  const s = await fetchWikiSummary(title);
  return s ? s.thumbnail : null;
}

function renderPanel() {
  const n = nodeMap.get(state.selectedId);
  if (!n) { panelEmpty.hidden = false; panelBody.hidden = true; return; }
  panelEmpty.hidden = true; panelBody.hidden = false;

  // Small section metadata — relationship to the current source.
  const parent = n.parentId ? nodeMap.get(n.parentId) : null;
  if (panelMeta) {
    if (n.isCentre) panelMeta.textContent = "Starting topic";
    else if (parent) panelMeta.textContent = `Recommended from ${parent.display}`;
    else panelMeta.textContent = "Article";
  }

  panelTitle.textContent = n.display;
  panelIntro.textContent = n.intro_short || "Loading…";
  panelWiki.href = wikiUrl(n.id);
  panelWiki.style.display = n.isNote ? "none" : "inline";
  panelExplore.style.display = n.isNote ? "none" : "inline-flex";
  panelExplore.classList.toggle("expanded", !!n.expanded);
  panelExplore.textContent = n.expanded ? "Collapse branch" : "Explore connections";
  const sentence = connectionSentence(n);
  if (sentence) {
    panelConnection.textContent = sentence;
    panelConnection.style.display = "block";
  } else {
    panelConnection.textContent = "";
    panelConnection.style.display = "none";
  }

  // Thumbnail + intro: one Wikipedia REST summary request per article,
  // cached by title. If it fails, the title and the "View on Wikipedia"
  // link still render; the image stays hidden and the intro clears so
  // the inspector doesn't read "Loading…" forever.
  if (panelImage) {
    panelImage.hidden = true;
    panelImage.removeAttribute("src");
  }
  if (!n.isNote) {
    const forTitle = n.id;
    fetchWikiSummary(forTitle).then(s => {
      if (state.selectedId !== forTitle) return;
      if (!s) {
        if (!n.intro_short) {
          panelIntro.textContent = "";
          n.intro_short = "";
        }
        return;
      }
      if (s.thumbnail && panelImage) {
        panelImage.src = s.thumbnail;
        panelImage.hidden = false;
      }
      if (s.introShort) {
        n.intro_short = s.introShort;
        panelIntro.textContent = s.introShort;
      }
    });
  }
}

async function renderPanelRecommendations() {
  const n = nodeMap.get(state.selectedId);
  if (!n || n.isNote) { panelSections.innerHTML = ""; return; }
  panelSections.innerHTML = '<div class="muted" style="font-size:13px; padding:8px 0;">Loading recommendations…</div>';
  let data;
  try { data = await fetchBlindspot(n.id, state.curiosity); }
  catch (err) { panelSections.innerHTML = `<div class="muted">Failed to load: ${err.message}</div>`; return; }

  if (!n.intro_short && data.source.intro_short) {
    n.intro_short = data.source.intro_short;
    panelIntro.textContent = n.intro_short;
  }

  panelSections.innerHTML = "";
  const byLabel = { "both": [], "behavioral only": [], "semantic only": [] };
  for (const r of data.recommendations) byLabel[r.label]?.push(r);

  for (const backendLabel of ["both", "behavioral only", "semantic only"]) {
    if (!state.filters[backendLabel]) continue;
    const items = byLabel[backendLabel];
    if (!items.length) continue;
    const vis = VIS[backendLabel];
    const head = document.createElement("div");
    head.className = "group-head";
    const dot = document.createElement("span");
    dot.className = `dot ${vis}`;
    head.appendChild(dot);
    const nameEl = document.createElement("span");
    nameEl.textContent = VIS_NAME[vis];
    head.appendChild(nameEl);
    const cnt = document.createElement("span");
    cnt.className = "count"; cnt.textContent = items.length;
    head.appendChild(cnt);
    panelSections.appendChild(head);
    for (const r of items) panelSections.appendChild(makeRecRow(r, n.id));
  }
}

/* Flat recommendation row — hairline bottom border, not a bordered card. */
function makeRecRow(rec, parentId) {
  const row = document.createElement("div");
  row.className = "rec-row";
  row.dataset.id = rec.title;
  const t = document.createElement("div");
  t.className = "title"; t.textContent = rec.display;
  row.appendChild(t);
  const chip = document.createElement("span");
  chip.className = "chip";
  const diff = rec.rank_difference ?? 0;
  if (diff > 0) chip.textContent = `${diff} ${diff === 1 ? "place" : "places"} higher under click-trained`;
  else if (diff < 0) chip.textContent = `${-diff} ${diff === -1 ? "place" : "places"} higher under text similarity`;
  else chip.textContent = "same rank in both";
  row.appendChild(chip);

  row.addEventListener("click", (ev) => { ev.stopPropagation(); visitFromCard(rec, parentId); });
  row.addEventListener("mouseenter", () => highlightById(rec.title, true));
  row.addEventListener("mouseleave", () => highlightById(rec.title, false));
  return row;
}

function highlightById(id, on) {
  gNodes.selectAll(`g.node[data-id="${CSS.escape(id)}"]`).classed("highlight", on);
  const esc = CSS.escape(id);
  const row = panelSections.querySelector(
    `.rec-row[data-id="${esc}"], .ws-row[data-id="${esc}"]`,
  );
  if (row) row.classList.toggle("highlight", on);
}

function visitFromCard(rec, parentId) {
  if (!nodeMap.has(rec.title)) {
    const parent = nodeMap.get(parentId);
    freezeNodes();
    const [seed] = seedPositionsForChildren(parent, 1);
    addNode({
      id: rec.title, display: rec.display, label: rec.label,
      beh_rank: rec.behavioral_rank, sem_rank: rec.semantic_rank,
      rank_difference: rec.rank_difference, beh_sim: rec.behavioral_sim,
      intro_short: rec.intro, parentId, addedBy: parentId,
      x: seed.x, y: seed.y,
    });
    addEdge(parentId, rec.title, {
      label: rec.label, beh_sim: rec.behavioral_sim, ownedBy: parentId,
    });
    restartSim(0.6);
    setTimeout(freezeNodes, SETTLE_MS);
  }
  selectNode(rec.title);
}

/* ============================================================
 * Expand / collapse
 * ============================================================ */

async function toggleExpand(id) {
  const n = nodeMap.get(id);
  if (!n || n.isNote) return;
  if (n.expanded) {
    collapseBranch(id);
    renderGraph(); renderPanel();
    return;
  }
  await expandNode(id);
}

async function expandNode(id) {
  const n = nodeMap.get(id);
  if (!n) return;
  n.loading = true; renderGraph();

  let data;
  try { data = await fetchBlindspot(id, state.curiosity); }
  catch (err) { n.loading = false; renderGraph(); return; }
  n.loading = false;

  // Pin every existing node before we add new children, so only the new
  // ones animate into place.
  freezeNodes();

  const recs = data.recommendations;
  const newIds = [];
  const seeds = seedPositionsForChildren(n, recs.length);
  recs.forEach((rec, i) => {
    if (!nodeMap.has(rec.title)) {
      const seed = seeds[i];
      addNode({
        id: rec.title, display: rec.display, label: rec.label,
        beh_rank: rec.behavioral_rank, sem_rank: rec.semantic_rank,
        rank_difference: rec.rank_difference, beh_sim: rec.behavioral_sim,
        intro_short: rec.intro,
        parentId: id, addedBy: id, x: seed.x, y: seed.y,
      });
    }
    addEdge(id, rec.title, {
      label: rec.label, beh_sim: rec.behavioral_sim, ownedBy: id,
    });
    newIds.push(rec.title);
  });
  n.expanded = true;
  n.r = nodeRadius(n);
  restartSim(0.85);
  renderGraph();
  renderPanel();

  await wait(280);
  fitTo([id, ...newIds]);
  // Pin the fresh children once the sim has had time to place them.
  setTimeout(freezeNodes, SETTLE_MS);
}

function collapseBranch(id) {
  const n = nodeMap.get(id);
  if (!n) return;
  // Children this node introduced to the map
  const toRemove = nodes.filter(o => o.addedBy === id).map(o => o.id);
  for (const r of toRemove) {
    const nr = nodeMap.get(r);
    if (nr && nr.expanded) collapseBranch(r);
    removeNodeAndIncidentEdges(r);
  }
  // Edges this node owned to targets that pre-existed
  for (const key of [...edgeIndex.keys()]) {
    const e = edgeIndex.get(key);
    if (e.ownedBy === id) {
      edgeIndex.delete(key);
      const idx = edges.indexOf(e); if (idx >= 0) edges.splice(idx, 1);
    }
  }
  n.expanded = false;
  n.r = nodeRadius(n);
  restartSim(0.4);
  // Collapsing drops this topic and any descendants that just left the
  // map from the Back history.
  pruneTrail(s => s.id !== id && nodeMap.has(s.id));
}

/* ============================================================
 * Start / reset / view switch
 * ============================================================ */

const VIEW_EXPLAINERS = {
  "blindspot": "Start with one topic and see where it leads.",
  "whitespace": "Start with your notes and see related topics they don't mention yet.",
  "lab": "",
};
const explainerEl = document.getElementById("view-explainer");

function setView(view) {
  state.view = view;
  appEl.dataset.view = view;
  document.querySelectorAll("#view-toggle button").forEach(b => {
    b.setAttribute("aria-selected", b.dataset.view === view ? "true" : "false");
  });
  labEl.hidden = view !== "lab";
  // Leaving whitespace resets the sticky-highlight state; the dim/hi
  // classes are only emitted when #app[data-view="whitespace"].
  if (view !== "whitespace") {
    wsStickyId = null;
    wsClearHighlight();
  }
  updateWhitespaceUI();
  if (explainerEl) explainerEl.textContent = VIEW_EXPLAINERS[view] || "";
  // Filter state resets each time the user switches view so a filter set
  // in one view doesn't quietly hide things in another.
  resetFilters();
  renderTrail();
  updateBackButton();
}

function resetFilters() {
  state.filters = { "both": true, "behavioral only": true, "semantic only": true };
  filterChips.forEach(ch => ch.setAttribute("aria-pressed", "true"));
}

function clearMap() {
  sim.stop();
  nodes.length = 0; edges.length = 0;
  nodeMap.clear(); edgeIndex.clear();
  gNodes.selectAll("g.node").remove();
  gEdges.selectAll("path.edge").remove();
  svg.transition().duration(1).call(zoom.transform, d3.zoomIdentity);
  panelEmpty.hidden = false; panelBody.hidden = true;
  state.selectedId = null; state.trail = []; renderTrail();
}

// Same as clearMap but without touching the zoom transform or the side
// panel — used when restoring a snapshot, so the saved camera and panel
// take over without a one-frame identity flash.
function clearGraphsOnly() {
  sim.stop();
  nodes.length = 0; edges.length = 0;
  nodeMap.clear(); edgeIndex.clear();
  gNodes.selectAll("g.node").remove();
  gEdges.selectAll("path.edge").remove();
}

function captureCurrentView() {
  const view = state.view;
  if (view !== "blindspot" && view !== "whitespace") return;
  const t = d3.zoomTransform(svg.node());
  const base = {
    nodes: nodes.slice(),
    edges: edges.slice(),
    transform: { k: t.k, x: t.x, y: t.y },
  };
  if (view === "blindspot") {
    // Deep copy of the nested blindspot cache so later edits in the
    // other view don't leak through the snapshot.
    const cacheCopy = new Map();
    for (const [title, inner] of state.blindspotCache) {
      cacheCopy.set(title, new Map(inner));
    }
    viewSnapshots.blindspot = {
      ...base,
      selectedId: state.selectedId,
      trail: state.trail.slice(),
      curiosity: state.curiosity,
      blindspotCache: cacheCopy,
    };
  } else {
    viewSnapshots.whitespace = {
      ...base,
      whitespaceData: state.whitespaceData,
      wsShowCard: state.wsShowCard,
    };
  }
}

function restorePositionsFromSnap(snap) {
  clearGraphsOnly();
  for (const n of snap.nodes) { nodes.push(n); nodeMap.set(n.id, n); }
  for (const e of snap.edges) {
    edges.push(e);
    const src = typeof e.source === "string" ? e.source : e.source.id;
    const dst = typeof e.target === "string" ? e.target : e.target.id;
    edgeIndex.set(edgeKey(src, dst), e);
  }
  // Settle the sim without moving anything: nodes keep their saved
  // x/y/fx/fy, so alpha(0) plus a manual tick is enough to redraw.
  sim.nodes(nodes);
  sim.force("link").links(edges);
  sim.alpha(0).restart();
  renderGraph();
  tick();
  svg.interrupt();
  const t = d3.zoomIdentity
    .translate(snap.transform.x, snap.transform.y)
    .scale(snap.transform.k);
  svg.call(zoom.transform, t);
}

function restoreBlindspot(snap) {
  restorePositionsFromSnap(snap);
  state.selectedId = snap.selectedId;
  state.trail = snap.trail.slice();
  state.blindspotCache = snap.blindspotCache;
  state.curiosity = snap.curiosity;
  if (curiositySlider) curiositySlider.value = String(snap.curiosity);
  renderTrail();
  updateBackButton();
  if (state.selectedId && nodeMap.get(state.selectedId)) {
    renderPanel();
    renderPanelRecommendations();
  } else {
    panelEmpty.hidden = false; panelBody.hidden = true;
  }
}

function restoreWhitespace(snap) {
  restorePositionsFromSnap(snap);
  state.whitespaceData = snap.whitespaceData;
  state.wsShowCard = snap.wsShowCard !== undefined
    ? snap.wsShowCard
    : !snap.whitespaceData;
  if (snap.whitespaceData) {
    renderWhitespacePanel(snap.whitespaceData);
  } else {
    panelEmpty.hidden = false; panelBody.hidden = true;
  }
  updateWhitespaceUI();
}

async function startSession(title) {
  // A fresh session discards any prior Explore snapshot — the user is
  // explicitly starting over in Explore.
  viewSnapshots.blindspot = null;
  clearMap();
  setView("blindspot");
  landingEl.classList.add("out");
  appEl.hidden = false;

  // Wait for the wrapper to actually have a size. Otherwise we'd place
  // the root at (fallback_w/2, fallback_h/2), the viewBox would still be
  // 300x150, and everything ends up as a tiny cluster near the origin.
  await new Promise(afterLayout);
  syncSvgSize();

  // Place the root at the centre of the real canvas area. Coord space is
  // pixels now that viewBox is synced to the wrapper's size.
  const { w, h } = canvasRect();
  const cx = w / 2, cy = h / 2 - 20;
  const n = addNode({ id: title, display: displayName(title), isCentre: true, x: cx, y: cy });
  n.fx = cx; n.fy = cy;
  restartSim(0.9); renderGraph();
  state.selectedId = title; pushTrail(title); renderPanel();
  await renderPanelRecommendations();
  panelIntro.textContent = n.intro_short || panelIntro.textContent;
  // Initial fit — effectively identity transform, with the root at the
  // viewport centre.
  fitTo([title], 200);
  await expandNode(title);
}

async function goToView(view) {
  if (view === state.view) return;
  // Save whichever view we're leaving so clicking its tab later brings
  // the exact map, selection, panel and zoom back.
  captureCurrentView();
  if (view === "lab") {
    setView("lab");
    await renderLab();
    return;
  }
  if (view === "whitespace") {
    setView("whitespace");
    if (viewSnapshots.whitespace) {
      restoreWhitespace(viewSnapshots.whitespace);
    } else {
      // First visit this session: show the picker card over an empty
      // canvas. Nothing loads until the user clicks Load collection.
      clearMap();
      state.whitespaceData = null;
      state.wsShowCard = true;
      updateWhitespaceUI();
    }
    return;
  }
  if (view === "blindspot") {
    setView("blindspot");
    if (viewSnapshots.blindspot) {
      restoreBlindspot(viewSnapshots.blindspot);
    } else if (!nodes.length) {
      startSession("Miles_Davis");
    }
  }
}

/* ============================================================
 * Search autocomplete
 * ============================================================ */

function wireSearch(input, results, onPick) {
  let debounce = null, active = -1, matches = [];
  function show() {
    results.innerHTML = "";
    matches.forEach(m => {
      const li = document.createElement("li");
      li.textContent = m.display;
      li.addEventListener("mousedown", (ev) => { ev.preventDefault(); pick(m); });
      results.appendChild(li);
    });
    results.hidden = matches.length === 0;
    active = matches.length ? 0 : -1;
    applyActive();
  }
  function applyActive() {
    results.querySelectorAll("li").forEach((li, i) => li.classList.toggle("active", i === active));
  }
  function hide() { results.hidden = true; results.innerHTML = ""; active = -1; }
  function pick(m) { input.value = ""; hide(); onPick(m); }

  input.addEventListener("input", (ev) => {
    clearTimeout(debounce);
    const q = ev.target.value.trim();
    if (!q) { hide(); return; }
    debounce = setTimeout(async () => {
      try { matches = await titleSearch(q, 12); show(); }
      catch (err) { console.error(err); }
    }, 120);
  });
  input.addEventListener("keydown", (ev) => {
    const lis = results.querySelectorAll("li");
    if (ev.key === "ArrowDown") { ev.preventDefault(); active = Math.min(lis.length - 1, active + 1); applyActive(); }
    else if (ev.key === "ArrowUp") { ev.preventDefault(); active = Math.max(0, active - 1); applyActive(); }
    else if (ev.key === "Enter") { ev.preventDefault(); if (lis.length) lis[Math.max(0, active)].dispatchEvent(new MouseEvent("mousedown")); }
    else if (ev.key === "Escape") { hide(); input.blur(); }
  });
  document.addEventListener("mousedown", (ev) => {
    if (!input.contains(ev.target) && !results.contains(ev.target)) hide();
  });
}

wireSearch(landingInput, landingResults, m => startSession(m.title));
wireSearch(searchInput, searchResults, m => {
  if (state.view !== "blindspot") {
    // Save whatever view we're leaving so the user can come back to it.
    captureCurrentView();
    startSession(m.title);
  }
  else if (!nodeMap.has(m.title)) startSession(m.title);
  else selectNode(m.title);
});

/* Landing chips */
document.querySelectorAll(".landing-topics .topic-link").forEach(btn => {
  btn.addEventListener("click", () => startSession(btn.dataset.title));
});
landingInput.focus();

/* ============================================================
 * Toolbar buttons + slider
 * ============================================================ */

if (backBtn) {
  backBtn.addEventListener("click", goBack);
}
document.getElementById("fit-btn").addEventListener("click", () => {
  fitTo(nodes.map(n => n.id), 500);
});
document.getElementById("restart-btn").addEventListener("click", () => {
  // Start over only clears the *current* view. The other view's saved
  // map / selection / panel / zoom stays around.
  const v = state.view;
  if (v === "whitespace") {
    viewSnapshots.whitespace = null;
    state.whitespaceData = null;
    state.wsShowCard = true;
    wsClearLoadError();
    if (loadVaultBtn) {
      loadVaultBtn.disabled = false;
      loadVaultBtn.textContent = "Load collection";
    }
    clearMap();
    panelEmpty.hidden = false; panelBody.hidden = true;
    updateWhitespaceUI();
    return;
  }
  // Default (blindspot or any other on-canvas state): send the user
  // back to landing to pick a new starting topic.
  viewSnapshots.blindspot = null;
  state.blindspotCache = new Map();
  clearMap();
  state.view = "landing";
  appEl.hidden = true;
  landingEl.classList.remove("out");
  landingInput.value = ""; landingInput.focus();
});
document.getElementById("save-trail-btn").addEventListener("click", () => {
  if (!state.trail.length) return;
  const lines = ["# Reading trail", ""];
  state.trail.forEach((step, i) => {
    const n = nodeMap.get(step.id);
    const first = firstSentence(n?.intro_short || "");
    lines.push(`${i + 1}. [${step.display}](${wikiUrl(step.id)})${first ? ` — ${first}` : ""}`);
  });
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/markdown" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = "white-space-trail.md"; a.click();
  URL.revokeObjectURL(url);
});

panelExplore.addEventListener("click", () => {
  if (state.selectedId) toggleExpand(state.selectedId);
});

let curiosityDebounce = null;
curiositySlider.addEventListener("input", () => {
  state.curiosity = parseFloat(curiositySlider.value);
  if (state.view !== "blindspot") return;
  clearTimeout(curiosityDebounce);
  // Debounce slightly so dragging through stops doesn't chain-fetch.
  curiosityDebounce = setTimeout(rerankSelectedBranch, 80);
});

function showChangeCount(n, total = 10) {
  if (!changeCountEl) return;
  if (n <= 0) {
    changeCountEl.textContent = "no change";
  } else {
    changeCountEl.textContent = `${n} of ${total} changed`;
  }
  changeCountEl.classList.add("visible");
  clearTimeout(changeCountEl._hideTimer);
  changeCountEl._hideTimer = setTimeout(
    () => changeCountEl.classList.remove("visible"), 2200,
  );
}

/* Re-rank the selected node's branch to match the current curiosity.
 * Children that drop out of the new top-10 fade out; new picks fade in.
 * The selected node's own place on the map doesn't move. Falls back to
 * just refreshing the panel if the selected node isn't expanded. */
async function rerankSelectedBranch() {
  const n = nodeMap.get(state.selectedId);
  if (!n || n.isNote) return;
  // Always refresh the panel so the card list matches the slider.
  const panelPromise = renderPanelRecommendations();
  if (!n.expanded) { await panelPromise; return; }

  let data;
  try { data = await fetchBlindspot(n.id, state.curiosity); }
  catch { await panelPromise; return; }

  const newRecs = data.recommendations;
  const newTitles = newRecs.map(r => r.title);
  const newSet = new Set(newTitles);
  const recByTitle = new Map(newRecs.map(r => [r.title, r]));

  // Children this node introduced — these are the ones we own and can
  // swap out when the slider changes. Nodes that happen to coincide with
  // the new picks stay in place.
  const currentChildren = nodes
    .filter(nd => nd.addedBy === n.id)
    .map(nd => nd.id);
  const currentSet = new Set(currentChildren);
  const leaving = currentChildren.filter(id => !newSet.has(id));
  const arriving = newTitles.filter(id => !currentSet.has(id));

  if (!leaving.length && !arriving.length) {
    showChangeCount(0);
    await panelPromise;
    return;
  }

  showChangeCount(Math.max(leaving.length, arriving.length));

  // Fade leaving nodes + their edges out, then remove.
  const fadeOutPromises = leaving.map(id => new Promise(res => {
    const sel = gNodes.selectAll(`g.node[data-id="${CSS.escape(id)}"]`);
    sel.transition().duration(300).style("opacity", 0).on("end", res);
  }));
  // Fade the edges owned by n to leaving targets.
  gEdges.selectAll("path.edge")
    .filter(function(e) {
      const src = typeof e.source === "string" ? e.source : e.source.id;
      const dst = typeof e.target === "string" ? e.target : e.target.id;
      return src === n.id && !newSet.has(dst);
    })
    .transition().duration(260).style("opacity", 0);

  await Promise.all(fadeOutPromises);

  for (const id of leaving) removeNodeAndIncidentEdges(id);

  // Add arriving nodes seeded around the parent, bias toward the free
  // angle so new blooms don't clash with surviving children.
  const seeds = seedPositionsForChildren(n, arriving.length);
  arriving.forEach((title, i) => {
    const rec = recByTitle.get(title);
    if (!nodeMap.has(title)) {
      addNode({
        id: title, display: rec.display, label: rec.label,
        beh_rank: rec.behavioral_rank, sem_rank: rec.semantic_rank,
        rank_difference: rec.rank_difference, beh_sim: rec.behavioral_sim,
        intro_short: rec.intro,
        parentId: n.id, addedBy: n.id,
        x: seeds[i].x, y: seeds[i].y,
      });
    }
    addEdge(n.id, title, {
      label: rec.label, beh_sim: rec.behavioral_sim, ownedBy: n.id,
    });
  });

  restartSim(0.55);
  renderGraph();

  // Fade arriving nodes in from 0.
  for (const title of arriving) {
    gNodes.selectAll(`g.node[data-id="${CSS.escape(title)}"]`)
      .style("opacity", 0)
      .transition().duration(380).style("opacity", 1);
  }

  setTimeout(freezeNodes, SETTLE_MS);
  await panelPromise;
}

/* Tooltips */
function showTooltip(el, x, y) {
  el.hidden = false;
  el.style.left = Math.max(10, Math.min(window.innerWidth - 340, x)) + "px";
  el.style.top = Math.max(10, Math.min(window.innerHeight - 220, y)) + "px";
}
function hideTooltip(el) { el.hidden = true; }
if (curiosityInfo) {
  curiosityInfo.addEventListener("mouseenter", (ev) => {
    const r = ev.target.getBoundingClientRect();
    showTooltip(curiosityTooltip, r.left - 16, r.bottom + 6);
  });
  curiosityInfo.addEventListener("mouseleave", () => hideTooltip(curiosityTooltip));
  curiosityInfo.addEventListener("focus", (ev) => {
    const r = ev.target.getBoundingClientRect();
    showTooltip(curiosityTooltip, r.left - 16, r.bottom + 6);
  });
  curiosityInfo.addEventListener("blur", () => hideTooltip(curiosityTooltip));
}
/* ============================================================
 * Filter chips
 * ============================================================ */

filterChips.forEach(btn => {
  btn.addEventListener("click", () => {
    const g = btn.dataset.group;
    state.filters[g] = !state.filters[g];
    btn.setAttribute("aria-pressed", state.filters[g] ? "true" : "false");
    renderGraph();
    if (state.view === "whitespace" && state.whitespaceData) {
      renderWhitespacePanel(state.whitespaceData);
    } else {
      renderPanelRecommendations();
    }
  });
});

/* ============================================================
 * View toggle
 * ============================================================ */

document.querySelectorAll("#view-toggle button").forEach(btn => {
  btn.addEventListener("click", () => goToView(btn.dataset.view));
});

/* ============================================================
 * White Space
 * ============================================================ */

// Only the "Use my own folder" row reveals the path field; either
// example collection hides it.
function syncVaultFields() {
  vaultOwnFields.hidden = !vaultOwn.checked;
}
vaultSampleJazz.addEventListener("change", syncVaultFields);
vaultSampleSleep.addEventListener("change", syncVaultFields);
vaultOwn.addEventListener("change", syncVaultFields);

document.getElementById("load-vault").addEventListener("click", loadWhitespace);

// "Change" on the loaded-state bar reopens the empty-state card over
// the map without discarding the current collection, so pressing
// Escape (or the X implied by picking the same thing again) brings
// the loaded view back.
if (wsChangeBtn) {
  wsChangeBtn.addEventListener("click", () => {
    wsClearLoadError();
    if (loadVaultBtn) {
      loadVaultBtn.disabled = false;
      loadVaultBtn.textContent = "Load collection";
    }
    state.wsShowCard = true;
    updateWhitespaceUI();
  });
}

// "?" tooltip beside the loaded-state bar.
if (wsBarInfo && wsBarTooltip) {
  const openTip = (ev) => {
    const r = ev.target.getBoundingClientRect();
    showTooltip(wsBarTooltip, r.left - 12, r.bottom + 6);
  };
  const closeTip = () => hideTooltip(wsBarTooltip);
  wsBarInfo.addEventListener("mouseenter", openTip);
  wsBarInfo.addEventListener("mouseleave", closeTip);
  wsBarInfo.addEventListener("focus", openTip);
  wsBarInfo.addEventListener("blur", closeTip);
}

function currentVaultChoice() {
  if (vaultSampleJazz.checked) return "sample-jazz";
  if (vaultSampleSleep.checked) return "sample-sleep";
  return "own";
}

function collectionDisplayName() {
  const choice = currentVaultChoice();
  if (choice in EXAMPLE_COLLECTIONS) return EXAMPLE_COLLECTIONS[choice].name;
  const path = (vaultPath.value || "").trim();
  if (!path) return "My notes";
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] || "My notes";
}

function collectionIsExample() {
  return currentVaultChoice() in EXAMPLE_COLLECTIONS;
}

function wsShowLoadError(message) {
  if (!wsEmptyError) return;
  wsEmptyError.textContent = message;
  wsEmptyError.hidden = false;
}
function wsClearLoadError() {
  if (!wsEmptyError) return;
  wsEmptyError.hidden = true;
  wsEmptyError.textContent = "";
}

// Which precomputed JSON file corresponds to each example collection.
// The static build does not run the encoder in the browser, so only
// the two shipped examples can be loaded.
const WS_STATIC_FILES = {
  "sample-jazz":  "vault",
  "sample-sleep": "sleep",
};

async function loadWhitespace() {
  clearMap();
  const choice = currentVaultChoice();
  if (!(choice in WS_STATIC_FILES)) {
    // "Use my own folder" is disabled in the static site; if it ever
    // slips through, give the same message as the picker's note.
    wsShowLoadError("Runs in the local version only.");
    return;
  }
  wsClearLoadError();
  let originalLabel = "Load collection";
  if (loadVaultBtn) {
    originalLabel = loadVaultBtn.textContent;
    loadVaultBtn.disabled = true;
    loadVaultBtn.textContent = "Loading…";
  }
  const key = WS_STATIC_FILES[choice];
  const tag = hideCoveredInput.checked ? "hide" : "all";
  let data;
  try {
    const r = await fetch(`${DATA_BASE}/whitespace/${key}_${tag}.json`);
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    data = await r.json();
  } catch (err) {
    if (loadVaultBtn) {
      loadVaultBtn.disabled = false;
      loadVaultBtn.textContent = originalLabel;
    }
    wsShowLoadError(`Couldn't load that collection: ${err.message}`);
    return;
  }

  // Record the display name and example flag on the data so a later
  // restoreWhitespace can repopulate the bar without re-reading the
  // radio buttons.
  data.collectionName = collectionDisplayName();
  data.collectionIsExample = collectionIsExample();

  // Wait for the wrapper to have a real size before placing nodes.
  await new Promise(afterLayout);
  syncSvgSize();
  const rect = canvasRect();
  const cx = rect.w / 2, cy = rect.h / 2;

  // Inner ring holds the note cards; outer ring holds the suggested
  // topics. Each topic is placed at the angle of the mean unit vector
  // to its connected notes, so edges tend to run radially outward
  // instead of crossing the centre.
  const n_notes = Math.max(1, data.notes.length);
  const n_topics = Math.max(1, data.suggestions.length);
  const innerR = Math.max(200, n_notes * 44);
  const outerR = Math.max(540, n_topics * 50);

  const notePositions = new Map();
  data.notes.forEach((note, i) => {
    const a = -Math.PI / 2 + 2 * Math.PI * i / n_notes;
    const nx = cx + innerR * Math.cos(a);
    const ny = cy + innerR * Math.sin(a);
    const id = `note:${note.name}`;
    addNode({ id, display: note.name, isNote: true, x: nx, y: ny });
    const nn = nodeMap.get(id);
    nn.fx = nx; nn.fy = ny;
    nn.collideR = labelWidthEstimate(nn) / 2 + 26;
    notePositions.set(note.name, { x: nx, y: ny });
  });

  // Ideal angle per suggestion = direction of the mean unit vector from
  // the map centre to each connected note.
  const items = data.suggestions.map(s => {
    let sumX = 0, sumY = 0, count = 0;
    for (const nt of s.notes) {
      const np = notePositions.get(nt);
      if (!np) continue;
      const dx = np.x - cx, dy = np.y - cy;
      const mag = Math.sqrt(dx * dx + dy * dy);
      if (mag > 0) { sumX += dx / mag; sumY += dy / mag; count++; }
    }
    const vMag = Math.sqrt(sumX * sumX + sumY * sumY);
    const idealAngle = (count > 0 && vMag > 0.01)
      ? Math.atan2(sumY, sumX)
      : -Math.PI / 2;
    return { s, idealAngle };
  });

  // Space the topics around the ring: sort by ideal angle, then enforce
  // a minimum angular gap so no two end up on top of each other. If the
  // range overflows 2π, fall back to even distribution.
  items.sort((a, b) => a.idealAngle - b.idealAngle);
  const minGap = (2 * Math.PI) / n_topics * 0.75;
  let prev = items.length ? items[0].idealAngle : 0;
  const placed = items.map((it, i) => {
    let angle = i === 0 ? it.idealAngle : Math.max(it.idealAngle, prev + minGap);
    prev = angle;
    return { ...it, angle };
  });
  const span = placed.length ? placed[placed.length - 1].angle - placed[0].angle : 0;
  if (span > 2 * Math.PI - minGap) {
    // Overflow — distribute evenly keeping the sorted order.
    placed.forEach((p, i) => {
      p.angle = -Math.PI / 2 + 2 * Math.PI * i / placed.length;
    });
  }

  placed.forEach(({ s, angle }) => {
    const tx = cx + outerR * Math.cos(angle);
    const ty = cy + outerR * Math.sin(angle);
    addNode({
      id: s.article, display: s.display, label: s.label,
      beh_rank: 1, intro_short: s.intro,
      isTopic: true,
      x: tx, y: ty,
    });
    const tn = nodeMap.get(s.article);
    tn.fx = tx; tn.fy = ty;
    tn.collideR = labelWidthEstimate(tn) / 2 + 14;
    for (const nt of s.notes) {
      addEdge(`note:${nt}`, s.article, { label: s.label, beh_sim: 0.6 });
    }
  });

  restartSim(0.6);
  renderGraph();
  state.whitespaceData = data;  // cached for the view snapshot
  state.wsShowCard = false;     // load succeeded — hide the card
  renderWhitespacePanel(data);
  // Reset the Load button so a later visit to the card shows the
  // default label again.
  if (loadVaultBtn) {
    loadVaultBtn.disabled = false;
    loadVaultBtn.textContent = "Load collection";
  }
  updateWhitespaceUI();
  setTimeout(() => { freezeNodes(); fitTo(nodes.map(n => n.id), 500); }, 180);
}

/* ------------------------------------------------------------
 * Whitespace highlight: hover / select a node to pick out its
 * connected subset and dim the rest. A click sticks the highlight
 * until the user clicks the empty canvas or the same node again.
 * ---------------------------------------------------------- */

let wsStickyId = null;

function wsConnected(id) {
  const out = new Set([id]);
  for (const e of edges) {
    const src = typeof e.source === "string" ? e.source : e.source.id;
    const dst = typeof e.target === "string" ? e.target : e.target.id;
    if (src === id) out.add(dst);
    if (dst === id) out.add(src);
  }
  return out;
}

function wsApplyHighlight(id) {
  if (!id) { wsClearHighlight(); return; }
  const connected = wsConnected(id);
  gNodes.selectAll("g.node").each(function(d) {
    const sel = d3.select(this);
    sel.classed("ws-dim", !connected.has(d.id));
    sel.classed("ws-hi", connected.has(d.id));
  });
  gEdges.selectAll("path.edge").each(function(e) {
    const sel = d3.select(this);
    const src = typeof e.source === "string" ? e.source : e.source.id;
    const dst = typeof e.target === "string" ? e.target : e.target.id;
    const active = src === id || dst === id;
    sel.classed("ws-active", active);
    sel.classed("ws-dim", !active);
  });
}

function wsClearHighlight() {
  gNodes.selectAll("g.node").classed("ws-dim", false).classed("ws-hi", false);
  gEdges.selectAll("path.edge").classed("ws-dim", false).classed("ws-active", false);
}

function wsHover(id, on) {
  if (wsStickyId) return;  // sticky takes precedence
  if (on) wsApplyHighlight(id);
  else wsClearHighlight();
}

function wsSelect(id) {
  if (wsStickyId === id) {
    wsStickyId = null;
    wsClearHighlight();
    panelSections.querySelectorAll(".ws-row.selected")
      .forEach(r => r.classList.remove("selected"));
    return;
  }
  wsStickyId = id;
  wsApplyHighlight(id);
  // Scroll the corresponding row into view (topics only; note ids are
  // prefixed with "note:" and don't have inspector rows).
  if (!id.startsWith("note:")) {
    panelSections.querySelectorAll(".ws-row.selected")
      .forEach(r => r.classList.remove("selected"));
    const row = panelSections.querySelector(`.ws-row[data-id="${CSS.escape(id)}"]`);
    if (row) {
      row.classList.add("selected");
      row.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }
}

// Clicking blank canvas clears the sticky highlight.
svg.on("click", () => {
  if (state.view === "whitespace" && wsStickyId) {
    wsStickyId = null;
    wsClearHighlight();
    panelSections.querySelectorAll(".ws-row.selected")
      .forEach(r => r.classList.remove("selected"));
  }
});

function updateWhitespaceUI() {
  // In My notes, show the empty-state card when state.wsShowCard is
  // true, otherwise show the slim loaded bar (if a collection is
  // loaded). The two are mutually exclusive — the bar never appears
  // while the card is open. Everywhere else both are hidden via CSS.
  const inView = state.view === "whitespace";
  const showCard = Boolean(state.wsShowCard);
  const loaded = Boolean(state.whitespaceData);
  if (whitespaceControls) whitespaceControls.hidden = !inView || !showCard;
  if (whitespaceLoadedBar) whitespaceLoadedBar.hidden = !inView || showCard || !loaded;
  // Inspector empty-state copy is view-dependent: in My notes before
  // any collection is loaded, prompt for one; everywhere else the
  // standard "Select an article" line is correct.
  if (panelEmpty) {
    panelEmpty.textContent = (inView && !loaded)
      ? "Choose a collection to begin."
      : "Select an article to open it here.";
  }
  if (loaded && inView) {
    const d = state.whitespaceData;
    // Examples lead with a small "Example" prefix so the two shipped
    // collections are visibly flagged; the user's own folder shows its
    // folder name alone.
    const isExample = Boolean(d.collectionIsExample);
    if (wsBarPrefix) wsBarPrefix.hidden = !isExample;
    if (wsBarPrefixDot) wsBarPrefixDot.hidden = !isExample;
    if (wsBarName) wsBarName.textContent = d.collectionName || "My notes";
    if (wsBarCount) {
      const n = d.notes.length;
      wsBarCount.textContent = `${n} ${n === 1 ? "note" : "notes"}`;
    }
  }
}

function renderWhitespacePanel(data) {
  panelEmpty.hidden = true; panelBody.hidden = false;
  if (panelMeta) panelMeta.textContent = "";
  if (panelImage) { panelImage.hidden = true; panelImage.removeAttribute("src"); }
  panelTitle.textContent = "Missing from your notes";
  const visibleTopics = data.suggestions.filter(
    s => state.filters[s.label] !== false,
  );
  const nNotes = data.notes.length;
  panelIntro.innerHTML = "";
  const subline = document.createElement("span");
  subline.textContent =
    `${visibleTopics.length} ${visibleTopics.length === 1 ? "topic" : "topics"} ` +
    `related to your ${nNotes} ${nNotes === 1 ? "note" : "notes"}`;
  panelIntro.appendChild(subline);
  panelConnection.style.display = "none";
  panelExplore.style.display = "none";
  panelWiki.style.display = "none";

  panelSections.innerHTML = "";
  for (const s of visibleTopics) {
    panelSections.appendChild(makeWsRow(s, data.folder));
  }
  if (!visibleTopics.length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.style.fontSize = "14px";
    p.textContent = "No suggestions in the selected filters.";
    panelSections.appendChild(p);
  }
}

function makeWsRow(s, _folder) {
  const row = document.createElement("div");
  row.className = "ws-row"; row.dataset.id = s.article;

  const title = document.createElement("div");
  title.className = "ws-row-title";
  title.textContent = s.display;
  row.appendChild(title);

  // Names of the suggesting notes as small chips.
  const chipRow = document.createElement("div");
  chipRow.className = "ws-row-chips";
  for (const noteName of s.notes) {
    const chip = document.createElement("span");
    chip.className = "ws-row-note-chip";
    chip.textContent = noteName;
    chipRow.appendChild(chip);
  }
  row.appendChild(chipRow);

  if (s.intro) {
    const intro = document.createElement("p");
    intro.className = "ws-row-intro";
    intro.textContent = firstSentence(s.intro);
    row.appendChild(intro);
  }

  // "Save as note" needs to write a file into the user's folder, which
  // the browser can't do without the local backend. The button is
  // intentionally omitted on the static site.

  row.addEventListener("mouseenter", () => {
    highlightById(s.article, true);
    wsHover(s.article, true);
  });
  row.addEventListener("mouseleave", () => {
    highlightById(s.article, false);
    wsHover(s.article, false);
  });
  row.addEventListener("click", () => wsSelect(s.article));
  return row;
}

/* ============================================================
 * Model Lab
 * ============================================================ */

async function renderLab() {
  labEl.innerHTML = '<p class="muted" style="color: var(--lab-fg-secondary, #C9C6BB);">Loading…</p>';
  let data;
  try {
    const r = await fetch(`${DATA_BASE}/lab.json`);
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    data = await r.json();
  } catch (err) {
    labEl.innerHTML = `<p class="muted">Failed: ${err.message}</p>`;
    return;
  }

  const ctx = extractLabNumbers(data);

  labEl.innerHTML = "";
  const container = document.createElement("div");
  container.className = "lab-container";
  labEl.appendChild(container);

  container.appendChild(renderLabHeader(ctx));
  container.appendChild(renderLabAbout(ctx));
  container.appendChild(renderLabHowItWorks(ctx));
  container.appendChild(renderLabPerformance(ctx));
  container.appendChild(renderLabRelevanceNovelty(ctx));
  container.appendChild(renderLabTraining(ctx));
  container.appendChild(renderLabLimitations(ctx));
  container.appendChild(renderLabTechnicalDetails(ctx));
}

/* Pull every measured value the lab needs from the test CSVs. The copy
 * vs. CSV comparison that used to run here now lives in
 * scripts/check_copy.py so a stale number cannot replace the page with
 * an error for a visitor. */
function extractLabNumbers(data) {
  const findCsv = n => data.csvs.find(t => t.name === n);
  const notRev = r => r["group"] === "not_reverse_in_train";

  const bRows = findCsv("test_baselines.csv")?.rows || [];
  const fRows = findCsv("test_finetuned.csv")?.rows || [];
  const allRows = [...bRows, ...fRows];
  const row = name => allRows.find(r => r["baseline"] === name && notRev(r));

  const bge = row("BAAI/bge-small-en-v1.5");
  const fin = row("bge_small_finetuned");

  const recallImp = bge && fin
    ? ((fin.recall_at_10 - bge.recall_at_10) / bge.recall_at_10) * 100
    : null;
  const ndcgImp = bge && fin
    ? ((fin.ndcg_at_10 - bge.ndcg_at_10) / bge.ndcg_at_10) * 100
    : null;

  const dRows = findCsv("test_disagreement.csv")?.rows || [];
  const dRow = lab => dRows.find(r => r.label === lab && notRev(r));
  const shared = dRow("both")?.fraction_real;
  const discovery = dRow("behavioral_only")?.fraction_real;
  const textMatch = dRow("semantic_only")?.fraction_real;

  return {
    data, allRows,
    bge, fin,
    recallImp, ndcgImp,
    shared, discovery, textMatch,
  };
}

/* ------------------------------------------------------------
 * Section 8 — Technical details
 * ---------------------------------------------------------- */

const TECH_TABLE_ORDER = [
  "popularity",
  "reverse_clicks",
  "co_target",
  "co_target_weighted",
  "tfidf",
  "all-MiniLM-L6-v2",
  "all-mpnet-base-v2",
  "BAAI/bge-small-en-v1.5",
  "bge_small_finetuned",
];
const TECH_TABLE_LABELS = {
  "popularity": "Most popular",
  "reverse_clicks": "Reverse clicks",
  "co_target": "Co-target",
  "co_target_weighted": "Co-target (weighted)",
  "tfidf": "TF-IDF",
  "all-MiniLM-L6-v2": "MiniLM",
  "all-mpnet-base-v2": "MPNet",
  "BAAI/bge-small-en-v1.5": "BGE-small (original)",
  "bge_small_finetuned": "BGE-small (fine-tuned)",
};

function renderLabTechnicalDetails(ctx) {
  const section = document.createElement("section");
  section.className = "lab-section";
  const body = document.createElement("div");
  body.className = "lab-section-body";

  const h2 = document.createElement("h2");
  h2.textContent = "Technical details";
  section.appendChild(h2);

  const rows = [
    {
      title: "Dataset preparation and train/test split",
      html: `
        <p>The source data is the November 2026 English Wikipedia clickstream, one row per (source → target) pair with a count of referred clicks that month. <code>scripts/download_data.py</code> fetches the gzipped TSV (441 MB), and <code>scripts/build_dataset.py</code> keeps only the <code>link</code> type of click, removes navigation and disambiguation pages (<code>List_of</code>, <code>Deaths_in</code>, <code>Main_Page</code>, anything containing <code>(disambiguation)</code>) and restricts to the 100,000 most-clicked-into articles so every evaluation source has at least some fan-out.</p>
        <p>For every (prev, curr) edge, <code>share</code> records the fraction of clicks leaving <code>prev</code> that went to <code>curr</code>; this is what the loss re-weights by. Sources are split 80 / 10 / 10 into train, validation and test — split by source title rather than by individual click, so no source's outgoing clicks straddle two splits.</p>
        <p>After filtering and splitting:</p>
        <ul>
          <li>Train: 2,232,744 pairs</li>
          <li>Validation: 279,698 pairs</li>
          <li>Test: 280,609 pairs</li>
          <li>Unique articles across splits: 99,992</li>
          <li>Article intros scraped from Wikipedia: 99,949 (43 articles had no intro cached)</li>
        </ul>
        <p>Every pair is annotated with a <code>reverse_in_train</code> flag used by the metrics below.</p>
      `,
    },
    {
      title: "Model architecture and training parameters",
      html: `
        <p>The base encoder is <a href="https://huggingface.co/BAAI/bge-small-en-v1.5" target="_blank" rel="noopener">BAAI/bge-small-en-v1.5</a>, a 384-dimensional sentence-transformer. Fine-tuning uses the InfoNCE in-batch contrastive loss in <code>src/white_space/loss.py</code>: within each batch, each source's own target is the positive example and the other targets are negatives; the model is pushed to score its paired target higher than every other.</p>
        <ul>
          <li>Loss: in-batch contrastive (temperature 0.05)</li>
          <li>Optimizer: AdamW, learning rate 2e-5</li>
          <li>Sampled training pairs: 500,000 (sampled with weight = <code>share</code>, with replacement)</li>
          <li>Epochs: 1</li>
          <li>Batch size: 128</li>
          <li>Training steps: 3,907 (ceil(500,000 / 128))</li>
          <li>Maximum sequence length: 128 tokens</li>
          <li>Hardware: Google Colab T4 GPU; ≈7,084 s wall-clock (~2 hours)</li>
        </ul>
        <p>Both the pretrained and fine-tuned encoders embed every article's intro once; the recommender is the k-nearest neighbour under cosine similarity of those embeddings, with the source masked out.</p>
      `,
    },
    {
      title: "Reversed-pair overlap",
      html: `
        <p>Many validation / test pairs (A → B) have their reverse (B → A) already in train. Click-only methods that lean on the reverse edge — co-target in particular — can look very strong on these pairs for the wrong reason, because they're effectively memorising the reverse that the model already saw during training.</p>
        <p><code>scripts/build_dataset.py</code> records a <code>reverse_in_train</code> flag on every held-out pair. The evaluation in <code>src/white_space/evaluate.py</code> then reports all metrics three ways: <code>all</code> (every pair), <code>reverse_in_train</code> (only pairs whose reverse is in train) and <code>not_reverse_in_train</code> (only pairs whose reverse is not). The stricter test subset the report leads with is the last group — the one where click-only methods can't lean on the reverse edge they saw during training.</p>
      `,
    },
    {
      title: "Complete evaluation results",
      html: "", // populated below
    },
    {
      title: "Data sources and GitHub repository",
      html: `
        <ul>
          <li><a href="https://dumps.wikimedia.org/other/clickstream/" target="_blank" rel="noopener">Wikipedia clickstream dumps</a> — the November 2026 English release.</li>
          <li><a href="https://en.wikipedia.org/w/api.php" target="_blank" rel="noopener">MediaWiki API</a> (extracts module) — for the article introductions.</li>
          <li><a href="https://huggingface.co/BAAI/bge-small-en-v1.5" target="_blank" rel="noopener">BAAI/bge-small-en-v1.5</a> — base encoder, fine-tuned here.</li>
          <li><a href="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2" target="_blank" rel="noopener">all-MiniLM-L6-v2</a> and <a href="https://huggingface.co/sentence-transformers/all-mpnet-base-v2" target="_blank" rel="noopener">all-mpnet-base-v2</a> — additional text-similarity baselines.</li>
          <li><a href="https://github.com/elysia-suhandinata/white-space" target="_blank" rel="noopener">github.com/elysia-suhandinata/white-space</a> — code, results CSVs and figures. The data + model artefacts bundle lives on the <a href="https://github.com/elysia-suhandinata/white-space/releases/tag/data-v1" target="_blank" rel="noopener">data-v1 release</a>.</li>
        </ul>
      `,
    },
  ];

  // Build the evaluation table row from the test CSVs.
  const tableRows = TECH_TABLE_ORDER
    .map(name => {
      const r = ctx.allRows.find(x => x["baseline"] === name && x["group"] === "not_reverse_in_train");
      return r ? { ...r, label: TECH_TABLE_LABELS[name] } : null;
    })
    .filter(Boolean);
  const fmt = (v, digits) => (v == null || Number.isNaN(v)) ? "—" : v.toFixed(digits);
  // Coverage is stored as a 0–1 fraction in the CSVs; show it as a
  // one-decimal percentage so the row matches the README's table.
  const fmtPct = v => (v == null || Number.isNaN(v)) ? "—" : (v * 100).toFixed(1) + "%";
  const tableHtml = `
    <p>All numbers are from <code>results/test_baselines.csv</code> and <code>results/test_finetuned.csv</code> on the <code>not_reverse_in_train</code> group.</p>
    <table class="lab-tech-table">
      <thead>
        <tr><th>Method</th><th>Recall@10</th><th>NDCG@10</th><th>Novelty</th><th>Coverage</th></tr>
      </thead>
      <tbody>
        ${tableRows.map(r => `
          <tr${r["baseline"] === "bge_small_finetuned" ? ' class="highlight"' : ""}>
            <td>${r.label}</td>
            <td>${fmt(r["recall_at_10"], 4)}</td>
            <td>${fmt(r["ndcg_at_10"], 4)}</td>
            <td>${fmt(r["novelty"], 2)}</td>
            <td>${fmtPct(r["coverage"])}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
    <p>Reverse clicks scores zero on this subset by construction — it can only recommend articles whose reversed (B → A) pair is already in train, and the subset by definition excludes those pairs.</p>
  `;
  rows[3].html = tableHtml;

  for (const row of rows) {
    const d = document.createElement("details");
    d.className = "lab-tech-row";
    d.innerHTML = `
      <summary><span>${row.title}</span><span class="plus">+</span></summary>
      <div class="lab-tech-body">${row.html}</div>
    `;
    body.appendChild(d);
  }

  section.appendChild(body);
  return section;
}

/* ------------------------------------------------------------
 * Section 7 — Limitations
 * ---------------------------------------------------------- */

function renderLabLimitations(_ctx) {
  const section = document.createElement("div");
  section.className = "lab-limitations";
  section.innerHTML = `
    <h2>Limitations</h2>
    <p>Wikipedia clicks are influenced by existing hyperlinks, article popularity, and current events. The results demonstrate improved prediction of reader behavior, but further research is needed to establish whether the recommendations improve knowledge discovery.</p>
  `;
  return section;
}

/* ------------------------------------------------------------
 * Section 6 — Model training
 * ---------------------------------------------------------- */

function renderLabTraining(ctx) {
  const section = document.createElement("section");
  section.className = "lab-section";
  const body = document.createElement("div");
  body.className = "lab-section-body";

  const h2 = document.createElement("h2");
  h2.textContent = "Model training";
  section.appendChild(h2);

  const lead = document.createElement("p");
  lead.className = "lead";
  lead.textContent = "BGE-small was fine-tuned in PyTorch using contrastive learning on Wikipedia clickstream data.";
  body.appendChild(lead);

  // Four-column strip with hairlines.
  const strip = document.createElement("div");
  strip.className = "lab-train-strip";
  strip.innerHTML = `
    <div>
      <div class="lab-train-num">500,000</div>
      <div class="lab-train-caption">Sampled article pairs</div>
    </div>
    <div>
      <div class="lab-train-num">3,907</div>
      <div class="lab-train-caption">Training steps</div>
    </div>
    <div>
      <div class="lab-train-num">128</div>
      <div class="lab-train-caption">Batch size</div>
    </div>
    <div>
      <div class="lab-train-num">~2 hours</div>
      <div class="lab-train-caption">Colab T4 GPU</div>
    </div>
  `;
  body.appendChild(strip);

  // Loss chart in a card.
  const card = document.createElement("div");
  card.className = "lab-card";
  card.appendChild(renderLabLossChart(ctx));
  body.appendChild(card);

  const p = document.createElement("p");
  p.textContent = "Training loss decreased from approximately 2.0 to 0.95, indicating that the model improved at distinguishing observed article connections from other pairs within its training batches.";
  body.appendChild(p);

  section.appendChild(body);
  return section;
}

function renderLabLossChart(ctx) {
  const lossCsv = ctx.data.csvs.find(t => t.name === "train_loss.csv");
  const rows = (lossCsv?.rows || [])
    .filter(r => r["step"] != null && r["loss"] != null)
    .map(r => ({ step: +r["step"], loss: +r["loss"] }))
    .sort((a, b) => a.step - b.step);

  const widthRef = labEl.clientWidth || window.innerWidth;
  const outerW = Math.min(820, Math.max(540, widthRef - 220));
  const H = 320;
  const margin = { top: 20, right: 24, bottom: 46, left: 54 };

  const maxStep = rows.length ? rows[rows.length - 1].step : 3906;
  const maxLoss = Math.max(2.2, d3.max(rows, r => r.loss) || 2.2);
  const xScale = d3.scaleLinear().domain([0, maxStep]).range([margin.left, outerW - margin.right]);
  const yScale = d3.scaleLinear().domain([0, Math.ceil(maxLoss * 10) / 10]).range([H - margin.bottom, margin.top]);

  const svg = d3.create("svg")
    .attr("class", "lab-loss-chart")
    .attr("viewBox", `0 0 ${outerW} ${H}`)
    .attr("preserveAspectRatio", "xMidYMid meet");

  // Faint horizontal gridlines at every 0.5.
  const yTicks = [];
  for (let v = 0; v <= yScale.domain()[1] + 0.01; v += 0.5) yTicks.push(Math.round(v * 10) / 10);
  for (const t of yTicks) {
    svg.append("line")
      .attr("class", "gridline")
      .attr("x1", margin.left).attr("x2", outerW - margin.right)
      .attr("y1", yScale(t)).attr("y2", yScale(t));
    svg.append("text")
      .attr("class", "axis-tick")
      .attr("x", margin.left - 10).attr("y", yScale(t) + 4)
      .attr("text-anchor", "end")
      .text(t.toFixed(1));
  }

  // X-axis ticks at 0, 1000, 2000, 3000, maxStep.
  const xTicks = [0, 1000, 2000, 3000];
  if (maxStep > 3000) xTicks.push(maxStep);
  for (const t of xTicks) {
    svg.append("text")
      .attr("class", "axis-tick")
      .attr("x", xScale(t)).attr("y", H - margin.bottom + 18)
      .attr("text-anchor", "middle")
      .text(t.toLocaleString());
  }
  svg.append("text")
    .attr("class", "axis-title")
    .attr("x", (margin.left + outerW - margin.right) / 2)
    .attr("y", H - 6)
    .attr("text-anchor", "middle")
    .text("Training step");
  svg.append("text")
    .attr("class", "axis-title")
    .attr("x", -(H / 2))
    .attr("y", 18)
    .attr("transform", "rotate(-90)")
    .attr("text-anchor", "middle")
    .text("Contrastive loss");

  if (rows.length) {
    const line = d3.line()
      .x(d => xScale(d.step))
      .y(d => yScale(d.loss));
    // Faint per-step line.
    svg.append("path").attr("class", "per-step").attr("d", line(rows));
    // Amber rolling mean (window ~ 50 steps).
    const window = 50;
    const rolling = rows.map((r, i) => {
      const start = Math.max(0, i - window + 1);
      const slice = rows.slice(start, i + 1);
      const mean = slice.reduce((s, x) => s + x.loss, 0) / slice.length;
      return { step: r.step, loss: mean };
    });
    svg.append("path").attr("class", "rolling").attr("d", line(rolling));
  }

  return svg.node();
}

/* ------------------------------------------------------------
 * Section 5 — Relevance and novelty
 * ---------------------------------------------------------- */

function renderLabRelevanceNovelty(ctx) {
  const section = document.createElement("section");
  section.className = "lab-section";
  const body = document.createElement("div");
  body.className = "lab-section-body";

  const h2 = document.createElement("h2");
  h2.textContent = "Relevance and novelty";
  section.appendChild(h2);

  const lead = document.createElement("p");
  lead.className = "lead";
  lead.textContent = "The curiosity slider adjusts recommendations from semantically similar topics towards less common connections favored by the fine-tuned model.";
  body.appendChild(lead);

  const card = document.createElement("div");
  card.className = "lab-card";
  card.appendChild(renderLabScatter(ctx));
  body.appendChild(card);

  const p = document.createElement("p");
  p.textContent = "The Balanced setting achieved the highest NDCG@10. Moving towards Unexpected increased novelty but reduced agreement with observed reader behavior.";
  body.appendChild(p);

  const p2 = document.createElement("p");
  p2.className = "secondary";
  p2.textContent = "Here, novelty measures how uncommon the recommended articles are, rather than how surprising users find them.";
  body.appendChild(p2);

  section.appendChild(body);
  return section;
}

function renderLabScatter(ctx) {
  // Methods — one dot each, coloured by group.
  const methodGroups = {
    "co_target": "shared",
    "co_target_weighted": "shared",
    "tfidf": "text",
    "BAAI/bge-small-en-v1.5": "text",
    "all-MiniLM-L6-v2": "text",
    "all-mpnet-base-v2": "text",
    "bge_small_finetuned": "tuned",
  };
  const methodLabels = {
    "co_target": "Co-target",
    "co_target_weighted": "Weighted co-target",
    "tfidf": "TF-IDF",
    "BAAI/bge-small-en-v1.5": "BGE-small",
    "all-MiniLM-L6-v2": "MiniLM",
    "all-mpnet-base-v2": "MPNet",
    "bge_small_finetuned": "Fine-tuned BGE-small",
  };

  const methodPoints = Object.keys(methodGroups).map(name => {
    const r = ctx.allRows.find(x => x["baseline"] === name && x["group"] === "not_reverse_in_train");
    if (!r) return null;
    return {
      name,
      label: methodLabels[name],
      group: methodGroups[name],
      novelty: r["novelty"],
      ndcg: r["ndcg_at_10"],
    };
  }).filter(Boolean);

  // Slider points from results/test_slider.csv (five positions).
  const sliderCsv = ctx.data.csvs.find(t => t.name === "test_slider.csv");
  const sliderRows = (sliderCsv?.rows || [])
    .filter(r => r["group"] === "not_reverse_in_train")
    .sort((a, b) => a["curiosity"] - b["curiosity"]);
  const sliderPoints = sliderRows.map(r => ({
    curiosity: r["curiosity"],
    position: r["position"],
    novelty: r["novelty"],
    ndcg: r["ndcg_at_10"],
  }));

  // Chart geometry.
  const widthRef = labEl.clientWidth || window.innerWidth;
  const outerW = Math.min(820, Math.max(540, widthRef - 220));
  const H = 420;
  const margin = { top: 24, right: 32, bottom: 50, left: 54 };

  const xScale = d3.scaleLinear().domain([16.0, 18.0]).range([margin.left, outerW - margin.right]);
  const yScale = d3.scaleLinear().domain([0, 0.25]).range([H - margin.bottom, margin.top]);

  const svg = d3.create("svg")
    .attr("class", "lab-scatter")
    .attr("viewBox", `0 0 ${outerW} ${H}`)
    .attr("preserveAspectRatio", "xMidYMid meet");

  // Faint horizontal gridlines at 0, 0.05, 0.10, 0.15, 0.20, 0.25.
  const yTicks = [0, 0.05, 0.10, 0.15, 0.20, 0.25];
  for (const t of yTicks) {
    svg.append("line")
      .attr("class", "gridline")
      .attr("x1", margin.left).attr("x2", outerW - margin.right)
      .attr("y1", yScale(t)).attr("y2", yScale(t));
    svg.append("text")
      .attr("class", "axis-tick")
      .attr("x", margin.left - 10)
      .attr("y", yScale(t) + 4)
      .attr("text-anchor", "end")
      .text(t.toFixed(2));
  }

  // X-axis ticks at 16.0, 16.5, 17.0, 17.5, 18.0.
  const xTicks = [16.0, 16.5, 17.0, 17.5, 18.0];
  for (const t of xTicks) {
    svg.append("text")
      .attr("class", "axis-tick")
      .attr("x", xScale(t))
      .attr("y", H - margin.bottom + 18)
      .attr("text-anchor", "middle")
      .text(t.toFixed(1));
  }
  svg.append("text")
    .attr("class", "axis-title")
    .attr("x", (margin.left + outerW - margin.right) / 2)
    .attr("y", H - 8)
    .attr("text-anchor", "middle")
    .text("Novelty (higher = less popular articles)");
  svg.append("text")
    .attr("class", "axis-title")
    .attr("x", -(H / 2))
    .attr("y", 18)
    .attr("transform", "rotate(-90)")
    .attr("text-anchor", "middle")
    .text("NDCG@10");

  // Slider line + hollow markers.
  if (sliderPoints.length) {
    const pathD = sliderPoints
      .map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.novelty)},${yScale(p.ndcg)}`)
      .join(" ");
    svg.append("path").attr("class", "slider-line").attr("d", pathD);
    for (const p of sliderPoints) {
      svg.append("circle")
        .attr("class", "slider-marker")
        .attr("cx", xScale(p.novelty))
        .attr("cy", yScale(p.ndcg))
        .attr("r", 5);
    }
  }

  // Method dots.
  for (const p of methodPoints) {
    const cls = p.group === "tuned" ? "dot-tuned"
      : p.group === "shared" ? "dot-shared"
      : "dot-text";
    svg.append("circle")
      .attr("class", cls)
      .attr("cx", xScale(p.novelty))
      .attr("cy", yScale(p.ndcg))
      .attr("r", p.group === "tuned" ? 8 : 5.5);
  }

  // Non-overlapping labels. Hand-tuned per the TF-IDF / MPNet /
  // MiniLM / BGE-small cluster near x≈17.2–17.4, so no label sits over
  // a slider marker or crosses the slider line.
  const labelPlacements = {
    "co_target":              { dx: 0,    dy: -14, ha: "middle", va: "bottom" },
    "co_target_weighted":     { dx: 0,    dy: -14, ha: "middle", va: "bottom" },
    "tfidf":                  { dx: -0.15, dy: 0.015, ha: "end",   va: "middle" },
    "BAAI/bge-small-en-v1.5": { dx: -0.30, dy: 0.000, ha: "end",   va: "middle" },
    "all-MiniLM-L6-v2":       { dx: -0.22, dy: -0.020, ha: "end",   va: "middle" },
    "all-mpnet-base-v2":      { dx: 0.10,  dy: -0.020, ha: "start", va: "middle" },
    "bge_small_finetuned":    { dx: 0.08,  dy: 0.010,  ha: "start", va: "middle" },
  };
  for (const p of methodPoints) {
    const off = labelPlacements[p.name];
    if (!off) continue;
    const lx = xScale(p.novelty + off.dx);
    let ly;
    if (off.va === "bottom") ly = yScale(p.ndcg) + off.dy;
    else                     ly = yScale(p.ndcg + (off.dy || 0));
    const showLeader = Math.abs(off.dx) > 0.05 || Math.abs(off.dy) > 0.02;
    if (showLeader) {
      svg.append("line")
        .attr("class", "leader")
        .attr("x1", xScale(p.novelty)).attr("y1", yScale(p.ndcg))
        .attr("x2", lx).attr("y2", ly);
    }
    svg.append("text")
      .attr("class", "method-label" + (p.group === "tuned" ? " amber" : ""))
      .attr("x", lx).attr("y", ly + 4)
      .attr("text-anchor", off.ha)
      .text(p.label);
  }

  // Slider stop labels: Familiar / Balanced / Unexpected only.
  const sliderLabelOffsets = {
    "Familiar":   { dx: -0.14, dy: -0.020 },
    "Balanced":   { dx:  0.14, dy:  0.010 },
    "Unexpected": { dx:  0.00, dy: -0.020 },
  };
  for (const pos of Object.keys(sliderLabelOffsets)) {
    const p = sliderPoints.find(s => s.position === pos);
    if (!p) continue;
    const off = sliderLabelOffsets[pos];
    const lx = xScale(p.novelty + off.dx);
    const ly = yScale(p.ndcg + off.dy);
    svg.append("line")
      .attr("class", "leader")
      .attr("x1", xScale(p.novelty)).attr("y1", yScale(p.ndcg))
      .attr("x2", lx).attr("y2", ly);
    svg.append("text")
      .attr("class", "slider-label")
      .attr("x", lx).attr("y", ly + 4)
      .attr("text-anchor", off.dx > 0 ? "start" : off.dx < 0 ? "end" : "middle")
      .text(pos);
  }

  return svg.node();
}

/* ------------------------------------------------------------
 * Section 4 — Model performance
 * ---------------------------------------------------------- */

// Row order the copy asks for, bottom-to-top. Used by the bar chart.
const PERF_ORDER = [
  "popularity",
  "co_target",
  "all-MiniLM-L6-v2",
  "all-mpnet-base-v2",
  "BAAI/bge-small-en-v1.5",
  "tfidf",
  "co_target_weighted",
  "bge_small_finetuned",
];
const PERF_DISPLAY = {
  "popularity": "Most popular",
  "co_target": "Co-target",
  "co_target_weighted": "Co-target (weighted)",
  "tfidf": "TF-IDF",
  "all-MiniLM-L6-v2": "MiniLM",
  "all-mpnet-base-v2": "MPNet",
  "BAAI/bge-small-en-v1.5": "BGE-small (original)",
  "bge_small_finetuned": "BGE-small (fine-tuned)",
};

function renderLabPerformance(ctx) {
  const section = document.createElement("section");
  section.className = "lab-section";

  const body = document.createElement("div");
  body.className = "lab-section-body";

  const h2 = document.createElement("h2");
  h2.textContent = "Model performance";
  section.appendChild(h2);

  const lead = document.createElement("p");
  lead.className = "lead";
  lead.textContent = "The fine-tuned model was evaluated against eight baselines. Compared with the original BGE-small model, fine-tuning improved Recall@10 by 31% and NDCG@10 by 25%.";
  body.appendChild(lead);

  // The bar chart card.
  const chartCard = document.createElement("div");
  chartCard.className = "lab-card";
  chartCard.appendChild(renderLabBarChart(ctx));
  body.appendChild(chartCard);

  // Metric definitions.
  const split = document.createElement("div");
  split.className = "lab-metric-split";
  split.innerHTML = `
    <div class="lab-metric">
      <h4>Recall@10</h4>
      <p>The proportion of observed reader destinations recovered in the top ten recommendations.</p>
    </div>
    <div class="lab-metric">
      <h4>NDCG@10</h4>
      <p>How effectively those destinations are ranked, giving greater weight to more frequently clicked destinations.</p>
    </div>
  `;
  body.appendChild(split);

  const p = document.createElement("p");
  p.textContent = "The fine-tuned model achieved the highest NDCG@10 while nearly matching the recall of the strongest click-based baseline.";
  body.appendChild(p);

  // Subheading: Recommendation overlap.
  const sub = document.createElement("h3");
  sub.className = "lab-subheading";
  sub.textContent = "Recommendation overlap";
  body.appendChild(sub);

  const pct1 = v => (v * 100).toFixed(1) + "%";
  const overlap = document.createElement("div");
  overlap.className = "lab-overlap";
  overlap.innerHTML = `
    <div class="lab-card">
      <div class="lab-overlap-label shared">SHARED</div>
      <div class="lab-overlap-num shared">${pct1(ctx.shared)}</div>
    </div>
    <div class="lab-card amber">
      <div class="lab-overlap-label discovery">DISCOVERY</div>
      <div class="lab-overlap-num discovery">${pct1(ctx.discovery)}</div>
    </div>
    <div class="lab-card">
      <div class="lab-overlap-label semantic">TEXT MATCH</div>
      <div class="lab-overlap-num semantic">${pct1(ctx.textMatch)}</div>
    </div>
  `;
  body.appendChild(overlap);

  const cap = document.createElement("p");
  cap.className = "lab-caption";
  cap.textContent = "Percentage of recommendations in each category that matched observed reader clicks on the stricter test subset.";
  body.appendChild(cap);

  const p2 = document.createElement("p");
  p2.textContent = "Recommendations unique to the fine-tuned model were approximately twice as likely to match observed clicks as those unique to the original model.";
  body.appendChild(p2);

  section.appendChild(body);
  return section;
}

/* Horizontal grouped bars drawn natively in SVG on the dark card.
 * One row per method; Recall@10 above (sage), NDCG@10 below (slate);
 * the last (fine-tuned) row's NDCG bar, label and value render in amber
 * semi-bold. Values printed at the end of each bar. 0–0.25 scale. */
function renderLabBarChart(ctx) {
  const rows = PERF_ORDER.map(name => {
    const r = ctx.allRows.find(x => x["baseline"] === name && x["group"] === "not_reverse_in_train");
    return r ? { ...r, display: PERF_DISPLAY[name] } : null;
  }).filter(Boolean);

  const widthRef = labEl.clientWidth || window.innerWidth;
  const outerW = Math.min(820, Math.max(520, widthRef - 220));
  const labelW = 210;
  const paddingL = 20;
  const paddingR = 48;
  const rowH = 46;
  const barH = 8;
  const barGap = 6;
  const topGap = 12;
  const H = rowH * rows.length + topGap;
  const chartX0 = paddingL + labelW;
  const chartX1 = outerW - paddingR;
  const xScale = d3.scaleLinear().domain([0, 0.25]).range([chartX0, chartX1]);

  const head = document.createElement("div");
  head.className = "lab-chart-head";
  head.innerHTML = `
    <div class="lab-chart-legend">
      <span><span class="sw recall"></span>Recall@10</span>
      <span><span class="sw ndcg"></span>NDCG@10</span>
    </div>
    <div class="lab-chart-note">Stricter test subset · seven of eight baselines shown</div>
  `;

  const wrap = document.createElement("div");
  wrap.appendChild(head);

  const svg = d3.create("svg")
    .attr("class", "lab-bar-chart")
    .attr("viewBox", `0 0 ${outerW} ${H + 24}`)
    .attr("preserveAspectRatio", "xMidYMid meet");

  // X-axis ticks (0, 0.05, 0.10, 0.15, 0.20, 0.25) drawn as a baseline.
  const ticks = [0, 0.05, 0.10, 0.15, 0.20, 0.25];
  const axisY = H + 8;
  svg.append("line")
    .attr("class", "axis-line")
    .attr("x1", chartX0).attr("x2", chartX1)
    .attr("y1", axisY).attr("y2", axisY);
  for (const t of ticks) {
    const x = xScale(t);
    svg.append("line")
      .attr("class", "axis-line")
      .attr("x1", x).attr("x2", x)
      .attr("y1", axisY).attr("y2", axisY + 4);
    svg.append("text")
      .attr("class", "axis-tick")
      .attr("x", x).attr("y", axisY + 16)
      .attr("text-anchor", "middle")
      .text(t.toFixed(2));
  }

  rows.forEach((r, i) => {
    const yTop = topGap + i * rowH;
    const isHL = r["baseline"] === "bge_small_finetuned";

    // Method label, right-aligned in the 210px column.
    svg.append("text")
      .attr("class", "method-label" + (isHL ? " highlight" : ""))
      .attr("x", paddingL + labelW - 10)
      .attr("y", yTop + rowH / 2 + 4)
      .text(r.display);

    // Recall bar + value.
    const recall = r["recall_at_10"] || 0;
    const recallW = Math.max(0, xScale(recall) - chartX0);
    const recallY = yTop + rowH / 2 - barH - barGap / 2;
    svg.append("rect")
      .attr("class", "bar-recall")
      .attr("x", chartX0)
      .attr("y", recallY)
      .attr("width", recallW)
      .attr("height", barH);
    svg.append("text")
      .attr("class", "bar-value")
      .attr("x", chartX0 + recallW + 6)
      .attr("y", recallY + barH - 1)
      .text(recall.toFixed(4));

    // NDCG bar + value.
    const ndcg = r["ndcg_at_10"] || 0;
    const ndcgW = Math.max(0, xScale(ndcg) - chartX0);
    const ndcgY = yTop + rowH / 2 + barGap / 2;
    svg.append("rect")
      .attr("class", "bar-ndcg" + (isHL ? " highlight" : ""))
      .attr("x", chartX0)
      .attr("y", ndcgY)
      .attr("width", ndcgW)
      .attr("height", barH);
    svg.append("text")
      .attr("class", "bar-value" + (isHL ? " highlight" : ""))
      .attr("x", chartX0 + ndcgW + 6)
      .attr("y", ndcgY + barH - 1)
      .text(ndcg.toFixed(4));
  });

  const svgNode = svg.node();
  svgNode.style.height = `${H + 36}px`;
  wrap.appendChild(svgNode);
  return wrap;
}

/* ------------------------------------------------------------
 * Section 3 — How it works
 * ---------------------------------------------------------- */

function renderLabHowItWorks(_ctx) {
  const section = document.createElement("section");
  section.className = "lab-section";
  section.innerHTML = `
    <h2>How it works</h2>
    <div class="lab-section-body">
      <p>White Space compares two versions of the same embedding model.</p>
      <div class="lab-model-cards">
        <div class="lab-card">
          <div class="lab-card-label">ORIGINAL MODEL</div>
          <h3 class="lab-card-title">BGE-small</h3>
          <p class="lab-card-text">Recommends articles based on the similarity of their content.</p>
        </div>
        <div class="lab-card amber">
          <div class="lab-card-label amber">FINE-TUNED MODEL</div>
          <h3 class="lab-card-title">BGE-small fine-tuned on clickstream data.</h3>
          <p class="lab-card-text">Learns relationships from Wikipedia reader behavior.</p>
        </div>
      </div>
      <p>Recommendations in Explore are categorized according to which model identified them:</p>
      <div class="lab-category-row">
        <div class="lab-category"><span class="lab-dot semantic"></span><span><strong>Text Match</strong> Original model only.</span></div>
        <div class="lab-category"><span class="lab-dot discovery"></span><span><strong>Discovery</strong> Fine-tuned model only.</span></div>
        <div class="lab-category"><span class="lab-dot shared"></span><span><strong>Shared</strong> Both models.</span></div>
      </div>
    </div>
  `;
  return section;
}

/* ------------------------------------------------------------
 * Section 2 — About White Space
 * ---------------------------------------------------------- */

function renderLabAbout(_ctx) {
  const section = document.createElement("section");
  section.className = "lab-section";
  section.innerHTML = `
    <h2>About White Space</h2>
    <div class="lab-section-body">
      <p class="lead">White Space was inspired by SmallUniverse, a daily browser game where players connect seemingly unrelated topics. I wanted to explore whether the same idea could be applied to research and knowledge discovery.</p>
      <p class="secondary">Many recommendation tools identify related topics based on text similarity. This project investigates whether learning from how people navigate Wikipedia can uncover connections that these models miss.</p>
    </div>
  `;
  return section;
}

/* ------------------------------------------------------------
 * Section 1 — Header
 * ---------------------------------------------------------- */

function renderLabHeader(_ctx) {
  const section = document.createElement("section");
  section.className = "lab-section full lab-header";
  section.innerHTML = `
    <div class="lab-section-body">
      <h1>Model Lab</h1>
      <p class="lab-header-sub">An overview of the models, methodology, and experimental results behind White Space.</p>
      <div class="lab-stat-strip">
        <div>
          <div class="lab-stat-num amber">+25%</div>
          <div class="lab-stat-caption">Improvement in NDCG@10</div>
        </div>
        <div>
          <div class="lab-stat-num amber">+31%</div>
          <div class="lab-stat-caption">Improvement in Recall@10</div>
        </div>
        <div>
          <div class="lab-stat-num">2.8M</div>
          <div class="lab-stat-caption">Article-to-article connections</div>
        </div>
      </div>
    </div>
  `;
  return section;
}

/* ============================================================
 * Hover preview
 * ============================================================ */

let hoverTimer = null;
// Id of the node whose summary we're currently waiting on. Cleared when
// the pointer leaves or hovers a different node; the fetch-callback
// reads this before writing into the tooltip, so a sweep across the
// map never races a stale response into the current tooltip.
let hoverPendingId = null;
function onNodeHover(ev, d, on) {
  if (!on) {
    clearTimeout(hoverTimer);
    hoverPendingId = null;
    hoverCard.classList.remove("visible");
    hoverCard.hidden = true;
    if (d.id !== state.selectedId) highlightById(d.id, false);
    return;
  }
  highlightById(d.id, true);
  clearTimeout(hoverTimer);
  hoverTimer = setTimeout(() => {
    // Open the card immediately with the title, then fill in the
    // first sentence when Wikipedia's REST summary returns. While it
    // loads (or if it fails) the card shows the title only.
    hoverCard.hidden = false;
    hoverCard.querySelector(".hc-title").textContent = d.display;
    hoverCard.querySelector(".hc-body").textContent = "";
    const x = Math.min(window.innerWidth - 340 - PANEL_W, ev.clientX + 16);
    const y = Math.min(window.innerHeight - 100, ev.clientY + 16);
    hoverCard.style.left = x + "px"; hoverCard.style.top = y + "px";
    hoverCard.classList.add("visible");

    // Notes don't have a Wikipedia page.
    if (d.isNote) return;
    // Same cache fetchWikiSummary uses for the side panel, so each
    // article is only requested once per session.
    const forId = d.id;
    hoverPendingId = forId;
    fetchWikiSummary(forId).then(s => {
      if (hoverPendingId !== forId) return;
      if (!s) return;
      const preview = truncateToWord(s.intro || s.introShort || "", 140);
      if (preview) hoverCard.querySelector(".hc-body").textContent = preview;
    });
  }, HOVER_DELAY_MS);
}

/* ============================================================
 * Keyboard
 * ============================================================ */

window.addEventListener("keydown", (ev) => {
  const isInput = document.activeElement && document.activeElement.tagName === "INPUT";
  if (ev.key === "/" && !isInput) {
    ev.preventDefault();
    (state.view === "landing" ? landingInput : searchInput).focus();
  }
  if (ev.key === "Escape") {
    hoverCard.hidden = true; hoverCard.classList.remove("visible");
    hideTooltip(curiosityTooltip);
    if (wsBarTooltip) hideTooltip(wsBarTooltip);
    // In My notes, Escape closes the empty-state card provided a
    // collection is already loaded under it. Does nothing in the
    // first-visit case where no collection exists.
    if (state.view === "whitespace" && state.wsShowCard && state.whitespaceData) {
      state.wsShowCard = false;
      updateWhitespaceUI();
    }
  }
});

/* ============================================================
 * Resize
 * ============================================================ */

let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (state.view === "lab") renderLab();
    else if (nodes.length) fitTo(nodes.map(n => n.id), 300);
  }, 180);
});

/* ============================================================
 * Boot
 * ============================================================ */

// Boot used to fetch /api/hitrates for the legend; the legend was
// removed so there is nothing to fetch here. Model Lab computes its own
// hit rates from the test CSVs in renderLab.
