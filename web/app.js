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
const HOVER_DELAY_MS = 260;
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
 * API
 * ============================================================ */

async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
  return r.json();
}

async function fetchBlindspot(title, curiosity) {
  const cache = state.blindspotCache.get(title) ?? new Map();
  if (cache.has(curiosity)) return cache.get(curiosity);
  const q = `title=${encodeURIComponent(title)}&curiosity=${curiosity}`;
  const data = await api(`/api/blindspot?${q}`);
  cache.set(curiosity, data);
  state.blindspotCache.set(title, cache);
  return data;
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
const vaultSample = document.getElementById("vault-sample");
const vaultOwn = document.getElementById("vault-own");
const vaultOwnFields = document.getElementById("vault-own-fields");
const vaultPath = document.getElementById("vault-path");
const hideCoveredInput = document.getElementById("hide-covered");
const whitespaceLoadedBar = document.getElementById("whitespace-loaded-bar");
const wsEmptyError = document.getElementById("ws-empty-error");
const loadVaultBtn = document.getElementById("load-vault");
const wsBarName = document.getElementById("ws-bar-name");
const wsBarCount = document.getElementById("ws-bar-count");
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

/* Cache of Wikipedia summary thumbnails — fetched once per title, kept
 * alongside the node's intro. Missing or failed requests resolve to null
 * so the <img> stays hidden and the layout doesn't leave a gap. */
const imageCache = new Map();
async function fetchWikiImage(title) {
  if (imageCache.has(title)) return imageCache.get(title);
  try {
    const url = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title)}`;
    const r = await fetch(url);
    if (!r.ok) throw new Error("no summary");
    const d = await r.json();
    const src = d.thumbnail?.source || null;
    imageCache.set(title, src);
    return src;
  } catch {
    imageCache.set(title, null);
    return null;
  }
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

  // Wikipedia thumbnail: fetched lazily. If missing, stay hidden — never
  // leave a gap.
  if (panelImage) {
    panelImage.hidden = true;
    panelImage.removeAttribute("src");
    if (!n.isNote) {
      const forTitle = n.id;
      fetchWikiImage(forTitle).then(src => {
        if (!src) return;
        if (state.selectedId !== forTitle) return;  // user moved on
        panelImage.src = src;
        panelImage.hidden = false;
      });
    }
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
      clearMap();
      await loadWhitespace();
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
      try { matches = (await api(`/api/search?q=${encodeURIComponent(q)}&limit=12`)).matches; show(); }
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

vaultSample.addEventListener("change", () => vaultOwnFields.hidden = vaultSample.checked);
vaultOwn.addEventListener("change", () => vaultOwnFields.hidden = !vaultOwn.checked);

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

function collectionDisplayName() {
  if (vaultSample.checked) return "The evolution of jazz";
  const path = (vaultPath.value || "").trim();
  if (!path) return "My notes";
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] || "My notes";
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

async function loadWhitespace() {
  clearMap();
  const folder = vaultSample.checked ? "examples/vault" : vaultPath.value.trim();
  if (!folder) {
    wsShowLoadError("Enter a folder path or pick the sample collection.");
    return;
  }
  // Loading state: disable the button and show the pending label.
  wsClearLoadError();
  let originalLabel = "Load collection";
  if (loadVaultBtn) {
    originalLabel = loadVaultBtn.textContent;
    loadVaultBtn.disabled = true;
    loadVaultBtn.textContent = "Loading…";
  }
  let data;
  try {
    data = await api("/api/whitespace", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder, hide_covered: hideCoveredInput.checked }),
    });
  } catch (err) {
    // Keep the card open and show the error in it. Don't touch
    // state.whitespaceData — the previous collection (if any) survives.
    if (loadVaultBtn) {
      loadVaultBtn.disabled = false;
      loadVaultBtn.textContent = originalLabel;
    }
    wsShowLoadError(`Couldn't load that folder: ${err.message}`);
    return;
  }

  // Record the display name on the data so a later restoreWhitespace
  // can repopulate the bar without re-reading the radio buttons.
  data.collectionName = collectionDisplayName();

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
  if (loaded && inView) {
    const d = state.whitespaceData;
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

function makeWsRow(s, folder) {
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

  // Save-as-note icon button — hidden until the row is hovered or
  // selected. Floats in the top-right corner of the row.
  const save = document.createElement("button");
  save.className = "ws-row-save";
  save.setAttribute(
    "aria-label",
    "Save as note — adds a markdown note with this topic's intro and links back to the notes that suggested it",
  );
  save.title =
    "Adds a markdown note with this topic's intro and links back to the notes that suggested it";
  save.innerHTML = "+";
  save.addEventListener("click", async (ev) => {
    ev.stopPropagation(); save.disabled = true;
    try {
      await api("/api/save_note", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder, article: s.article, notes: s.notes }),
      });
      save.classList.add("saved");
      save.title = "Saved";
      save.innerHTML = "✓";
    } catch (err) {
      save.title = "Save failed";
      save.innerHTML = "!";
    }
  });
  row.appendChild(save);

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
  labEl.innerHTML = '<p class="muted">Loading…</p>';
  let data;
  try { data = await api("/api/results"); }
  catch (err) { labEl.innerHTML = `<p class="muted">Failed: ${err.message}</p>`; return; }

  // Model Lab reads only the test-split CSVs so every number on the
  // page matches the stricter held-out subset the report leads with.
  // /api/hitrates (used elsewhere by the legend) still reports
  // validation; it is not read here.
  const testDisagreement = data.csvs.find(t => t.name === "test_disagreement.csv");
  const rates = {};
  if (testDisagreement) {
    for (const row of testDisagreement.rows) {
      if (row["group"] === "not_reverse_in_train") {
        rates[row["label"]] = row["fraction_real"];
      }
    }
  }
  const disc = rates["behavioral_only"];
  const lk = rates["semantic_only"];
  const sh = rates["both"];
  const ratio = disc && lk ? (disc / lk) : null;

  labEl.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "lab-inner";
  labEl.appendChild(wrap);

  // Masthead
  const h1 = document.createElement("h1");
  h1.textContent = "Model Lab";
  wrap.appendChild(h1);
  const lede = document.createElement("p");
  lede.className = "lede";
  lede.textContent = "Experimental results from training a BGE encoder on Wikipedia click pairs, measured against the same encoder before fine-tuning on the held-out test split.";
  wrap.appendChild(lede);

  const pct = v => v != null ? `${(v * 100).toFixed(1)}%` : "—";

  // Numbered sections — editorial research-publication layout.
  const sections = [];

  // 01. Headline numbers
  sections.push({
    num: "01",
    title: "Where the two models agree, and where they don't",
    body: (() => {
      const frag = document.createDocumentFragment();
      const headline = document.createElement("div");
      headline.className = "headline";
      const stat = (big, cls, lbl, desc) => {
        const d = document.createElement("div"); d.className = "stat";
        d.innerHTML = `<div class="lbl">${lbl}</div><div class="big ${cls}">${big}</div><div class="desc">${desc}</div>`;
        headline.appendChild(d);
      };
      stat(pct(sh), "shared", "Shared",
           "Share that were real reader clicks in the test split, when both models agreed on the pick.");
      stat(pct(disc), "discovery", "Discovery",
           `Share that were real reader clicks in the test split when only the click-trained model picked it${ratio ? `, about ${ratio.toFixed(1)}× Text match.` : "."}`);
      stat(pct(lk), "semantic", "Text match",
           "Share that were real reader clicks in the test split when only the text-similarity model picked it.");
      frag.appendChild(headline);
      const p = document.createElement("p");
      p.textContent = "All percentages are shares that were real reader clicks in the test split. They are lower bounds — the test split lists only a handful of clicks per source, so good recommendations that readers didn't happen to click still count as misses.";
      frag.appendChild(p);
      return frag;
    })(),
  });

  // 02. Bar chart — test split only.
  sections.push({
    num: "02",
    title: "Recall and NDCG on the stricter test subset",
    body: (() => {
      const frag = document.createDocumentFragment();
      const fig = document.createElement("div");
      fig.className = "lab-figure";
      const baselineCsv = data.csvs.find(t => t.name === "test_baselines.csv");
      const finetunedCsv = data.csvs.find(t => t.name === "test_finetuned.csv");
      const allRows = [...(baselineCsv?.rows || []), ...(finetunedCsv?.rows || [])];
      const hard = allRows.filter(r => r["group"] === "not_reverse_in_train" && r["ndcg_at_10"] != null);
      const chartRows = hard
        .filter(r => r["baseline"] !== "reverse_clicks")
        .sort((a, b) => a["ndcg_at_10"] - b["ndcg_at_10"]);
      fig.appendChild(buildBarChart(chartRows));
      const cap = document.createElement("div");
      cap.className = "fig-cap";
      cap.textContent = "The click-trained BGE encoder sits above every baseline on the stricter test subset. Co-target comes closest among the click-only methods; the text-similarity models cluster below.";
      fig.appendChild(cap);
      frag.appendChild(fig);
      return frag;
    })(),
  });

  // 03. Relevance vs novelty — the test-subset figure.
  const relnov = data.figures.find(x => x.name === "relevance_novelty_test.png");
  if (relnov) {
    sections.push({
      num: "03",
      title: "Relevance against novelty on the stricter test subset",
      body: (() => {
        const frag = document.createDocumentFragment();
        const fig = document.createElement("div");
        fig.className = "lab-figure";
        const img = document.createElement("img");
        img.src = relnov.url + "?v=" + Date.now();
        img.alt = "Relevance vs novelty on the stricter test subset";
        fig.appendChild(img);
        const cap = document.createElement("div");
        cap.className = "fig-cap";
        cap.textContent = "The amber line is the curiosity slider sweeping Familiar → Unexpected. Balanced sits at the top of the curve; moving toward Unexpected trades relevance for novelty.";
        fig.appendChild(cap);
        frag.appendChild(fig);
        return frag;
      })(),
    });
  }

  // 04. Training loss
  const loss = data.figures.find(x => x.name === "train_loss.png");
  if (loss) {
    sections.push({
      num: "04",
      title: "Fine-tuning loss across 3,907 steps",
      body: (() => {
        const frag = document.createDocumentFragment();
        const fig = document.createElement("div");
        fig.className = "lab-figure";
        const img = document.createElement("img");
        img.src = loss.url + "?v=" + Date.now();
        img.alt = "Training loss curve";
        fig.appendChild(img);
        const cap = document.createElement("div");
        cap.className = "fig-cap";
        cap.textContent = "Smoothed contrastive loss on the click-pair batches. It falls from ~2.0 to ~0.95 and holds a gentle downward slope at the end.";
        fig.appendChild(cap);
        frag.appendChild(fig);
        return frag;
      })(),
    });
  }

  // Render sections with numbers on the left.
  for (const s of sections) {
    const wrapS = document.createElement("section");
    wrapS.className = "lab-section";
    const head = document.createElement("div");
    head.className = "lab-section-head";
    const num = document.createElement("div");
    num.className = "lab-section-num";
    num.textContent = s.num;
    const title = document.createElement("h2");
    title.className = "lab-section-title";
    title.textContent = s.title;
    head.appendChild(num); head.appendChild(title);
    wrapS.appendChild(head);
    const body = document.createElement("div");
    body.className = "lab-section-body";
    body.appendChild(s.body);
    wrapS.appendChild(body);
    wrap.appendChild(wrapS);
  }

  // Detailed results — collapsed raw tables.
  const details = document.createElement("details"); details.className = "lab-details";
  const summary = document.createElement("summary");
  summary.textContent = "Detailed results";
  details.appendChild(summary);
  const TABLE_CAPTIONS = {
    "test_baselines.csv": "Eight baselines on the test split.",
    "test_finetuned.csv": "The click-trained BGE encoder on the test split.",
    "test_disagreement.csv": "Per-label stats on the test split: how often the two models' top-10 agreed and the share that were real reader clicks.",
    "test_slider.csv": "Scores at five curiosity positions on the test split, Familiar to Unexpected.",
  };
  const testCsvs = data.csvs.filter(t => t.name.startsWith("test_"));
  for (const t of testCsvs) {
    const tbl = document.createElement("div"); tbl.className = "lab-table";
    const h3 = document.createElement("h3"); h3.textContent = `${t.name} — ${TABLE_CAPTIONS[t.name] || ""}`.trim();
    tbl.appendChild(h3);
    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const trh = document.createElement("tr");
    for (const c of t.columns) { const th = document.createElement("th"); th.textContent = c; trh.appendChild(th); }
    thead.appendChild(trh); table.appendChild(thead);
    const tbody = document.createElement("tbody");
    for (const row of t.rows) {
      const tr = document.createElement("tr");
      for (const c of t.columns) {
        const td = document.createElement("td");
        const v = row[c];
        if (typeof v === "number" && !Number.isInteger(v)) td.textContent = v.toFixed(4);
        else td.textContent = v ?? "";
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    table.appendChild(tbody); tbl.appendChild(table);
    details.appendChild(tbl);
  }
  wrap.appendChild(details);
}

function buildBarChart(rows) {
  const W = Math.min(960, Math.max(560, (labEl.clientWidth || window.innerWidth) - 120));
  const marginLeft = 160, marginRight = 20, marginTop = 40, marginBottom = 30;
  const barGroupH = 36;
  const H = marginTop + marginBottom + rows.length * barGroupH;

  const svg = d3.create("svg").attr("class", "bar-chart")
    .attr("viewBox", `0 0 ${W} ${H}`);

  const xMax = Math.max(0.01, d3.max(rows, r => Math.max(r["recall_at_10"] || 0, r["ndcg_at_10"] || 0)));
  const x = d3.scaleLinear().domain([0, xMax * 1.05]).range([marginLeft, W - marginRight]);
  const y = d3.scaleBand().domain(rows.map(r => r["baseline"])).range([marginTop, H - marginBottom]).padding(0.25);

  // X-axis grid-ish
  const axis = svg.append("g").attr("class", "axis")
    .attr("transform", `translate(0,${H - marginBottom})`)
    .call(d3.axisBottom(x).ticks(5).tickSizeOuter(0));
  axis.selectAll("text").attr("fill", "var(--muted)");

  // Bars
  const barH = y.bandwidth() / 2 - 2;
  rows.forEach(r => {
    const isHL = r["baseline"] === HIGHLIGHT_METHOD;
    const yTop = y(r["baseline"]);
    // Recall
    svg.append("rect")
      .attr("class", "bar recall" + (isHL ? " highlight" : ""))
      .attr("x", marginLeft)
      .attr("y", yTop)
      .attr("width", Math.max(1, x(r["recall_at_10"] || 0) - marginLeft))
      .attr("height", barH);
    svg.append("text")
      .attr("x", x(r["recall_at_10"] || 0) + 4)
      .attr("y", yTop + barH - 3)
      .attr("fill", "var(--muted)")
      .attr("font-size", "11")
      .text((r["recall_at_10"] || 0).toFixed(3));
    // NDCG
    svg.append("rect")
      .attr("class", "bar ndcg" + (isHL ? " highlight" : ""))
      .attr("x", marginLeft)
      .attr("y", yTop + barH + 4)
      .attr("width", Math.max(1, x(r["ndcg_at_10"] || 0) - marginLeft))
      .attr("height", barH);
    svg.append("text")
      .attr("x", x(r["ndcg_at_10"] || 0) + 4)
      .attr("y", yTop + 2 * barH + 2)
      .attr("fill", "var(--muted)")
      .attr("font-size", "11")
      .text((r["ndcg_at_10"] || 0).toFixed(3));
    // Method label
    svg.append("text")
      .attr("class", "method-label" + (isHL ? " highlight" : ""))
      .attr("x", marginLeft - 10)
      .attr("y", yTop + y.bandwidth() / 2)
      .attr("text-anchor", "end")
      .attr("dy", "0.35em")
      .text(METHOD_DISPLAY[r["baseline"]] || r["baseline"]);
  });

  // Legend
  const lgX = marginLeft, lgY = 20;
  svg.append("rect").attr("class", "legend-sw recall")
    .attr("x", lgX).attr("y", lgY - 10).attr("width", 14).attr("height", 10);
  svg.append("text").attr("x", lgX + 20).attr("y", lgY)
    .attr("fill", "var(--fg)").attr("font-size", "12").text("Recall@10");
  svg.append("rect").attr("class", "legend-sw ndcg")
    .attr("x", lgX + 110).attr("y", lgY - 10).attr("width", 14).attr("height", 10);
  svg.append("text").attr("x", lgX + 130).attr("y", lgY)
    .attr("fill", "var(--fg)").attr("font-size", "12").text("NDCG@10");

  return svg.node();
}

/* ============================================================
 * Hover preview
 * ============================================================ */

let hoverTimer = null;
function onNodeHover(ev, d, on) {
  if (!on) {
    clearTimeout(hoverTimer);
    hoverCard.classList.remove("visible");
    hoverCard.hidden = true;
    if (d.id !== state.selectedId) highlightById(d.id, false);
    return;
  }
  highlightById(d.id, true);
  clearTimeout(hoverTimer);
  hoverTimer = setTimeout(() => {
    hoverCard.hidden = false;
    hoverCard.querySelector(".hc-title").textContent = d.display;
    hoverCard.querySelector(".hc-body").textContent = firstSentence(d.intro_short) || "No intro cached.";
    const x = Math.min(window.innerWidth - 340 - PANEL_W, ev.clientX + 16);
    const y = Math.min(window.innerHeight - 100, ev.clientY + 16);
    hoverCard.style.left = x + "px"; hoverCard.style.top = y + "px";
    hoverCard.classList.add("visible");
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
