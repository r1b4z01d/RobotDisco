"use strict";

const state = {
  datasets: [],
  selected: null,
  episodes: [],
  epSel: new Set(),
  merge: new Set(),
  signature: null,
  playing: null,
};

const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k === "html") n.innerHTML = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v === true) n.setAttribute(k, "");
    else if (v !== false && v != null) n.setAttribute(k, v);
  }
  for (const kid of kids) if (kid != null) n.append(kid.nodeType ? kid : document.createTextNode(kid));
  return n;
};

// A picture that does not load is replaced by a box of its size that says so, never the browser's broken-image icon
// with the alt text across the card.
const imgOr = (img, cls, why) => { img.addEventListener("error", () => img.replaceWith(el("div", { class: cls }, why)), { once: true }); return img; };

// A column whose every row says the same thing is said once above the table and the column is put away (a task
// column that reads "place tigger in bed" 28 times). Only columns that are read, never ones that are typed in.
function foldSameColumns(table, note, cols) {
  const rows = [...table.tBodies[0].rows], said = [];
  for (const { i, label } of cols) {
    const vals = new Set(rows.map((r) => r.cells[i].textContent.trim()));
    const same = rows.length > 1 && vals.size === 1;
    table.tHead.rows[0].cells[i].hidden = same;
    rows.forEach((r) => { r.cells[i].hidden = same; });
    if (same) said.push([label, [...vals][0]]);
  }
  note.hidden = !said.length;
  note.replaceChildren(...(said.length ? [`All ${rows.length}: `, ...said.flatMap(([label, v], n) => [n ? " · " : "", label + " ", el("b", {}, v)])] : []));
}
// The grip between a list and its player: drag it to share the height, double-click for the usual split. Kept per view.
document.querySelectorAll(".split-grip").forEach((grip) => {
  const key = "split." + grip.dataset.split, list = grip.previousElementSibling, player = grip.nextElementSibling;
  const set = (f) => { list.style.flex = f == null ? "" : `${f} 1 0`; player.style.flex = f == null ? "" : `${1 - f} 1 0`; };
  try { const f = parseFloat(localStorage.getItem(key)); if (f > 0 && f < 1) set(f); } catch (e) { /* storage blocked */ }
  grip.addEventListener("pointerdown", (e) => {
    e.preventDefault(); grip.setPointerCapture(e.pointerId); grip.classList.add("dragging");
    const top = list.getBoundingClientRect().top, total = list.offsetHeight + player.offsetHeight;
    let f = null;
    grip.onpointermove = (ev) => { f = Math.max(0.12, Math.min(0.85, (ev.clientY - top) / total)); set(f); };
    grip.onpointerup = grip.onpointercancel = () => {
      grip.onpointermove = null; grip.classList.remove("dragging");
      if (f != null) try { localStorage.setItem(key, f.toFixed(3)); } catch (e) { /* storage blocked */ }
    };
  });
  grip.addEventListener("dblclick", () => { set(null); try { localStorage.removeItem(key); } catch (e) { /* storage blocked */ } });
});

// ---- net ----
async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = body.detail;                     // FastAPI: a string, or a list of validation errors
    throw new Error(typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => `${(x.loc || []).join(".")}: ${x.msg}`).join("; ") : `${r.status} ${r.statusText}`);
  }
  return body;
}
const post = (path, payload) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload || {}) });

// ---- toast ----
let toastTimer = null;
// `action` = { label, run }: a button in the toast (Undo), which then stays up long enough to be pressed
function toast(msg, kind = "", action = null) {
  const t = $("#toast");
  t.textContent = msg;
  if (action) t.append(" ", el("button", { class: "btn tiny", onclick: () => { t.hidden = true; action.run(); } }, action.label));
  t.className = "toast " + kind;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), action ? 12000 : kind === "err" ? 6000 : 3000);
}
// The "⋯" of a card: what is rarely wanted and cannot be taken back (Delete, Forget) lives here, not as a red button
// beside Rename. items: { label, run, danger, title, disabled }. The menu is the page's, not the card's, so a list
// that is drawn again under it does not close it.
function moreMenu(items, title = "more: delete and other rare actions") {
  items = items.filter(Boolean);
  const btn = el("button", { class: "btn more-btn", title, "aria-haspopup": "true", onclick: (ev) => {
    ev.stopPropagation();
    const was = document.querySelector(".more-menu"); if (was) { const mine = was.owner === btn; was.remove(); if (mine) return; }
    const menu = el("div", { class: "more-menu", role: "menu" }, ...items.map((it) => el("button", {
      class: "more-item" + (it.danger ? " danger" : ""), role: "menuitem", title: it.title || "", disabled: !!it.disabled,
      onclick: (e) => { e.stopPropagation(); menu.remove(); it.run(); } }, it.label)));
    menu.owner = btn; document.body.append(menu);
    const r = btn.getBoundingClientRect(), w = menu.offsetWidth, h = menu.offsetHeight;
    menu.style.left = Math.max(8, Math.min(r.right - w, window.innerWidth - w - 8)) + "px";
    menu.style.top = (r.bottom + h + 8 > window.innerHeight ? r.top - h - 4 : r.bottom + 4) + "px";
  } }, "⋯");
  return btn;
}
document.addEventListener("click", () => { const m = document.querySelector(".more-menu"); if (m) m.remove(); });
document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") { const m = document.querySelector(".more-menu"); if (m) m.remove(); } });
window.addEventListener("scroll", () => { const m = document.querySelector(".more-menu"); if (m) m.remove(); }, true);
const ok = (m) => toast(m, "ok");
const err = (e) => toast(typeof e === "string" ? e : e.message || String(e), "err");

// ---- modal ----
function modal({ title, fields, submit = "OK" }) {
  return new Promise((resolve) => {
    const inputs = {};
    const body = fields.map((f) => {
      let input;
      if (f.type === "select") {
        input = el("select", {}, ...f.options.map((o) => el("option", { value: o.value }, o.label)));
        if (f.value != null) input.value = f.value;
      } else if (f.type === "checkbox") {
        input = el("input", { type: "checkbox" });
        if (f.value) input.checked = true;
      } else {
        input = el("input", { type: f.type || "text", value: f.value ?? "", placeholder: f.placeholder || "" });
      }
      inputs[f.name] = input;
      const wrap = f.type === "checkbox"
        ? el("label", { style: "display:flex;gap:8px;align-items:center" }, input, f.label)
        : el("div", {}, el("label", {}, f.label), input);
      if (f.hint) wrap.append(el("div", { class: "hint" }, f.hint));
      return wrap;
    });
    const close = (val) => { back.remove(); resolve(val); };
    const back = el("div", { class: "modal-back", onclick: (e) => e.target === back && close(null) },
      el("div", { class: "modal" },
        el("h3", {}, title),
        ...body,
        el("div", { class: "modal-actions" },
          el("button", { class: "btn", onclick: () => close(null) }, "Cancel"),
          el("button", { class: "btn primary", onclick: () => {
            const out = {};
            for (const [k, i] of Object.entries(inputs)) out[k] = i.type === "checkbox" ? i.checked : i.value;
            close(out);
          } }, submit))));
    document.body.append(back);
    const first = back.querySelector("input,select"); if (first) first.focus();
  });
}

// ---- datasets ----
async function loadDatasets(fromMonitor = false) {
  let data;
  try { data = await api("/api/datasets"); } catch (e) { return err(e); }
  state.datasetsDir = data.datasets_dir || "";          // the header no longer shows it
  const changed = state.signature && data.signature !== state.signature;
  state.signature = data.signature;
  state.datasets = data.datasets;
  renderDatasets();
  if (fromMonitor && changed && state.selected) loadEpisodes(state.selected);   // the folder monitor still refreshes silently
}

function captureStr(c) {
  const sq = c.squares || {};
  const parts = ["scene", "wrist", "side"].filter((k) => k in sq)
    .map((k) => `${k} ${sq[k] == null ? "none" : Number(sq[k]).toFixed(2)}`);
  const rec = c.recorded || {};
  const f = (rec.first || "").slice(0, 10), l = (rec.last || rec.first || "").slice(0, 10);
  return "crop: " + (parts.join(" · ") || "—") + (f ? ` · recorded ${f}${l && l !== f ? " .. " + l : ""}` : "");
}
function renderDatasets() {
  const list = $("#dataset-list");
  list.replaceChildren();
  for (const d of state.datasets) {
    if (d.error) {
      list.append(el("div", { class: "ds-card" },
        el("div", { class: "ds-name" }, d.name), el("div", { class: "ds-err" }, d.error)));
      continue;
    }
    const check = el("input", { class: "ds-check", type: "checkbox", title: "select for merge",
      onclick: (e) => { e.stopPropagation(); e.target.checked ? state.merge.add(d.name) : state.merge.delete(d.name); syncMergeBtn(); } });
    check.checked = state.merge.has(d.name);
    const card = el("div", { class: "ds-card" + (state.selected === d.name ? " selected" : ""),
      onclick: () => selectDataset(d.name) },
      el("div", { class: "ds-top" }, check,
        el("span", { class: "ds-name" }, d.name),
        el("span", { class: "badge " + d.media }, d.media)),
      el("div", { class: "ds-meta" },
        `${d.episodes} eps · ${d.frames} frames · ${d.fps ?? "?"}fps · ${d.size_mb ?? "?"}MB`),
      el("div", { class: "ds-meta" }, "task: " + (d.tasks && d.tasks.length ? d.tasks.join(", ") : "—")),
      // camera geometry + recording dates from meta/capture.json (written by the teleop panel).
      // Datasets with different crops cannot be merged or share a checkpoint — that's why it's here.
      el("div", { class: "ds-meta", title: d.capture ? "meta/capture.json" : "recorded before capture.json existed" },
        d.capture ? captureStr(d.capture) : "crop: unknown (pre-capture.json)"),
      el("div", { class: "ds-foot" },
        el("button", { class: "btn tiny primary", onclick: (e) => { e.stopPropagation(); doTrain(d.name); } }, "Train"),
        el("button", { class: "btn tiny", title: "sync this dataset: the GPU box takes the robot's copy", onclick: (e) => { e.stopPropagation(); doSync(d.name, e.target); } }, "sync"),
        el("button", { class: "btn tiny", onclick: (e) => { e.stopPropagation(); doRenameDataset(d.name); } }, "rename"),
        el("button", { class: "btn tiny", onclick: (e) => { e.stopPropagation(); doToVideo(d.name); } }, "Export video"),
        el("button", { class: "btn tiny", title: "copy the teleop launch line that appends to this dataset (same crop, storage and task)",
          onclick: (e) => { e.stopPropagation(); copyRecordCmd(d); } }, "record cmd"),
        moreMenu([d.has_backup ? { label: "Restore .bak…", title: "swap this dataset with the version before its last edit", run: () => doRestore(d.name) } : null,
          { label: "Delete dataset…", danger: true, run: () => doDeleteDataset(d.name) }])));
    list.append(card);
  }
  syncMergeBtn();
}
const syncMergeBtn = () => { $("#btn-merge").disabled = state.merge.size < 2; };

async function selectDataset(name) {
  state.selected = name;
  state.epSel.clear();
  renderDatasets();
  $("#episodes-title").textContent = `Episodes — ${name}`;
  $("#episode-toolbar").hidden = false;
  await loadEpisodes(name);
}

// ---- episodes ----
async function loadEpisodes(name) {
  let data;
  try { data = await api(`/api/datasets/${encodeURIComponent(name)}/episodes`); } catch (e) { return err(e); }
  state.episodes = data.episodes;
  renderEpisodes();
}

function stars(ep) {
  const cur = ep.rating || 0;
  const box = el("span", { class: "stars" });
  for (let i = 1; i <= 5; i++) {
    box.append(el("span", { class: i <= cur ? "on" : "", onclick: () => annotate(ep.episode, { rating: i === cur ? null : i }) }, "★"));
  }
  return box;
}

// Read-only cells for what the teleop panel recorded. Both are per-episode facts about how the take
// was captured, not opinions like rating/notes, so they are shown rather than edited here.
function graspsCell(ep) {
  const n = ep.grasps;
  // absent = recorded before the flag existed; NOT the same as a clean single grasp, so it reads "—"
  if (!n) return el("span", { class: "muted" }, "—");
  if (n === 1) return el("span", { class: "mono" }, "1");
  const spans = (ep.regrasp_ranges || []).map((r) => `${r[0]}-${r[1]}`).join(", ");
  return el("span", { class: "tag warn", title: spans ? `re-grasp frames ${spans}` : "" }, String(n));
}

function exposureCell(ep) {
  const e = ep.exposure;
  if (!e) return el("span", { class: "muted" }, "auto");
  const parts = Object.keys(e).sort().map((k) => `${k}=${Math.round(e[k])}`);
  // collapse to one number when every camera matched, else show the spread on hover
  const vals = Object.values(e).map(Math.round);
  const same = vals.every((v) => v === vals[0]);
  return el("span", { class: "mono", title: parts.join("  ") }, same ? String(vals[0]) : `${Math.min(...vals)}–${Math.max(...vals)}`);
}

function renderEpisodes() {
  $("#episodes-empty").hidden = true;
  const tbl = $("#episodes-table"); tbl.hidden = false;
  const body = $("#episodes-body"); body.replaceChildren();
  for (const ep of state.episodes) {
    const sel = el("input", { type: "checkbox",
      onclick: (e) => { e.target.checked ? state.epSel.add(ep.episode) : state.epSel.delete(ep.episode); syncEpSel(); } });
    sel.checked = state.epSel.has(ep.episode);
    const notes = el("input", { class: "ep-input", value: ep.notes || "", placeholder: "notes…" });
    notes.addEventListener("change", () => annotate(ep.episode, { notes: notes.value }, true));
    const oper = el("input", { class: "ep-input", value: ep.operator || "", placeholder: "operator" });
    oper.addEventListener("change", () => annotate(ep.episode, { operator: oper.value }, true));
    const row = el("tr", { class: state.playing === ep.episode ? "playing" : "" },
      el("td", { class: "c-sel" }, sel),
      el("td", { class: "c-ep mono" }, String(ep.episode)),
      el("td", {}, el("div", { class: "task-cell", title: ep.task }, ep.task || "—")),
      el("td", { class: "c-len mono" }, String(ep.length)),
      el("td", { class: "c-len mono" }, ep.duration_s + "s"),
      el("td", { class: "c-rate" }, stars(ep)),
      el("td", { class: "c-num" }, graspsCell(ep)),
      el("td", { class: "c-num" }, exposureCell(ep)),
      el("td", {}, notes),
      el("td", { class: "c-op" }, oper),
      el("td", { class: "c-act" },
        el("button", { class: "btn tiny primary", onclick: () => play(ep.episode) }, "▶"),
        el("button", { class: "btn tiny", onclick: () => doTrim(ep) }, "trim"),
        el("button", { class: "btn tiny", onclick: () => doMove(ep) }, "move"),
        el("button", { class: "btn tiny danger quiet", onclick: () => doDeleteEpisodes([ep.episode]) }, "del")));
    body.append(row);
  }
  foldSameColumns(tbl, $("#episodes-same"), [{ i: 2, label: "task" }, { i: 7, label: "exposure" }]);
  syncEpSel();
  updateNavButtons();
  renderPlayerControls();
}
function syncEpSel() {
  $("#btn-del-selected").disabled = state.epSel.size === 0;
  const all = $("#sel-all"); all.checked = state.episodes.length > 0 && state.epSel.size === state.episodes.length;
}

async function annotate(episode, fields, silent = false) {
  try {
    await post(`/api/datasets/${encodeURIComponent(state.selected)}/annotate`, { episode, ...fields });
    const e = state.episodes.find((x) => x.episode === episode);
    if (e) Object.assign(e, fields);
    if ("rating" in fields) renderEpisodes();
    if (!silent) ok("saved");
  } catch (e) { err(e); }
}

// ---- player ----
async function play(episode) {
  // The browser plays the dataset's own video files: one <video> per camera, all held to the episode's stretch
  // of its file (LeRobot v3 keeps many episodes in one mp4). v1 rendered the episode to a rerun viewer instead.
  const label = $("#player-label"), frame = $("#player-frame");
  let d;
  try { d = await api(`/api/datasets/${encodeURIComponent(state.selected)}/episodes/${episode}/videos`); }
  catch (e) { err(e); return; }
  if (!d.videos.length) {
    frame.replaceChildren(el("div", { class: "placeholder" }, "This dataset stores no video (frames only): nothing to replay here."));
    return;
  }
  const vids = d.videos.map((v) => {
    const video = el("video", { muted: true, playsinline: true, preload: "auto", src: `${v.url}#t=${v.from.toFixed(3)},${v.to.toFixed(3)}` });
    video.muted = true;
    return { ...v, video };
  });
  const master = vids[0], len = master.to - master.from;
  const bar = el("input", { type: "range", min: 0, max: 1000, value: 0, class: "replay-bar" });
  const clock = el("span", { class: "mono muted replay-clock" }, "0.0 s");
  const btn = el("button", { class: "btn tiny primary" }, "❚❚");
  const speed = el("select", { class: "replay-speed" }, ...[0.25, 0.5, 1, 2].map((r) => el("option", { value: r, selected: r === 1 }, `${r}×`)));
  const seek = (t) => vids.forEach((v) => { v.video.currentTime = v.from + Math.max(0, Math.min(len, t)); });
  const playAll = () => vids.forEach((v) => v.video.play().catch(() => {}));
  const pauseAll = () => vids.forEach((v) => v.video.pause());
  let dragging = false;
  btn.onclick = () => { if (master.video.paused) { if (master.video.currentTime >= master.to - 0.05) seek(0); playAll(); } else pauseAll(); };
  speed.onchange = () => vids.forEach((v) => { v.video.playbackRate = Number(speed.value); });
  bar.oninput = () => { dragging = true; pauseAll(); seek(len * bar.value / 1000); };
  bar.onchange = () => { dragging = false; };
  master.video.addEventListener("play", () => { btn.textContent = "❚❚"; });
  master.video.addEventListener("pause", () => { btn.textContent = "▶"; });
  master.video.addEventListener("timeupdate", () => {
    const t = master.video.currentTime - master.from;
    if (!dragging) bar.value = Math.round(1000 * Math.max(0, Math.min(1, t / len)));
    clock.textContent = `${Math.max(0, t).toFixed(1)} / ${len.toFixed(1)} s`;
    if (master.video.currentTime >= master.to - 0.02) { pauseAll(); return; }     // the file goes on into the next episode
    vids.slice(1).forEach((v) => { const want = v.from + t; if (Math.abs(v.video.currentTime - want) > 0.2) v.video.currentTime = want; });
  });
  master.video.addEventListener("error", () => {
    frame.replaceChildren(el("div", { class: "placeholder" }, "This browser could not play the dataset's video (it is AV1). Try a current Chrome, Edge or Firefox."));
  });
  frame.replaceChildren(el("div", { class: "replay" },
    el("div", { class: "replay-videos" }, ...vids.map((v) => el("figure", { class: "replay-cam" }, v.video, el("figcaption", {}, v.camera)))),
    el("div", { class: "replay-controls" }, btn, bar, clock, speed)));
  label.textContent = `${state.selected} · ep ${episode}`;
  $("#btn-player-close").hidden = false;
  state.playing = episode; renderEpisodes();
  let ready = 0;
  vids.forEach((v) => v.video.addEventListener("loadedmetadata", () => { v.video.currentTime = v.from; if (++ready === vids.length) playAll(); }, { once: true }));
}
async function stopPlayer() {
  try { await post("/api/viewer/stop"); } catch (e) { /* ignore */ }
  $("#player-frame").replaceChildren(el("div", { class: "placeholder" }, "Press ▶ on an episode to replay its camera videos."));
  $("#player-label").textContent = "Player";
  $("#btn-player-close").hidden = true;
  state.playing = null; renderEpisodes();
}

// ---- prev/next episode nav ----
function currentPlayingIndex() {
  return state.playing == null ? -1 : state.episodes.findIndex((e) => e.episode === state.playing);
}
function updateNavButtons() {
  const i = currentPlayingIndex();
  $("#btn-prev-ep").disabled = i <= 0;
  $("#btn-next-ep").disabled = i < 0 || i >= state.episodes.length - 1;
}
function playAdjacent(delta) {
  const i = currentPlayingIndex();
  if (i < 0) return;
  const j = i + delta;
  if (j >= 0 && j < state.episodes.length) play(state.episodes[j].episode);
}

// When the episode list is collapsed, mirror the playing episode's controls into the player bar.
// Reuses the same handlers as the table, so behavior is identical.
function renderPlayerControls() {
  const box = $("#player-ep-controls");
  const ep = state.playing == null ? null : state.episodes.find((e) => e.episode === state.playing);
  const show = state.epCollapsed && ep != null;
  box.hidden = !show;
  box.replaceChildren();
  if (!show) return;
  const notes = el("input", { class: "ep-input", value: ep.notes || "", placeholder: "notes…", title: "notes" });
  notes.addEventListener("change", () => annotate(ep.episode, { notes: notes.value }, true));
  const oper = el("input", { class: "ep-input", value: ep.operator || "", placeholder: "operator", title: "operator" });
  oper.addEventListener("change", () => annotate(ep.episode, { operator: oper.value }, true));
  box.append(
    el("span", { class: "ep-tag mono" }, `ep ${ep.episode} · ${ep.length}f`),
    stars(ep), notes, oper,
    el("button", { class: "btn tiny", onclick: () => doTrim(ep) }, "trim"),
    el("button", { class: "btn tiny", onclick: () => doMove(ep) }, "move"),
    el("button", { class: "btn tiny danger quiet", onclick: () => doDeleteEpisodes([ep.episode]) }, "del"));
}

// ---- mutating actions ----
async function doDeleteEpisodes(eps) {
  if (!confirm(`Delete episode(s) ${eps.join(", ")} from "${state.selected}"?\nThe dataset is rebuilt; the previous version is kept as .bak.`)) return;
  try {
    const r = await post(`/api/datasets/${encodeURIComponent(state.selected)}/delete_episodes`, { episodes: eps, confirm: true });
    const name = state.selected;
    toast(`deleted ${eps.length} — now ${r.episodes} episodes`, "ok", { label: "Undo", run: async () => {      // the version before is the .bak
      try { await post(`/api/datasets/${encodeURIComponent(name)}/restore`); ok(`episode${eps.length === 1 ? "" : "s"} ${eps.join(", ")} back in ${name}`); await loadDatasets(); if (state.selected === name) await loadEpisodes(name); }
      catch (e) { err(e); } } });
    if (state.playing != null && eps.includes(state.playing)) await stopPlayer();
    state.epSel.clear(); await loadDatasets(); await loadEpisodes(state.selected);
  } catch (e) { err(e); }
}

async function doTrim(ep) {
  const v = await modal({ title: `Trim episode ${ep.episode}`, submit: "Trim",
    fields: [
      { name: "cut_start_s", label: "cut start (seconds)", type: "number", placeholder: "0.0" },
      { name: "cut_end_s", label: "cut end (seconds)", type: "number", placeholder: String(ep.duration_s) },
    ] });
  if (!v) return;
  if (!confirm(`Drop frames from ${v.cut_start_s}s to ${v.cut_end_s}s of ep ${ep.episode}? (rebuild + .bak)`)) return;
  try {
    const r = await post(`/api/datasets/${encodeURIComponent(state.selected)}/trim`,
      { episode: ep.episode, cut_start_s: parseFloat(v.cut_start_s), cut_end_s: parseFloat(v.cut_end_s), confirm: true });
    ok(`trimmed ep ${ep.episode}: dropped ${r.dropped_frames}f, kept ${r.kept_frames}f`);
    await loadDatasets(); await loadEpisodes(state.selected);
    if (state.playing === ep.episode) await play(ep.episode);  // refresh the now-trimmed recording
  } catch (e) { err(e); }
}

async function doMove(ep) {
  const others = state.datasets.filter((d) => d.name !== state.selected && !d.error);
  const fields = [];
  if (others.length) {
    fields.push({ name: "dst", label: "move into an existing dataset", type: "select",
      options: [{ value: "", label: "— none (use a new dataset) —" },
                ...others.map((d) => ({ value: d.name, label: d.name }))] });
  }
  fields.push({ name: "new_name", label: "…or a NEW dataset (type a name)", type: "text",
    placeholder: "e.g. good_grasps",
    hint: "creates a new dataset from this episode (LeRobot datasets can't be empty)" });
  const v = await modal({ title: `Move episode ${ep.episode}`, submit: "Move", fields });
  if (!v) return;
  const dst = ((v.new_name || "").trim()) || v.dst;
  if (!dst) return err("pick an existing dataset or type a new name");
  try {
    const r = await post(`/api/datasets/${encodeURIComponent(state.selected)}/move`, { episode: ep.episode, dst });
    ok(`moved ep ${ep.episode} → ${r.dst}${r.created ? " (new dataset)" : ""} · src ${r.src_episodes}, dst ${r.dst_episodes}`);
    if (state.playing === ep.episode) stopPlayer();
    await loadDatasets(); await loadEpisodes(state.selected);
  } catch (e) { err(e); }
}

async function doRenameTask() {
  const nSel = state.epSel.size;
  const v = await modal({ title: "Rename task", submit: "Rename",
    fields: [
      { name: "new_task", label: "new task string", type: "text", placeholder: "e.g. put the block in the tray" },
      ...(nSel ? [{ name: "selected_only", label: `apply to the ${nSel} selected episode(s) only`, type: "checkbox", value: true }] : []),
    ] });
  if (!v || !v.new_task) return;
  const payload = v.selected_only
    ? { episode_tasks: Object.fromEntries([...state.epSel].map((e) => [e, v.new_task])) }
    : { new_task: v.new_task };
  try {
    await post(`/api/datasets/${encodeURIComponent(state.selected)}/rename_task`, payload);
    ok("task renamed"); await loadDatasets(); await loadEpisodes(state.selected);
  } catch (e) { err(e); }
}

async function doMerge() {
  const names = [...state.merge];
  const v = await modal({ title: `Merge ${names.length} datasets`, submit: "Merge",
    fields: [{ name: "out_name", label: "new dataset name", type: "text", placeholder: "merged_" + Date.now().toString(36),
      hint: "sources: " + names.join(", ") + " (left untouched)" }] });
  if (!v || !v.out_name) return;
  try {
    const r = await post("/api/datasets/merge", { names, out_name: v.out_name });
    ok(`merged → ${r.name} (${r.episodes} episodes)`); state.merge.clear(); await loadDatasets();
  } catch (e) { err(e); }
}

async function doToVideo(name) {
  const v = await modal({ title: `Convert "${name}" to video`, submit: "Convert",
    fields: [{ name: "out_name", label: "new dataset name", type: "text", value: name + "_video",
      hint: "encodes image frames as MP4 — much faster training loads. Source untouched." }] });
  if (!v) return;
  toast("converting to video… this can take a while");
  try {
    const r = await post(`/api/datasets/${encodeURIComponent(name)}/to_video`, { out_name: v.out_name });
    ok(`created ${r.name}`); await loadDatasets();
  } catch (e) { err(e); }
}

async function doRenameDataset(name) {
  const v = await modal({ title: `Rename dataset "${name}"`, submit: "Rename",
    fields: [{ name: "new_name", label: "new name", type: "text", value: name }] });
  if (!v || !v.new_name || v.new_name === name) return;
  try {
    const r = await post(`/api/datasets/${encodeURIComponent(name)}/rename`, { new_name: v.new_name });
    ok(`renamed → ${r.new}`);
    if (state.selected === name) state.selected = r.new;
    if (state.playing != null) stopPlayer();
    await loadDatasets();
    if (state.selected === r.new) await loadEpisodes(r.new);
  } catch (e) { err(e); }
}

async function doTrain(name) {
  const v = await modal({ title: `Train a policy on "${name}"`, submit: "Start training",
    fields: [
      { name: "policy", label: "policy", type: "select", value: "smolvla", options: [
        { value: "smolvla", label: "SmolVLA (fine-tune pretrained)" },
        { value: "groot", label: "GR00T N1.5 (projector only; batch 16 at most, about 4 h for 20,000 steps)" },
        { value: "act", label: "ACT (from scratch)" }] },
      { name: "steps", label: "steps", type: "number", value: "20000" },
      { name: "batch_size", label: "batch size", type: "number", value: "64" },
      { name: "save_freq", label: "save every N steps", type: "number", value: "2500",
        hint: "Runs on this host's GPU. One run at a time — watch progress in the Models tab." },
    ] });
  if (!v) return;
  try {
    const r = await post(`/api/datasets/${encodeURIComponent(name)}/train`,
      { policy: v.policy, steps: Number(v.steps), batch_size: Number(v.batch_size),
        save_freq: Number(v.save_freq) });
    ok(`training started: ${r.run}` + ((r.notes || []).length ? ` (${r.notes.join("; ")})` : ""));
    showView("models");
  } catch (e) { err(e); }
}
async function doDeleteDataset(name) {
  if (!confirm(`Delete the ENTIRE dataset "${name}" (and its .bak)? This cannot be undone.`)) return;
  try { await post(`/api/datasets/${encodeURIComponent(name)}/delete`, { confirm: true }); ok(`deleted ${name}`);
    if (state.selected === name) { state.selected = null; $("#episodes-table").hidden = true; $("#episodes-empty").hidden = false; $("#episode-toolbar").hidden = true; }
    await loadDatasets();
  } catch (e) { err(e); }
}

async function doRestore(name) {
  if (!confirm(`Restore "${name}" from its .bak (swaps current ↔ backup)?`)) return;
  try { await post(`/api/datasets/${encodeURIComponent(name)}/restore`); ok(`restored ${name}`);
    await loadDatasets(); if (state.selected === name) await loadEpisodes(name);
  } catch (e) { err(e); }
}

async function doAdd() {
  const v = await modal({ title: "Add / import a dataset", submit: "Add",
    fields: [
      { name: "remote", label: "import from robot PC (.80) — dataset name", type: "text", placeholder: "e.g. manual_4",
        hint: "rsync from rd@192.168.11.80:~/rd_ws/VLA/outputs/datasets/<name>" },
      { name: "source", label: "…or copy from a local path", type: "text", placeholder: "/abs/path/to/dataset" },
      { name: "as_name", label: "save as (optional)", type: "text", placeholder: "leave blank to keep the name" },
    ] });
  if (!v || (!v.remote && !v.source)) return;
  toast("importing…");
  try {
    const r = await post("/api/datasets/add", { remote: v.remote || null, source: v.source || null, as_name: v.as_name || null });
    ok(`added ${r.name}`); await loadDatasets();
  } catch (e) { err(e); }
}

// ---- wire up ----
$("#btn-add").addEventListener("click", doAdd);
// ---- sync with the other machine: the GPU box pulls the robot's datasets (one, or all of them)
async function doSync(name, btn) {
  const b = btn || $("#btn-sync"), label = b.textContent;
  b.disabled = true; b.textContent = "syncing…";
  try {
    const r = await post("/api/datasets/sync", name ? { name } : {});
    const done = (r.synced || []).map((s) => `${s.name} (${s.episodes ?? "?"} eps)`).join(", ");
    const bad = Object.keys(r.failed || {});
    const kept = Object.keys(r.skipped || {});
    if (bad.length) err(`sync failed for ${bad.join(", ")}: ${r.failed[bad[0]]}`);
    else ok(`synced to the GPU box: ${done || "nothing new"}` + (kept.length ? ` · left alone (newer on the GPU box): ${kept.join(", ")}` : ""));
  } catch (e) { err(e); }
  b.disabled = false; b.textContent = label;
  await loadDatasets(); if (state.selected) loadEpisodes(state.selected);
}
$("#btn-sync").addEventListener("click", () => doSync(null));
$("#btn-merge").addEventListener("click", doMerge);
$("#btn-rename-task").addEventListener("click", doRenameTask);
$("#btn-to-video").addEventListener("click", () => state.selected && doToVideo(state.selected));
$("#btn-del-selected").addEventListener("click", () => doDeleteEpisodes([...state.epSel]));
$("#btn-player-close").addEventListener("click", stopPlayer);
$("#btn-prev-ep").addEventListener("click", () => playAdjacent(-1));
$("#btn-next-ep").addEventListener("click", () => playAdjacent(1));
document.addEventListener("keydown", (e) => {   // ←/→ step episodes while a player is open
  if (state.playing == null) return;
  const t = e.target;
  if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
  if (e.key === "ArrowLeft") { e.preventDefault(); playAdjacent(-1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); playAdjacent(1); }
});
$("#sel-all").addEventListener("click", (e) => {
  state.epSel = e.target.checked ? new Set(state.episodes.map((x) => x.episode)) : new Set();
  renderEpisodes();
});

// collapse panels (persisted across reloads)
state.dsCollapsed = localStorage.getItem("dsCollapsed") === "1";
state.epCollapsed = localStorage.getItem("epCollapsed") === "1";
function applyCollapse() {
  $("#datasets-panel").classList.toggle("collapsed", state.dsCollapsed);
  $("#ds-collapse").textContent = state.dsCollapsed ? "»" : "«";
  $("#work-panel").classList.toggle("ep-collapsed", state.epCollapsed);
  $("#ep-collapse").textContent = state.epCollapsed ? "▸" : "▾";
  renderPlayerControls();
}
$("#ds-collapse").addEventListener("click", () => {
  state.dsCollapsed = !state.dsCollapsed;
  localStorage.setItem("dsCollapsed", state.dsCollapsed ? "1" : "0"); applyCollapse();
});
$("#ep-collapse").addEventListener("click", () => {
  state.epCollapsed = !state.epCollapsed;
  localStorage.setItem("epCollapsed", state.epCollapsed ? "1" : "0"); applyCollapse();
});
applyCollapse();

// (declared BEFORE the view switcher below: it calls loadHandView() synchronously at load when the URL hash
//  is #hand, and these consts must already exist — `let`/`const` are not hoisted like the functions are)

// ---- Landmarks view: named places the robot can go to (the route editor on the robot keeps them; /api/landmarks* relays) ----
// (above the view switcher for the same reason as the Hand block: loadLandmarksView() can run at load)
const lmS = { last: null, sig: "", map: null, mapImg: null, mapSrc: null, models: null };
let lmTimer = null;
const lmDeg = (yaw) => `${(yaw * 180 / Math.PI).toFixed(0)}°`;
const lmPoseText = (p) => `${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${lmDeg(p.yaw)}`;
function lmMapThumb(lm) {
  // a 4 m window of the nav map around the landmark, the landmark drawn at the centre with its heading
  const c = el("canvas", { width: 160, height: 160, class: "lm-map", title: `map ${lm.map} around (${lm.x.toFixed(2)}, ${lm.y.toFixed(2)})` });
  const draw = () => {
    const m = lmS.map, im = lmS.mapImg, g = c.getContext("2d");
    if (!m || !im || !im.complete || !im.naturalWidth) return;
    const px = (lm.x - m.origin[0]) / m.resolution, py = m.height - (lm.y - m.origin[1]) / m.resolution;   // map pixel of the landmark
    const half = 2.0 / m.resolution;                                                                  // 2 m each way
    g.fillStyle = "#15171c"; g.fillRect(0, 0, 160, 160);
    g.imageSmoothingEnabled = false;
    g.drawImage(im, px - half, py - half, 2 * half, 2 * half, 0, 0, 160, 160);
    g.strokeStyle = "#4da3ff"; g.lineWidth = 3; g.lineCap = "round";
    g.beginPath(); g.moveTo(80, 80); g.lineTo(80 + Math.cos(lm.yaw) * 30, 80 - Math.sin(lm.yaw) * 30); g.stroke();
    g.fillStyle = "#4da3ff"; g.beginPath(); g.arc(80, 80, 6, 0, 2 * Math.PI); g.fill();
    g.strokeStyle = "#fff"; g.lineWidth = 1.5; g.stroke();
  };
  if (lmS.mapImg && lmS.mapImg.complete) draw(); else if (lmS.mapImg) lmS.mapImg.addEventListener("load", draw);
  return c;
}
function lmCard(lm, d) {
  const here = lm.map === d.map;
  const t = encodeURIComponent(lm.updated || "");
  const photo = (file, label) => file
    ? el("a", { href: `/api/landmarks/img/${file}?t=${t}`, target: "_blank", title: `${label} — open full size` },
        imgOr(el("img", { class: "lm-img", src: `/api/landmarks/img/${file}?t=${t}`, alt: "" }), "lm-img lm-none muted", `the ${label} photo did not load`))
    : el("div", { class: "lm-img lm-none muted" }, `no ${label} photo`);
  const cams = lm.cameras || [];
  return el("div", { class: "card lm-card" + (here ? "" : " other-map") },
    el("div", { class: "card-top" },
      el("span", { class: "card-name" }, lm.name),
      el("span", { class: "tag" + (here ? "" : " warn"), title: here ? "the map the robot runs now" : `the robot runs map ${d.map}` }, lm.map || "?"),
      el("span", { class: "mono muted lm-pose", title: "x, y (m) and yaw in the map frame" }, lmPoseText(lm))),
    el("div", { class: "lm-imgs" }, lmMapThumb(lm), photo(lm.images && lm.images.stitched, "side + scene"), photo(lm.images && lm.images.wrist, "wrist"), photo(lm.images && lm.images.realsense, "RealSense")),
    lmTasks(lm, d),
    el("div", { class: "card-foot" },
      el("button", { class: "btn primary", disabled: !here || !d.ros_up, title: here ? "send the robot there (nav2 goal)" : "not on the map the robot runs", onclick: () => lmGoto(lm) }, "Go"),
      el("button", { class: "btn", onclick: () => lmRename(lm) }, "Rename…"),
      el("button", { class: "btn", title: "take the photos again from where the robot is now", onclick: () => lmRecapture(lm, false) }, "↻ Photos"),
      el("button", { class: "btn", title: "update this landmark to where the robot is now (pose and photos)", onclick: () => lmRecapture(lm, true) }, "⌖ Update"),
      (lm.tasks || []).length ? null
        : el("button", { class: "btn", title: "tie a policy run to this place: “Robot Disco, <task>” drives here and runs it", onclick: () => lmTaskEdit(lm, null) }, "+ Task"),
      el("span", { class: "muted lm-when" }, `${lm.created || ""}${cams.length && cams.length < 3 ? " · photos: " + cams.join(", ") : ""}`),
      moreMenu([{ label: "Delete landmark…", danger: true, run: () => lmDelete(lm) }])));
}
// ---- a landmark's tasks: "pick up tigger" = drive here, then run this model with this instruction (an eval).
// The voice assistant on the robot reads the same file; ▶ Run hands it the job (it drives first, then runs).
const LM_DONE = { none: "time / stillness", closed: "hand closed (a pick)", open: "hand opened (a place)" };
function lmTaskSummary(t) {
  const bits = [`${t.model}`, `“${t.task}”`, `${t.seconds || 120} s`];
  if (t.still) bits.push(`still ${t.still} s`);
  if (t.done_when && t.done_when !== "none") bits.push(`ends: ${LM_DONE[t.done_when] || t.done_when}`);
  if (t.keep_grasp) bits.push("keep grasp");
  if (t.home === false) bits.push("no home");
  if (t.still_mode === "fingers") bits.push("fingers still");
  if (t.extra) bits.push(t.extra);
  return bits.join(" · ");
}
function lmTasks(lm, d) {
  const here = lm.map === d.map, canRun = here && d.ros_up && (d.voice || d.source === "sim");
  const runTitle = !here ? "not on the map the robot runs" : !d.ros_up ? "the editor's ROS node is down"
    : !d.voice && d.source !== "sim" ? "the voice assistant (robot_voice) is not running — Services tab" : "drive there, then run the policy (the voice assistant does both)";
  const rows = (lm.tasks || []).map((t) => el("div", { class: "lm-task" },
    el("button", { class: "btn tiny primary", disabled: !canRun, title: runTitle, onclick: () => lmTaskRun(lm, t) }, "▶ Run"),
    el("span", { class: "lm-task-name", title: "what you say: “Robot Disco, " + t.name + "”" }, t.name),
    el("span", { class: "mono muted lm-task-sum", title: lmTaskSummary(t) }, lmTaskSummary(t)),
    el("button", { class: "btn tiny", title: "edit", onclick: () => lmTaskEdit(lm, t) }, "✎"),
    el("button", { class: "btn tiny danger quiet", title: "remove this task", onclick: () => lmTaskDelete(lm, t) }, "×")));
  if (!rows.length) return null;           // nothing to list: no row saying so on every card; "+ Task" is with the card's buttons
  return el("div", { class: "lm-tasks" },
    el("div", { class: "lm-tasks-head" },
      el("span", { class: "muted" }, `Tasks here (say “Robot Disco, <task>”)`),
      el("button", { class: "btn tiny", title: "tie a policy run to this place", onclick: () => lmTaskEdit(lm, null) }, "+ Task")),
    ...rows);
}
async function lmModels() {
  if (lmS.models) return lmS.models;
  try { lmS.models = ((await api("/api/models")).models || []).map((m) => m.name).sort(); } catch (e) { lmS.models = []; }
  return lmS.models;
}
async function lmTaskEdit(lm, t) {
  const models = await lmModels();
  const cur = t || { seconds: 60, still: 3, done_when: "none", keep_grasp: false, home: true };
  const modelField = models.length && (!cur.model || models.includes(cur.model))
    ? { name: "model", label: "Model (training run to serve)", type: "select", value: cur.model || models[0], options: models.map((m) => ({ value: m, label: m })) }
    : { name: "model", label: "Model (training run, run@step or checkpoint path)", value: cur.model || "", placeholder: "tigger_1_merged_smolvla_1" };
  const r = await modal({
    title: t ? `Edit task “${t.name}” at ${lm.name}` : `New task at ${lm.name}`,
    fields: [
      { name: "name", label: "What you say", value: cur.name || "", placeholder: "pick up tigger", hint: "“Robot Disco, pick up tigger” drives here and runs this." },
      modelField,
      { name: "task", label: "Instruction (the policy's task string)", value: cur.task || "", placeholder: "Grab and hold tigger" },
      { name: "seconds", label: "Max seconds", type: "number", value: cur.seconds ?? 60 },
      { name: "still", label: "Still seconds (0 = off)", type: "number", value: cur.still ?? 0, hint: "the run ends once nothing has moved for this long" },
      { name: "done_when", label: "Ends when", type: "select", value: cur.done_when || "none",
        options: [{ value: "none", label: "time or stillness only" }, { value: "closed", label: "the hand has closed and stays closed (a pick)" }, { value: "open", label: "the hand has opened after a grasp (a place)" }] },
      { name: "keep_grasp", label: "Keep the grasp (carry the object; UR stays powered)", type: "checkbox", value: !!cur.keep_grasp },
      { name: "home", label: "Return the arm home at the end", type: "checkbox", value: cur.home !== false },
      { name: "extra", label: "Extra vla_action.py arguments", value: cur.extra || "", placeholder: "--fps 12" },
    ],
    submit: t ? "Save" : "Add task",
  });
  if (!r) return;
  const body = { name: r.name.trim(), model: r.model.trim(), task: r.task.trim(), seconds: parseFloat(r.seconds) || 120,
    still: parseFloat(r.still) || 0, done_when: r.done_when, keep_grasp: !!r.keep_grasp, home: !!r.home, extra: r.extra.trim() };
  try {
    await post(`/api/landmarks/${encodeURIComponent(lm.id)}/tasks${t ? "/" + encodeURIComponent(t.id) : ""}`, body);
    ok(`${t ? "saved" : "added"}: ${body.name} at ${lm.name}`);
  } catch (e) { err(e); }
  lmRefresh();
}
async function lmTaskRun(lm, t) {
  if (!confirm(`Run “${t.name}”?\n\nThe robot drives to “${lm.name}” (${lmPoseText(lm)}) by itself, then serves ${t.model} and runs “${t.task}” on the arm. Be ready to HALT (Map tab) or say “Robot Disco, stop”.`)) return;
  try {
    const r = await post(`/api/landmarks/${encodeURIComponent(lm.id)}/tasks/${encodeURIComponent(t.id)}/run`, {});
    ok(r.sim ? `simulation: ${t.name} would run at ${lm.name}` : `sent to the voice assistant: ${t.name} at ${lm.name} — it drives there first`);
  } catch (e) { err(e); }
}
async function lmTaskDelete(lm, t) {
  if (!confirm(`Remove task “${t.name}” from ${lm.name}?\nThis cannot be undone.`)) return;
  try { await api(`/api/landmarks/${encodeURIComponent(lm.id)}/tasks/${encodeURIComponent(t.id)}`, { method: "DELETE" }); ok(`removed ${t.name}`); } catch (e) { err(e); }
  lmRefresh();
}
function lmStatus(d) {
  const s = $("#lm-status"), n = (d.landmarks || []).length, sim = d.source === "sim" ? "SIM · " : "";
  const voice = d.source === "sim" ? "" : d.voice ? " · voice ✓" : " · voice assistant off";
  if (d.pose) { s.textContent = `● ${sim}map ${d.map} · robot ${lmPoseText(d.pose)} · ${n} landmark${n === 1 ? "" : "s"}${voice}`; s.className = "mono ok"; }
  else { s.textContent = `◐ ${sim}map ${d.map} · no robot pose (${d.ros || "—"}) · ${n} landmark${n === 1 ? "" : "s"}${voice}`; s.className = "mono warn"; }
  const cams = d.cameras || {}, dead = Object.keys(cams).filter((k) => !cams[k]), b = $("#btn-lm-add");
  b.disabled = !d.pose;
  b.title = !d.pose ? "no robot pose: localization not running or not initialised"
    : dead.length ? `no frame from ${dead.join(", ")} right now — the photos will lack them` : "save the robot's current map pose with photos from the cameras";
}
function lmRender(d) {
  const sig = JSON.stringify([d.map, d.ros_up, d.voice, d.source, d.landmarks]);
  if (sig === lmS.sig) return;
  lmS.sig = sig;
  const items = d.landmarks || [];
  $("#lm-list").replaceChildren(...(items.length ? items.map((lm) => lmCard(lm, d))
    : [el("div", { class: "placeholder" }, "No landmarks yet. Drive the robot somewhere, type a name and press “+ Add at robot”.")]));
}
async function lmLoadMap(source) {
  if (lmS.mapSrc === source && lmS.map) return;
  try { const r = await api("/api/landmarks/map"); lmS.map = r.meta || r; } catch (e) { lmS.map = null; return; }   // {map, meta: {resolution, origin, width, height}}
  lmS.mapSrc = source;
  const im = new Image();
  im.addEventListener("load", () => { lmS.sig = ""; if (lmS.last) lmRender(lmS.last); });
  im.src = `/api/landmarks/map.png?src=${source}&t=${Date.now()}`;
  lmS.mapImg = im;
}
async function lmRefresh() {
  let d;
  try { d = await api("/api/landmarks"); }
  catch (e) { const s = $("#lm-status"); s.textContent = "○ " + e.message; s.className = "mono muted"; $("#btn-lm-add").disabled = true; return; }
  lmS.last = d;
  await lmLoadMap(d.source);
  lmStatus(d); lmRender(d);
}
// ---- Anchors (the taught AprilTags; a tab of their own under Places): /api/apriltags
var tagTimer = null;
function loadAnchorsView() {
  tagRefresh();
  clearInterval(tagTimer);
  tagTimer = setInterval(() => { if (state.view === "anchors") tagRefresh(); }, 5000);
}
async function tagRefresh() {
  let d;
  try { d = await api("/api/apriltags"); } catch (e) { $("#tag-status").textContent = "○ " + e.message; return; }
  const taught = Object.entries(d.tags || {}).sort((a, b) => a[0] - b[0]), seen = d.in_view || {};
  const untaught = Object.keys(seen).filter((id) => !(id in (d.tags || {}))).sort((a, b) => a - b);
  // a tag the camera finds in few of its frames is not one to teach or to correct the pose from: say so, not "in view"
  const weak = (id) => seen[id] && seen[id].share != null && seen[id].share < 0.3;
  const ids = Object.keys(seen).sort((a, b) => a - b), steady = ids.filter((id) => !weak(id)), now_and_then = ids.filter(weak);
  $("#tag-status").textContent = `${taught.length} taught` + (steady.length ? ` · in view: ${steady.join(", ")}` : " · none in view")
    + (now_and_then.length ? ` · seen only now and then: ${now_and_then.join(", ")}` : "");
  // a square a tag, with the tag's own picture in it (Bryan, 2026-12-06: "a square instead of a log line. Show an
  // example of the April tag"): the paper on the wall can be matched to its square by eye
  const card = (id, t) => el("div", { class: "card tag-card" + (t ? "" : " untaught") },
    el("img", { class: "tag-pic", src: `/api/apriltags/picture/${encodeURIComponent(id)}.svg`, alt: `AprilTag ${id}`, title: `what tag ${id} looks like (tag36h11)`, loading: "lazy" }),
    el("span", { class: "tag-id" + (t && t.seen ? " seen" : "") }, `Tag ${id}`),
    t ? el("span", { class: "mono muted tag-where" }, `${t.x.toFixed(2)}, ${t.y.toFixed(2)} · ${t.z.toFixed(2)} m up`, el("br"), `on a ${t.on}`) : el("span", { class: "mono muted tag-where" }, "not taught"),
    t && t.off_square_deg > 10 ? el("span", { class: "tag warn", title: "its taught face is this far from flat on a wall or ceiling: the reading it was taught from was probably poor. Teach it again from closer or more square on" }, `${t.off_square_deg.toFixed(0)}° off square`) : null,
    seen[id] ? (weak(id)
      ? el("span", { class: "tag warn", title: "the camera finds it in only a few of its frames: Teach will refuse it and it cannot correct the pose. Is it flat on its wall, lit, and whole in the picture? Stand closer or squarer to it" }, `in ${Math.round(seen[id].share * 100)}% of frames · ${seen[id].range_m} m`)
      : el("span", { class: "tag", title: "a camera sees it now" }, `in view · ${seen[id].range_m} m`)) : null,
    t ? moreMenu([{ label: "Forget tag…", danger: true, title: "forget this tag (do this before moving it)", run: async () => {
      if (!confirm(`Forget tag ${id}? The robot will no longer use it to find itself until it is taught again.\nIts taught place is deleted: this cannot be undone, only taught again.`)) return;
      try { await api(`/api/apriltags/${id}`, { method: "DELETE" }); ok(`tag ${id} forgotten`); } catch (e) { err(e); }
      tagRefresh();
    } }]) : null);
  $("#tag-list").replaceChildren(...(taught.length || untaught.length
    ? [...taught.map(([id, t]) => card(id, t)), ...untaught.map((id) => card(id, null))]
    : [el("div", { class: "placeholder" }, "No tags taught. Park the robot where a camera sees a tag, check its place on the map, and press Teach.")]));
}
$("#btn-tag-refresh").onclick = () => tagRefresh();
$("#btn-tag-teach").onclick = async () => {
  const b = $("#btn-tag-teach"); b.disabled = true;
  try { const r = await post("/api/apriltags/teach", {}); ok(r.message); } catch (e) { err(e); }
  b.disabled = false; tagRefresh();
};
function loadLandmarksView() {
  lmRefresh();
  clearInterval(lmTimer);
  lmTimer = setInterval(() => { if (state.view === "landmarks") lmRefresh(); }, 5000);
}
async function lmAdd() {
  const name = $("#lm-name").value.trim();
  if (!name) { $("#lm-name").focus(); return err("give the landmark a name"); }
  const b = $("#btn-lm-add"); b.disabled = true; b.textContent = "capturing…";
  try {
    const r = await post("/api/landmarks", { name });
    ok(`added ${r.landmark.name} at ${lmPoseText(r.landmark)}${r.missing && r.missing.length ? " — no frame from " + r.missing.join(", ") : ""}`);
    $("#lm-name").value = "";
  } catch (e) { err(e); }
  b.textContent = "+ Add at robot"; b.disabled = false;
  lmRefresh();
}
async function lmGoto(lm) {
  if (!confirm(`Send the robot to “${lm.name}” (${lmPoseText(lm)})? It drives by itself — be ready to HALT (top right, or Esc twice).`)) return;
  showView("map");        // to the live map as soon as the Go is accepted: the drive is the thing to watch (HALT is in the header on every view)
  try { await post(`/api/landmarks/${encodeURIComponent(lm.id)}/goto`, {}); ok(`goal sent: ${lm.name}`); } catch (e) { err(e); }
}
async function lmRename(lm) {
  const r = await modal({ title: `Rename “${lm.name}”`, fields: [{ name: "name", label: "Name", value: lm.name }], submit: "Rename" });
  if (!r || !r.name.trim() || r.name.trim() === lm.name) return;
  try { await post(`/api/landmarks/${encodeURIComponent(lm.id)}`, { name: r.name.trim() }); ok("renamed"); } catch (e) { err(e); }
  lmRefresh();
}
async function lmRecapture(lm, pose) {
  if (pose && !confirm(`Update “${lm.name}” to where the robot stands now, and retake its photos?`)) return;
  try {
    const r = await post(`/api/landmarks/${encodeURIComponent(lm.id)}/recapture`, { pose, images: true });
    ok(`${pose ? "updated" : "photos retaken"}: ${lm.name}${r.missing && r.missing.length ? " — no frame from " + r.missing.join(", ") : ""}`);
  } catch (e) { err(e); }
  lmRefresh();
}
async function lmDelete(lm) {
  if (!confirm(`Delete landmark “${lm.name}”, its photos and its tasks?\nThis cannot be undone.`)) return;
  try { await api(`/api/landmarks/${encodeURIComponent(lm.id)}`, { method: "DELETE" }); ok(`deleted ${lm.name}`); } catch (e) { err(e); }
  lmRefresh();
}
$("#btn-lm-add").addEventListener("click", lmAdd);
$("#btn-lm-refresh").addEventListener("click", () => { lmS.sig = ""; lmRefresh(); });
$("#lm-name").addEventListener("keydown", (e) => { if (e.key === "Enter") lmAdd(); });

// ---- view switching (Datasets / Models / Evals) ----
const VIEWS = ["skills", "datasets", "models", "evals", "robot", "routes", "landmarks", "anchors", "map", "maps", "services", "folks", "backdoor"];
// ---- the header's areas: Drive, Places and Skills each hold several views. The area of the view that is up is open
// (its views in the header); a click on a closed one opens the view last used there. Views, hashes and buttons are
// what they were: this is only which buttons are in sight.
const AREA_OF = {};
document.querySelectorAll(".nav-area").forEach((a) => a.querySelectorAll(".nav-btn").forEach((b) => { AREA_OF[b.dataset.view] = a.dataset.area; }));
const areaLast = (() => { try { return JSON.parse(localStorage.getItem("nav.last") || "{}") || {}; } catch (e) { return {}; } })();
function navAreas(v) {
  const area = AREA_OF[v];
  document.querySelectorAll(".nav-area").forEach((a) => a.classList.toggle("open", a.dataset.area === area));
  if (area && areaLast[area] !== v) { areaLast[area] = v; try { localStorage.setItem("nav.last", JSON.stringify(areaLast)); } catch (e) { /* storage blocked */ } }
}
document.querySelectorAll(".area-btn").forEach((b) => b.addEventListener("click", () => {
  const area = b.closest(".nav-area"); if (area.classList.contains("open")) return;
  const views = [...area.querySelectorAll(".nav-btn")].filter((x) => !x.hidden).map((x) => x.dataset.view);
  showView(views.includes(areaLast[area.dataset.area]) ? areaLast[area.dataset.area] : views[0]);
}));
// Live is one view in two places: "map" (Inside) and "outside", which is the same view with the 3D page told to put
// the house's map away. state.view is "map" for both, so everything that asks "is Live up?" is as it was.
const isView = (v) => VIEWS.includes(v) || v === "outside";
function livePlaceSend() {
  try { $("#map-frame").contentWindow.postMessage({ rdPlace: state.place || "inside" }, "*"); } catch (e) { /* no frame yet: it asks when it loads */ }
}
window.addEventListener("message", (e) => { if (e.data && e.data.rdPlaceAsk && e.source === $("#map-frame").contentWindow) livePlaceSend(); });
function showView(v) {
  const tab = v;                                   // what the header marks and the address says
  if (v === "outside" || v === "map") state.place = v === "outside" ? "outside" : "inside";
  if (v === "outside") v = "map";
  state.view = v;
  VIEWS.forEach((name) => { $("#view-" + name).hidden = name !== v; });
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === tab));
  navAreas(tab);
  if (v === "datasets" && typeof datasetsFirstOpen === "function") datasetsFirstOpen();
  if (v === "skills") loadSkills();
  if (v === "models") loadModels();
  if (v === "evals") loadEvals();
  if (v === "robot") loadRobot();
  if (v === "routes") loadRoutesView();
  if (v === "map") { loadMapView(); livePlaceSend(); if (typeof actlog !== "undefined" && actlog) actlogRefresh(); }
  if (v === "services") loadServicesView();
  if (v === "folks") loadFolksView();
  if (v === "landmarks") loadLandmarksView();
  if (v === "anchors") loadAnchorsView();
  if (v === "maps") loadMapsView();
  if (v === "backdoor") { const fr = $("#backdoor-frame"); if (!fr.getAttribute("src")) fr.src = "/backdoor/"; }
  // the header's right side belongs to the robot page while that view is up; the dataset
  // monitor / refresh controls only make sense on the dataset views
  if (location.hash !== "#" + tab) location.hash = "#" + tab;
}
document.querySelectorAll(".nav-btn").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
window.addEventListener("hashchange", () => { const v = location.hash.slice(1); if (isView(v)) showView(v); });
showView(isView(location.hash.slice(1)) ? location.hash.slice(1) : "map");      // Live is the page the console opens on

// ---- skills: one card per thing the robot can be asked to do (/api/skills, rd_manager/skills.py). The success rate
// is the big number, with how many runs it stands on and how many of them a person judged; under it the model a
// spoken request runs, the data, each model's own score and the last runs as a row of marks. Datasets, Models and
// Evals are the detail behind it: the card's links open them on the right entry.
const SKILL_STAGE = { "in use": ["ok", "in use"], trained: ["", "trained, not asked for yet"], "data only": ["", "data only"], "runs only": ["", "runs only"] };
function skillRateText(r) {
  if (!r) return "not run yet";
  const who = r.judged === r.runs ? "all judged by you" : r.judged ? `${r.judged} judged by you, ${r.self_scored} scored by the run itself` : "scored by the runs themselves, none judged by you";
  // a run is one attempt, but an eval entered by hand can hold many: then the count is attempts, over so many runs
  const what = r.episodes === r.runs ? `${r.successes} of ${r.runs} ${r.runs === 1 ? "run" : "runs"} passed` : `${r.successes} of ${r.episodes} attempts passed, over ${r.runs} ${r.runs === 1 ? "run" : "runs"}`;
  return `${what} · ${who}`;
}
function skillOpenEvals(modelName) {
  showView("evals");
  const pick = () => { const g = (state.evalGroups || []).find((x) => String(x.model_key).split("@")[0] === modelName); if (g && state.evalGroup !== g.model_key) { state.evalGroup = g.model_key; state.evalSel = new Set(); state.evalPlaying = null; loadEvals(); } };
  pick(); setTimeout(pick, 1200);                 // the groups may still be loading
}
function skillCard(s) {
  const r = s.rate, level = !r ? "off" : r.pct >= 80 ? "ok" : r.pct >= 50 ? "warn" : "bad";
  const [stageCls, stageText] = SKILL_STAGE[s.stage] || ["", s.stage];
  const dep = s.deployed;
  const marks = el("div", { class: "skill-marks", title: "the last runs, oldest first: filled = passed, hollow = failed, amber = some of its attempts; a ring = judged by you" },
    ...s.history.map((h) => el("span", { class: "mark " + (h.successes >= h.episodes ? "pass" : h.successes ? "part" : "fail") + (h.judged ? " judged" : ""),
      title: `${h.name}\n${fmtDate(h.created)} · ${h.model || "no model recorded"} · ${h.successes}/${h.episodes}` + (h.judged ? " · your verdict" : " · scored by the run") })));
  return el("div", { class: "card skill-card" },
    el("div", { class: "card-top" }, el("span", { class: "card-name" }, s.name), el("span", { class: "tag " + stageCls }, stageText)),
    s.name.toLowerCase() !== s.instruction.toLowerCase() ? el("div", { class: "muted skill-sub" }, `instruction: “${s.instruction}”`) : null,
    el("div", { class: "skill-rate " + level },
      el("span", { class: "big" }, r ? `${r.pct}%` : "—"),
      el("span", { class: "skill-rate-text" }, el("div", {}, r ? (r.of === "deployed" ? "success with the deployed model" : "success across every model run on it") : "success rate"),
        el("div", { class: "muted" }, skillRateText(r)))),
    s.history.length ? marks : null,
    el("div", { class: "skill-facts" },
      el("span", { class: "k" }, "Deployed"),
      dep ? el("span", {}, el("b", {}, dep.model || "no model named"), ` · “Robot Disco, ${s.asked[0].say}” at ${dep.landmark}`,
          dep.serving_now ? el("span", { class: "tag ok", style: "margin-left:8px", title: "the inference server has this model's checkpoint loaded now" }, "serving now") : null)
        : el("span", { class: "muted" }, "no landmark task asks for it yet (Landmarks → + Task)"),
      el("span", { class: "k" }, "Data"),
      s.datasets.length ? el("span", {}, ...s.datasets.flatMap((d, i) => [i ? " · " : "", el("a", { href: "#datasets", onclick: (ev) => { ev.preventDefault(); showView("datasets"); selectDataset(d.name); } }, d.name), ` ${d.episodes} episodes`]))
        : el("span", { class: "muted" }, "no dataset records this instruction"),
      el("span", { class: "k" }, "Models"),
      s.models.length ? el("div", { class: "skill-models" }, ...s.models.map((m) => el("div", {},
          el("a", { href: "#evals", title: "this model's runs", onclick: (ev) => { ev.preventDefault(); skillOpenEvals(m.name); } }, m.name),
          m.deployed ? el("span", { class: "tag ok", style: "margin-left:6px" }, "deployed") : null,
          el("span", { class: "mono muted", style: "margin-left:8px", title: m.rate ? `${m.rate.episodes} attempts over ${m.rate.runs} runs` : "" }, m.rate ? `${m.rate.successes}/${m.rate.episodes} passed (${m.rate.pct}%)` : "not run"),
          m.status && m.status !== "done" ? el("span", { class: "tag warn", style: "margin-left:6px" }, m.status) : null)))
        : el("span", { class: "muted" }, "none trained on its data")));
}
async function loadSkills() {
  let d; try { d = await api("/api/skills"); } catch (e) { return err(e); }
  const list = $("#skills-list"), n = d.skills.length, used = d.skills.filter((s) => s.asked.length).length;
  $("#skills-summary").textContent = n ? `${n} skill${n === 1 ? "" : "s"} · ${used} in use` + (d.evals_without_task ? ` · ${d.evals_without_task} runs with no task recorded (Evals)` : "") : "";
  list.replaceChildren(...(n ? d.skills.map(skillCard)
    : [el("div", { class: "placeholder" }, "No skills yet. Record a dataset on VLA Teleop, train a model on it, then tie it to a place with Landmarks → + Task.")]));
}
$("#btn-skills-refresh").addEventListener("click", loadSkills);

// ---- models ----
const fmtDate = (ts) => new Date(ts * 1000).toLocaleString();
const fmtSize = (mb) => (mb >= 1000 ? (mb / 1000).toFixed(1) + " GB" : Math.round(mb) + " MB");
async function loadModels() {
  let data; try { data = await api("/api/models"); } catch (e) { return err(e); }
  state.models = data.models;
  const training = data.models.filter((m) => m.status === "training").length;
  $("#models-summary").textContent = `${data.models.length} model(s)${training ? ` · ${training} training` : ""}`;
  const box = $("#models-list"); box.replaceChildren();
  if (!data.models.length) { box.append(el("div", { class: "placeholder" }, "No trained models yet.")); return; }
  for (const m of data.models) box.append(modelCard(m));
}
function modelCard(m) {
  const meta = el("div", { class: "card-meta" });
  const add = (label, val) => meta.append(el("span", {}, `${label}: `, el("b", {}, String(val))));
  add("policy", m.policy || "?");
  add("dataset", m.dataset || "?");
  add("steps", m.steps ?? "?");
  add("checkpoints", m.checkpoints && m.checkpoints.length ? m.checkpoints.join(", ") : "—");
  add("size", fmtSize(m.size_mb || 0));
  add("created", fmtDate(m.created));

  const card = el("div", { class: "card" + (m.status === "training" ? " training" : "") },
    el("div", { class: "card-top" },
      el("span", { class: "card-name" }, m.name),
      el("span", { class: "badge-status " + m.status }, m.status === "receiving" ? "receiving…" : m.status),
      m.sending ? el("span", { class: "badge-status training", title: "the checkpoint is being copied to the robot: about 900 MB, minutes over Wi-Fi" },
        `sending to robot… ${Math.floor(m.sending.seconds / 60)}:${String(m.sending.seconds % 60).padStart(2, "0")}`) : ""),
    meta);

  if (m.status === "training") {
    if (m.step && m.total) {
      const pct = Math.round((100 * m.step) / m.total);
      card.append(
        el("div", { class: "card-meta live" }, `step ${m.step}/${m.total} (${pct}%) · loss ${m.loss ?? "?"} · ${m.rate ?? "?"} step/s · ETA ${m.eta ?? "?"}`),
        el("div", { class: "progress" }, el("span", { style: `width:${pct}%` })));
    } else {
      card.append(el("div", { class: "card-meta live" }, `training… loss ${m.loss ?? "?"}`));
    }
  }

  const foot = el("div", { class: "card-foot" });
  if (m.status === "training") {
    foot.append(el("span", { class: "muted" }, "actions available once training finishes"));
  } else if (m.status === "receiving") {
    foot.append(el("span", { class: "muted" }, "arriving from the GPU box; its details and actions appear when the copy is complete"));
  } else if (m.sending) {
    foot.append(el("span", { class: "muted" }, "being sent to the robot; the other actions come back when it has arrived"));
  } else {
    foot.append(
      el("a", { class: "btn tiny", href: `/api/models/${encodeURIComponent(m.name)}/download` }, "⬇ download"),
      el("button", { class: "btn tiny", title: "copy the newest checkpoint to the robot and make it the one it serves", onclick: () => doPushModel(m) }, "→ robot"),
      el("button", { class: "btn tiny", onclick: () => doRenameModel(m.name) }, "rename"),
      moreMenu([{ label: "Delete model…", danger: true, run: () => doDeleteModel(m.name) }]));
  }
  card.append(foot);
  return card;
}
async function doPushModel(m) {
  const steps = m.checkpoints || [];
  const v = await modal({ title: `Send "${m.name}" to the robot`, submit: "Send",
    fields: [{ name: "step", label: `checkpoint (${steps.join(", ") || "none"}); empty = the newest`, type: "text", value: "" }] });
  if (!v) return;
  try {
    const sent = post(`/api/models/${encodeURIComponent(m.name)}/push`, { step: v.step || null });
    setTimeout(loadModels, 600);            // the card shows "sending to robot…" while the copy runs
    const r = await sent;
    ok(`${r.spec} copied to the robot` + (r.served ? " and served" : r.serve_error ? ` (not served: ${r.serve_error})` : ""));
  } catch (e) { err(e); }
  loadModels();
}
async function doRenameModel(name) {
  const v = await modal({ title: `Rename model "${name}"`, submit: "Rename",
    fields: [{ name: "new_name", label: "new name", type: "text", value: name }] });
  if (!v || !v.new_name || v.new_name === name) return;
  try { await post(`/api/models/${encodeURIComponent(name)}/rename`, { new_name: v.new_name }); ok("renamed"); loadModels(); }
  catch (e) { err(e); }
}
async function doDeleteModel(name) {
  if (!confirm(`Delete model "${name}" and all its checkpoints? This cannot be undone.`)) return;
  try { await post(`/api/models/${encodeURIComponent(name)}/delete`, { confirm: true }); ok(`deleted ${name}`); loadModels(); }
  catch (e) { err(e); }
}
$("#btn-models-refresh").addEventListener("click", loadModels);

// ---- evals: laid out as the Datasets tab is. Left, the models that have runs; right, the chosen model's runs in a
// table (rating, notes and operator edited in place) over a player for the run's video. ----
// the runs of one model, newest first; with "rated first" on, the rated ones lead (they are often the oldest, far
// down a long list: the side panel said "2 rated" over a screen of empty stars)
function evalGroupRuns(k) {
  const runs = (state.evals || []).filter((ev) => (ev.model_key || "unassigned") === k);
  return state.evalRatedFirst ? [...runs].sort((a, b) => (b.rating ? 1 : 0) - (a.rating ? 1 : 0)) : runs;
}
async function loadEvals() {
  let data; try { data = await api("/api/evals"); } catch (e) { return err(e); }
  state.evals = data.evals;
  let groups = []; try { groups = (await api("/api/evals/groups")).groups; } catch (e) { groups = []; }
  // newest activity first (the server's order), unassigned and anything the roll-up missed after
  const keys = [...new Set(data.evals.map((ev) => ev.model_key || "unassigned"))];
  const order = groups.map((g) => g.model_key).filter((k) => keys.includes(k));
  for (const k of keys) if (!order.includes(k)) order.push(k);
  state.evalGroups = order.map((k) => groups.find((g) => g.model_key === k) || { model_key: k, runs: evalGroupRuns(k).length, rated: 0, rating: null });
  if (!order.includes(state.evalGroup)) state.evalGroup = order[0] || null;
  state.evalSel = new Set([...(state.evalSel || [])].filter((n) => data.evals.some((ev) => ev.name === n)));
  renderEvalGroups(); renderEvalRuns();
  // as the Datasets tab opens on its first episode: the first run with a video is loaded, not started
  const runs = evalGroupRuns(state.evalGroup);
  if (!runs.some((r) => r.name === state.evalPlaying)) {
    const first = runs.find((r) => r.videos && r.videos.length);
    if (first) playEval(first.name, false); else closeEvalPlayer();
  }
}
function renderEvalGroups() {
  const box = $("#eval-groups"); box.replaceChildren();
  for (const g of state.evalGroups || []) {
    const k = g.model_key;
    const stars = g.rating != null
      ? el("span", { class: "group-rating", title: `${g.rated} of ${g.runs} runs rated` },
          "★".repeat(Math.round(g.rating)) + "☆".repeat(5 - Math.round(g.rating)), " ", el("b", {}, g.rating.toFixed(2)))
      : el("span", { class: "muted" }, "no ratings yet");
    box.append(el("div", { class: "ds-card" + (k === state.evalGroup ? " selected" : ""),
      onclick: () => { if (state.evalGroup === k) return; state.evalGroup = k; state.evalSel = new Set(); state.evalPlaying = null; loadEvals(); } },
      el("div", { class: "ds-top" }, el("span", { class: "ds-name" }, k === "unassigned" ? "unassigned model" : k)),
      el("div", { class: "ds-meta" }, `${g.runs} run${g.runs === 1 ? "" : "s"} · ${g.rated} rated`,
        g.success_rate != null ? ` · success ${Math.round(g.success_rate * 100)}%` : "", g.inferred ? ` · ${g.inferred} assigned by hand` : ""),
      el("div", { class: "ds-meta" }, stars)));
  }
}
function evalStars(ev) {
  const cur = ev.rating || 0;
  const box = el("span", { class: "stars" });
  for (let i = 1; i <= 5; i++)
    box.append(el("span", { class: i <= cur ? "on" : "", onclick: () => annotateEval(ev.name, { rating: i === cur ? null : i }) }, "★"));
  return box;
}
function renderEvalRuns() {
  const k = state.evalGroup, runs = k ? evalGroupRuns(k) : [];
  $("#evals-title").textContent = k ? `Runs — ${k === "unassigned" ? "unassigned model" : k}` : "Runs";
  $("#evals-empty").hidden = runs.length > 0; $("#evals-table").hidden = !runs.length; $("#evals-toolbar").hidden = !runs.length;
  const body = $("#evals-body"); body.replaceChildren();
  for (const ev of runs) {
    const sel = el("input", { type: "checkbox" }); sel.checked = state.evalSel.has(ev.name);
    sel.addEventListener("change", () => { sel.checked ? state.evalSel.add(ev.name) : state.evalSel.delete(ev.name); updateEvalSel(); });
    const notes = el("input", { class: "ep-input", value: ev.notes || "", placeholder: "notes…" });
    notes.addEventListener("change", () => annotateEval(ev.name, { notes: notes.value }, true));
    const oper = el("input", { class: "ep-input", value: ev.operator || "", placeholder: "operator" });
    oper.addEventListener("change", () => annotateEval(ev.name, { operator: oper.value }, true));
    // pass / fail. A run scores itself by how it ended ("done" = the hand's end condition, which a grasp of thin air
    // also meets); a click here is the operator's verdict and replaces that. Hand-entered evals of several episodes
    // keep their n/m.
    let result;
    if ((ev.episodes || 1) > 1) result = el("span", { class: "mono" }, `${ev.successes || 0}/${ev.episodes}`);
    else {
      const pass = !!ev.successes;
      result = el("button", { class: "btn tiny verdict " + (pass ? "pass" : "fail") + (ev.judged ? " judged" : ""),
        title: (ev.judged ? "your verdict" : `scored by the run itself${ev.ended ? ": it ended “" + ev.ended + "”" : ""}`) + " — click to mark it " + (pass ? "failed" : "passed"),
        onclick: () => annotateEval(ev.name, { episodes: 1, successes: pass ? 0 : 1, judged: true }, true) }, pass ? "✓ pass" : "✗ fail");
    }
    const facts = [ev.checkpoint ? "checkpoint " + ev.checkpoint + (ev.checkpoint_inferred ? " (assigned by hand)" : "") : "no checkpoint recorded",
      ev.server ? "server " + ev.server : "", ev.fps != null ? ev.fps + " fps" : "", ev.n_action_steps != null ? "n-act " + ev.n_action_steps : "",
      ev.exposure && Object.keys(ev.exposure).length ? "exposure " + Object.values(ev.exposure).map(Math.round).join(" / ") : ""].filter(Boolean).join("\n");
    const hasVideo = !!(ev.videos && ev.videos.length);
    const play = el("button", { class: "btn tiny primary", title: hasVideo ? "replay this run's video" : "this run has no video" + (ev.video_error ? ": " + ev.video_error : ""), onclick: () => playEval(ev.name, true) }, "▶");
    play.disabled = !hasVideo;
    body.append(el("tr", { class: ev.name === state.evalPlaying ? "playing" : "", "data-eval": ev.name },
      el("td", { class: "c-sel" }, sel),
      el("td", { title: facts }, el("div", {}, ev.name), el("div", { class: "muted", style: "font-size:11px" }, fmtDate(ev.created))),
      el("td", {}, ev.task || "—"),
      el("td", {}, ev.landmark ? "⌖ " + ev.landmark : "—"),
      el("td", { class: "c-len" }, ev.steps != null ? String(ev.steps) : "—"),
      el("td", { class: "c-len" }, ev.duration_s != null ? ev.duration_s + "s" : "—"),
      el("td", { class: "c-num" }, result),
      el("td", { class: "c-rate" }, evalStars(ev)),
      el("td", {}, notes),
      el("td", { class: "c-op" }, oper),
      el("td", { class: "c-act" }, play,
        el("a", { class: "btn tiny", href: `/api/evals/${encodeURIComponent(ev.name)}/download`, title: "download the run" }, "⬇"),
        el("button", { class: "btn tiny", onclick: () => doRenameEval(ev.name) }, "rename"),
        el("button", { class: "btn tiny danger quiet", onclick: () => doDeleteEval(ev.name) }, "del"))));
  }
  foldSameColumns($("#evals-table"), $("#evals-same"), [{ i: 2, label: "task" }, { i: 3, label: "at" }]);
  const rated = runs.filter((r) => r.rating).length, th = $("#evals-rate-th");
  th.textContent = runs.length ? `rating ${rated}/${runs.length}` + (state.evalRatedFirst ? " ▾" : "") : "rating";
  th.className = "c-rate" + (rated ? " sortable" : "") + (state.evalRatedFirst ? " on" : "");
  th.title = rated ? `${rated} of ${runs.length} runs are rated — click to ${state.evalRatedFirst ? "go back to newest first" : "bring the rated runs to the top"}` : "no run of this model is rated yet";
  updateEvalSel();
}
$("#evals-rate-th").addEventListener("click", () => { state.evalRatedFirst = !state.evalRatedFirst; renderEvalRuns(); });
function updateEvalSel() {
  const runs = evalGroupRuns(state.evalGroup), n = runs.filter((r) => state.evalSel.has(r.name)).length;
  $("#btn-eval-del-selected").disabled = !n;
  $("#btn-eval-del-selected").textContent = n ? `Delete selected (${n})` : "Delete selected";
  $("#evals-sel-all").checked = !!runs.length && n === runs.length;
  updateEvalNav();
}
function updateEvalNav() {
  const vids = evalGroupRuns(state.evalGroup).filter((r) => r.videos && r.videos.length), i = vids.findIndex((r) => r.name === state.evalPlaying);
  $("#btn-eval-prev").disabled = i <= 0; $("#btn-eval-next").disabled = i < 0 || i >= vids.length - 1;
}
function playEval(name, start) {
  const ev = (state.evals || []).find((x) => x.name === name); if (!ev) return;
  state.evalPlaying = name;
  $("#eval-player-label").textContent = `${name}${ev.task ? " · " + ev.task : ""}${ev.landmark ? " · ⌖ " + ev.landmark : ""}`;
  $("#eval-player-frame").replaceChildren(el("video", { src: `/api/evals/${encodeURIComponent(name)}/video`, controls: true, autoplay: !!start, preload: "metadata",
    style: "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000" }));
  for (const tr of $("#evals-body").children) tr.classList.toggle("playing", tr.dataset.eval === name);
  updateEvalNav();
}
function closeEvalPlayer() {
  state.evalPlaying = null; $("#eval-player-label").textContent = "Player";
  $("#eval-player-frame").replaceChildren(el("div", { class: "placeholder" }, "Press ▶ on a run to replay its video."));
  updateEvalNav();
}
function stepEval(d) {
  const vids = evalGroupRuns(state.evalGroup).filter((r) => r.videos && r.videos.length), i = vids.findIndex((r) => r.name === state.evalPlaying);
  if (i >= 0 && vids[i + d]) playEval(vids[i + d].name, true);
}
$("#btn-eval-prev").addEventListener("click", () => stepEval(-1));
$("#btn-eval-next").addEventListener("click", () => stepEval(1));
$("#evals-sel-all").addEventListener("change", (e) => {
  state.evalSel = new Set(e.target.checked ? evalGroupRuns(state.evalGroup).map((r) => r.name) : []); renderEvalRuns();
});
$("#btn-eval-del-selected").addEventListener("click", async () => {
  const names = evalGroupRuns(state.evalGroup).map((r) => r.name).filter((n) => state.evalSel.has(n));
  if (!names.length || !confirm(`Delete ${names.length} eval run${names.length === 1 ? "" : "s"} and ${names.length === 1 ? "its" : "their"} videos?\nThis cannot be undone.`)) return;
  let done = 0;
  for (const n of names) { try { await post(`/api/evals/${encodeURIComponent(n)}/delete`, { confirm: true }); done++; } catch (e) { err(e); } }
  ok(`deleted ${done} run${done === 1 ? "" : "s"}`); state.evalSel = new Set(); loadEvals();
});
$("#btn-eval-assign").addEventListener("click", async () => {
  const all = evalGroupRuns(state.evalGroup), picked = all.filter((r) => state.evalSel.has(r.name)), runs = picked.length ? picked : all;
  if (!runs.length) return;
  const models = (state.models || []).map((m) => m.name);
  const v = await modal({ title: `Assign a model to ${runs.length} run${runs.length === 1 ? "" : "s"}`, submit: "Assign",
    fields: [
      { name: "checkpoint", label: "checkpoint (train/<run>/checkpoints/<step>)", type: "text", value: runs[0].checkpoint || "",
        placeholder: models.length ? `e.g. train/${models[0]}/checkpoints/020000` : "train/<run>/checkpoints/020000",
        hint: "Sets the same checkpoint on these runs and moves them under that model. Marked as assigned by hand, so it stays distinguishable from what the server reported." },
    ] });
  if (!v || !v.checkpoint) return;
  try {
    await post("/api/evals/bulk_annotate", { names: runs.map((r) => r.name), fields: { checkpoint: v.checkpoint, checkpoint_inferred: true } });
    ok(`assigned ${runs.length} runs`); state.evalSel = new Set(); loadEvals();
  } catch (e) { err(e); }
});
async function annotateEval(name, fields, silent) {
  try {
    await post(`/api/evals/${encodeURIComponent(name)}/annotate`, fields);
    const e = state.evals.find((x) => x.name === name); if (e) Object.assign(e, fields);
    if ("rating" in fields || "successes" in fields) loadEvals();   // the model's combined rating and success rate change with it
    if (!silent) ok("saved");
  } catch (e) { err(e); }
}
async function doRenameEval(name) {
  const v = await modal({ title: `Rename eval "${name}"`, submit: "Rename",
    fields: [{ name: "new_name", label: "new name", type: "text", value: name }] });
  if (!v || !v.new_name || v.new_name === name) return;
  try { await post(`/api/evals/${encodeURIComponent(name)}/rename`, { new_name: v.new_name }); ok("renamed"); loadEvals(); } catch (e) { err(e); }
}
async function doDeleteEval(name) {
  if (!confirm(`Delete eval "${name}" and its video?\nThis cannot be undone.`)) return;
  try { await post(`/api/evals/${encodeURIComponent(name)}/delete`, { confirm: true }); ok(`deleted ${name}`); loadEvals(); } catch (e) { err(e); }
}
async function newEval() {
  const models = (state.models || []).filter((m) => m.status !== "training").map((m) => ({ value: m.name, label: m.name }));
  const v = await modal({ title: "New eval", submit: "Create", fields: [
    { name: "name", label: "eval name", type: "text", placeholder: "e.g. hd_bucket_smolvla_run1" },
    (models.length
      ? { name: "model", label: "model", type: "select", options: [{ value: "", label: "—" }, ...models] }
      : { name: "model", label: "model", type: "text" }),
    { name: "task", label: "task", type: "text" },
    { name: "episodes", label: "episodes", type: "number" },
    { name: "successes", label: "successes", type: "number" },
    { name: "operator", label: "operator", type: "text" },
    { name: "notes", label: "notes", type: "text" },
  ] });
  if (!v || !v.name) return;
  if (v.episodes && v.successes) v.success_rate = Number(v.successes) / Number(v.episodes);
  try { await post("/api/evals", v); ok(`created ${v.name}`); loadEvals(); } catch (e) { err(e); }
}
$("#btn-evals-refresh").addEventListener("click", loadEvals);
$("#btn-eval-new").addEventListener("click", newEval);
// The list follows the registry: a run appears when it has finished. Re-read every 15 s while the tab is visible and
// nobody is typing. (A "live" checkbox switched this off until 2026-12-03; nobody had a use for it off.)
setInterval(() => {
  if (state.view !== "evals" || document.visibilityState !== "visible") return;
  const a = document.activeElement;
  if (a && a.closest && a.closest("#view-evals") && ["INPUT", "TEXTAREA", "SELECT"].includes(a.tagName)) return;
  loadEvals();
}, 15000);

// ---- robot view: the page the robot PC serves (teleop panel / eval), embedded ----
let robotTimer = null;
function robotStatus(r) {
  const s = $("#robot-status"), c = r.config || {};
  if (r.reachable) {
    s.textContent = `● ${c.mode || "up"} — ${c.title || r.url}`; s.className = "mono ok";
  } else {
    s.textContent = "○ not running"; s.className = "mono muted";
  }
  $("#robot-hint").hidden = r.reachable;
  $("#robot-frame").hidden = !r.reachable;
}
async function loadRobot() {
  let r; try { r = await api("/api/robot"); } catch (e) { return err(e); }
  const inp = $("#robot-url"); if (!inp.value) inp.value = r.url;
  const url = inp.value || r.url, fr = $("#robot-frame");
  if (r.reachable && fr.dataset.src !== url) { fr.src = url; fr.dataset.src = url; }
  robotStatus(r);
  clearInterval(robotTimer);
  robotTimer = setInterval(async () => {
    if (state.view !== "robot") return;
    try {
      const rr = await api("/api/robot");
      const was = $("#robot-frame").hidden;
      robotStatus(rr);
      if (rr.reachable && was) { fr.src = url; fr.dataset.src = url; }   // came up: load it
    } catch (e) { /* keep the last status */ }
  }, 5000);
}
$("#robot-url").addEventListener("change", () => { const fr = $("#robot-frame"); fr.src = $("#robot-url").value; fr.dataset.src = fr.src; });

// ---- routes view: the route editor the robot PC serves (map + live pose + waypoints), embedded ----
let routeTimer = null;
function routeStatus(r) {
  const s = $("#route-status"), i = r.info || {};
  if (r.reachable) {
    const p = i.pose ? `robot (${i.pose.x.toFixed(2)}, ${i.pose.y.toFixed(2)})` : `no robot pose: ${i.ros || "—"}`;
    s.textContent = `● route editor — map ${i.map || "?"} · ${p}`; s.className = "mono ok";
  } else {
    s.textContent = "○ route editor not running"; s.className = "mono muted";
  }
  $("#route-hint").hidden = r.reachable;
  $("#route-frame").hidden = !r.reachable;
}
async function loadRoutesView() {
  let r; try { r = await api("/api/route_editor"); } catch (e) { return err(e); }
  const inp = $("#route-url"); if (!inp.value) inp.value = r.url;
  const url = inp.value || r.url, fr = $("#route-frame");
  $("#route-open").href = url;
  if (r.reachable && fr.dataset.src !== url) { fr.src = url; fr.dataset.src = url; }
  routeStatus(r);
  clearInterval(routeTimer);
  routeTimer = setInterval(async () => {
    if (state.view !== "routes") return;
    try {
      const rr = await api("/api/route_editor");
      const was = $("#route-frame").hidden;
      routeStatus(rr);
      if (rr.reachable && was) { fr.src = url; fr.dataset.src = url; }
    } catch (e) { /* keep the last status */ }
  }, 5000);
}
$("#route-url").addEventListener("change", () => { const fr = $("#route-frame"); fr.src = $("#route-url").value; fr.dataset.src = fr.src; $("#route-open").href = fr.src; });


// ---- folks view: the people the robot knows (robot_face's Folks page on the robot PC, port 8096), embedded ----
let folksTimer = null;
function folksStatus(r) {
  const s = $("#folks-status"), i = r.info || {};
  if (r.reachable) {
    const live = i.live && i.live.id ? ` · in view: ${i.live.name || i.live.id}` : "";
    s.textContent = `● face node — ${i.count} known${live}`; s.className = "mono ok";
  } else {
    s.textContent = "○ face node not running"; s.className = "mono muted";
  }
  $("#folks-hint").hidden = r.reachable;
  $("#folks-frame").hidden = !r.reachable;
}
async function loadFolksView() {
  let r; try { r = await api("/api/folks"); } catch (e) { return err(e); }
  const inp = $("#folks-url"); if (!inp.value) inp.value = r.url;
  const url = inp.value || r.url, fr = $("#folks-frame");
  $("#folks-open").href = url;
  if (r.reachable && fr.dataset.src !== url) { fr.src = url; fr.dataset.src = url; }
  folksStatus(r);
  clearInterval(folksTimer);
  folksTimer = setInterval(async () => {
    if (state.view !== "folks") return;
    try {
      const rr = await api("/api/folks");
      const was = $("#folks-frame").hidden;
      folksStatus(rr);
      if (rr.reachable && was) { fr.src = url; fr.dataset.src = url; }
    } catch (e) { /* keep the last status */ }
  }, 5000);
}
$("#folks-wink").addEventListener("click", async () => { try { await post("/api/people/any/wink", {}); } catch (e) { err(e); } });
$("#folks-url").addEventListener("change", () => { const fr = $("#folks-frame"); fr.src = $("#folks-url").value; fr.dataset.src = fr.src; $("#folks-open").href = fr.src; });

// ---- map view: the 3D map page (map + robot + lidar scans), embedded ----
let mapTimer = null;
async function loadMapView() {
  let r; try { r = await api("/api/route_editor?scope=map"); } catch (e) { return err(e); }
  const url = r.url + "3d", fr = $("#map-frame"), s = $("#map-status");   // the 3D view
  document.querySelectorAll('input[name="map-source"]').forEach((x) => { x.checked = x.value === r.source; });
  $("#map-open").href = url;
  const show = (rr) => {
    const i = rr.info || {};
    if (rr.reachable) { s.textContent = `● ${rr.source === "sim" ? "SIM · " : ""}map ${i.map || "?"} · ${i.pose ? `robot (${i.pose.x.toFixed(2)}, ${i.pose.y.toFixed(2)})` : "no robot pose: " + (i.ros || "—")}`; s.className = "mono ok"; }
    else { s.textContent = "○ map page not running"; s.className = "mono muted"; }
    $("#map-hint").hidden = rr.reachable; fr.hidden = !rr.reachable;
    if (rr.reachable && fr.dataset.src !== url) { fr.src = url; fr.dataset.src = url; }
  };
  show(r);
  clearInterval(mapTimer);
  mapTimer = setInterval(async () => { if (state.view !== "map") return; try { show(await api("/api/route_editor?scope=map")); } catch (e) { /* keep */ } }, 5000);
}

// ---- Live view: the voice box. Typed text reaches the voice assistant as if Whisper had heard it ----
// POST /api/voice/text -> /voice/text_in (rd_voice), wake phrase and all. The node reports on /voice/heard,
// /voice/command and /voice/reply; the manager mirrors them (with server-side timestamps) in /api/voice, which
// is polled for a while after each send so only what came back AFTER the send is shown.
var voiceEcho = { timer: null, until: 0, t0: {} };
function voiceEchoRender(v) {
  const e = $("#voice-echo"), fresh = (k) => v[k] && (v[k + "_t"] || 0) > (voiceEcho.t0[k] || 0);
  const parts = [];
  if (fresh("command")) parts.push(`heard: ${v.command}`); else if (fresh("heard")) parts.push(`heard: ${v.heard}`);
  if (fresh("reply")) parts.push(`reply: ${v.reply}`);
  else if (v.state && v.state !== "idle") parts.push(v.state);
  e.textContent = parts.join(" · ");
  e.className = "mono " + (fresh("reply") ? "ok" : "muted");
}
async function voiceEchoPoll() {
  if (Date.now() > voiceEcho.until) { clearInterval(voiceEcho.timer); voiceEcho.timer = null; return; }
  try { voiceEchoRender(await api("/api/voice")); } catch (e) { /* keep the last echo */ }
}
// ---- the robot's health: one indicator in the header (green, amber, red) and the checklist behind it, in plain words
// with the way to fix each thing beside it and the raw message one click further (/api/health, rd_manager/health.py).
// A locked base used to be a bar with the raw error across every view; the bar is kept for the one state that has to
// stay loud, the arm guard overridden.
const health = { data: null, sig: "", open: false };
const HEALTH_DO = {
  stow: async () => { const r = await post("/api/arm/stow", {}); r.success ? ok(`arm: ${r.message}`) : err(`the arm was not stowed: ${r.message}`); },
  override: async () => {
    if (!confirm("Drive with the arm outside the footprint for ten minutes?\nThe planner does not know the arm is there: it can hit a wall.")) return;
    const r = await post("/api/arm/drive_override", { on: true }); r.success ? ok(r.message) : err(r.message);
  },
  end_override: async () => { const r = await post("/api/arm/drive_override", { on: false }); r.success ? ok(r.message) : err(r.message); },
};
function healthOpenView(target) {                 // "backdoor#arm": the view, and the section of its page
  const [view, section] = target.split("#");
  if (view === "backdoor" && section) {
    const fr = $("#backdoor-frame");
    if (fr.getAttribute("src")) { try { fr.contentWindow.location.hash = "#" + section; } catch (e) { fr.src = "/backdoor/#" + section; } } else fr.src = "/backdoor/#" + section;
  }
  showView(view);
}
async function healthAct(act, btn) {
  btn.disabled = true;
  try {
    if (act.do.startsWith("open:")) { healthToggle(false); healthOpenView(act.do.slice(5)); }
    else if (HEALTH_DO[act.do]) await HEALTH_DO[act.do]();
  } catch (e) { err(e); }
  btn.disabled = false; pollHealth();
}
function healthRender(h) {
  health.data = h;
  const chip = $("#hdr-health");
  chip.hidden = false; chip.className = "health-chip " + h.level;
  $("#hdr-health-text").textContent = h.headline;
  // the bar: only while the arm guard is overridden
  const g = h.guard || {}, over = (g.override_s || 0) > 0, bar = $("#arm-guard-bar");
  bar.hidden = !(g.running && over);
  if (!bar.hidden) $("#arm-guard-text").textContent = `Arm guard overridden: the base can drive with the arm outside its footprint for ${Math.floor(g.override_s / 60)}:${String(g.override_s % 60).padStart(2, "0")} more. The planner does not know the arm is there.`;
  if (!health.open) return;
  const pop = $("#health-pop"), opened = new Set([...pop.querySelectorAll("details[open]")].map((d) => d.dataset.key));
  const sig = JSON.stringify(h.items);
  if (sig === health.sig) return;                  // nothing changed: an open detail and the focus stay as they are
  health.sig = sig;
  pop.replaceChildren(...(h.items.length ? h.items : [{ key: "none", name: "Robot", level: "off", text: "This console has no robot connected (no ROS).", detail: "", actions: [] }]).map((it) => {
    const row = el("div", { class: "row " + it.level }, el("span", { class: "dot", title: { ok: "healthy", warn: "needs attention", bad: "fault", off: "off or not in use" }[it.level] }),
      el("span", { class: "name" }, it.name), el("span", { class: "text" }, it.text));
    if (it.actions.length) row.append(el("div", { class: "more" }, ...it.actions.map((a) => el("button", { class: "btn", onclick: (ev) => healthAct(a, ev.currentTarget) }, a.label))));
    if (it.detail) { const d = el("details", { "data-key": it.key }, el("summary", {}, "Raw message"), el("pre", {}, it.detail)); d.open = opened.has(it.key); row.append(d); }
    return row;
  }));
}
function healthToggle(on) {
  const pop = $("#health-pop"), chip = $("#hdr-health");
  health.open = on == null ? !health.open : on;
  pop.hidden = !health.open; chip.setAttribute("aria-expanded", String(health.open));
  if (!health.open) return;
  const r = chip.getBoundingClientRect();
  pop.style.top = Math.round(r.bottom + 8) + "px";
  pop.style.left = Math.max(12, Math.min(Math.round(r.left), window.innerWidth - Math.min(520, window.innerWidth - 24) - 12)) + "px";
  health.sig = ""; if (health.data) healthRender(health.data);
}
async function pollHealth() {
  if (document.hidden) return;
  let h;
  try { const r = await fetch("/api/health"); if (!r.ok) throw new Error("HTTP " + r.status); h = await r.json(); }
  catch (e) { h = { level: "bad", headline: "Console not answering", items: [{ key: "console", name: "Console", level: "bad", text: "The robot's console does not answer: the robot is off, or this computer is off its network.", detail: String(e), actions: [] }], guard: {} }; }
  healthRender(h);
}
$("#hdr-health").addEventListener("click", (ev) => { ev.stopPropagation(); healthToggle(); });
document.addEventListener("click", (ev) => { if (health.open && !$("#health-pop").contains(ev.target)) healthToggle(false); });
document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && health.open) healthToggle(false); });
$("#arm-guard-override").addEventListener("click", async () => { try { await HEALTH_DO.end_override(); } catch (e) { err(e); } pollHealth(); });
setInterval(pollHealth, 3000); pollHealth();

// ---- the way in to the Backdoor (the dev tools page): a click on the "Robot Disco V5" title
document.querySelector(".brand").addEventListener("click", () => showView("backdoor"));

// ---- music: what is playing and pause / next / previous, beside the say box
function showMusic(m) {
  const on = !!(m && m.available && m.state !== "stopped");
  const text = on ? [m.artist, m.title].filter(Boolean).join(" — ") + (m.state === "paused" ? "  (paused)" : "") : (m && m.state === "starting" ? "starting the music…" : "");
  const box = $("#music-now");
  box.hidden = !text;                       // nothing playing: no words at all, only the buttons (Bryan, 2026-12-06)
  if (box.dataset.text !== text) {          // only when the song changes: rewriting it every poll would restart the scroll
    box.dataset.text = text; box.title = text;
    const run = el("span", { class: "music-run" }, text);
    box.replaceChildren(run);
    // too long for the box: it slides to its end and back, at a steady reading pace
    const over = run.scrollWidth - box.clientWidth;
    if (over > 4) { run.style.setProperty("--over", `-${over}px`); run.style.animationDuration = `${Math.max(6, over / 18 + 5)}s`; run.classList.add("scroll"); }
  }
  $("#music-toggle").textContent = m && m.state === "playing" ? "⏸" : "▶";
  for (const id of ["#music-prev", "#music-next"]) $(id).disabled = !on;     // play is always live: with nothing loaded it starts the music
}
let musicHold = 0;          // until then "starting the music…" stays up while the player still says it is stopped
async function pollMusic() {
  if (document.hidden || !$("#music-box").offsetParent) return;
  try {
    const m = await (await fetch("/api/music")).json();
    if (Date.now() < musicHold && m.state === "stopped") return;
    musicHold = 0; showMusic(m);
  } catch (e) { showMusic(null); }
}
for (const [id, action] of [["#music-prev", "previous"], ["#music-toggle", "toggle"], ["#music-next", "next"]])
  $(id).addEventListener("click", async () => {
    try {
      const r = await fetch("/api/music/" + action, { method: "POST" }), d = await r.json().catch(() => ({}));
      if (!r.ok) return err(d.detail || `music: ${r.status}`);
      showMusic(d);
      if (d.state === "starting") musicHold = Date.now() + 12000;      // the player takes some seconds to come up
    } catch (e) { /* the next poll shows it */ }
  });
setInterval(pollMusic, 3000); pollMusic();

$("#voice-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const input = $("#voice-text"), btn = $("#voice-send"), text = input.value.trim();
  if (!text) return;
  btn.disabled = true;
  try {
    let v0 = {};
    try { v0 = await api("/api/voice"); } catch (e) { /* no ROS: the POST below says so */ }
    voiceEcho.t0 = { heard: v0.heard_t || 0, command: v0.command_t || 0, reply: v0.reply_t || 0 };
    const r = await post("/api/voice/text", { text });
    input.value = "";
    if (r.listeners) ok(`sent to the voice assistant: “${text}”`);
    else err("sent, but nothing is listening on /voice/text_in: is the voice assistant running? (Services tab)");
    $("#voice-echo").textContent = `sent: ${text}`; $("#voice-echo").className = "mono muted";
    voiceEcho.until = Date.now() + 25000;
    if (!voiceEcho.timer) voiceEcho.timer = setInterval(voiceEchoPoll, 1000);
  } catch (e) { err(e); }
  finally { btn.disabled = false; input.focus(); }
});

// ---- Live view: collapsible activity log (what the robot's units are doing / waiting for) ----
// /api/activity merges the supervisor log tails of the nav, collision monitor, localization, route, voice, face,
// eval and inference units, noise removed. Fetched only while the pane is open and the Live tab is up.
var actlog = { open: false, timer: null, data: null, units: new Set(), allUnits: [], busy: false, openInc: new Set() };
try { actlog.open = localStorage.getItem("actlog.open") === "1"; } catch (e) { /* storage blocked */ }
const alTime = (t) => { if (!t) return "        "; const d = new Date(t * 1000); return d.toTimeString().slice(0, 8); };
function actlogRender() {
  const body = $("#actlog-body"), d = actlog.data;
  if (!d) return;
  const sum = $("#actlog-summary");
  if (!d.reachable) { sum.textContent = "○ supervisor not reachable (robot off?)"; sum.className = "mono muted"; body.replaceChildren(); return; }
  const down = d.units.filter((u) => ["FATAL", "BACKOFF", "EXITED"].includes(u.state));
  const run = d.units.filter((u) => u.state === "RUNNING").length;
  sum.textContent = `● ${run} units running` + (down.length ? ` · down: ${down.map((u) => u.unit).join(", ")}` : "");
  sum.className = "mono " + (down.length ? "warn" : "ok");
  const chips = $("#actlog-units");
  if (chips.dataset.sig !== d.units.map((u) => u.unit + u.state).join()) {
    chips.dataset.sig = d.units.map((u) => u.unit + u.state).join();
    chips.replaceChildren(...d.units.map((u) => el("span", {
      class: "chip" + (actlog.units.has(u.unit) ? " on" : "") + (u.state === "RUNNING" ? "" : " down"),
      title: `${u.name}: ${u.state.toLowerCase()} — click to ${actlog.units.has(u.unit) ? "hide" : "show"} its lines`,
      onclick: () => { actlog.units.has(u.unit) ? actlog.units.delete(u.unit) : actlog.units.add(u.unit); chips.dataset.sig = ""; actlogRender(); },
    }, u.unit)));
  }
  const rank = { INFO: 0, WARN: 1, ERROR: 2, FATAL: 2 }, min = rank[$("#actlog-level").value] || 0;
  const waitOnly = $("#actlog-wait").checked;
  const rows = d.lines.filter((r) => actlog.units.has(r.unit) && (rank[r.level] || 0) >= min && (!waitOnly || r.wait || r.level !== "INFO"));
  const atEnd = body.scrollHeight - body.scrollTop - body.clientHeight < 30;
  body.replaceChildren(...rows.map((r) => {
    const raw = (r.node && r.node !== r.unit ? `[${r.node}] ` : "") + r.msg;
    if (!r.incident) return el("div", { class: `al-row ${r.level}${r.wait ? " wait" : ""}` },
      el("span", { class: "al-t" }, alTime(r.t)), el("span", { class: "al-u" }, r.unit), el("span", { class: "al-m" }, raw),
      r.count > 1 ? el("span", { class: "al-x" }, `×${r.count}`) : null);
    // one problem that keeps repeating: one row, since when and how often, what to do about it, the last raw line under it
    const key = r.unit + "|" + (r.title || r.msg.replace(/\d+(\.\d+)?/g, "N")), open = actlog.openInc.has(key);
    return el("div", { class: `al-row incident ${r.level} wait` },
      el("span", { class: "al-t" }, alTime(r.t)), el("span", { class: "al-u" }, r.unit),
      el("span", { class: "al-m" },
        el("span", { class: "al-inc", title: "show / hide the last raw line", onclick: () => { open ? actlog.openInc.delete(key) : actlog.openInc.add(key); actlogRender(); } },
          (open ? "▾ " : "▸ ") + (r.title || raw)),
        el("span", { class: "al-since" }, ` since ${alTime(r.since)} · ${r.count} times`),
        ...(r.actions || []).map((a) => el("button", { class: "btn tiny", onclick: () => healthOpenView(a.do.slice(5)) }, a.label)),
        open ? el("div", { class: "al-raw" }, "last: " + raw) : null));
  }));
  if ($("#actlog-follow").checked && (atEnd || body.dataset.fresh !== "1")) body.scrollTop = body.scrollHeight;
  body.dataset.fresh = "1";
}
async function actlogRefresh() {
  if (state.view !== "map" || document.visibilityState !== "visible" || actlog.busy) return;
  actlog.busy = true;
  try {
    // collapsed, the bar still says how many units run and which are down: a few lines, less often
    actlog.data = await api("/api/activity?lines=" + (actlog.open ? 400 : 10));
    if (!actlog.allUnits.length && actlog.data.units) {      // first fetch: every unit's lines shown
      actlog.allUnits = actlog.data.units.map((u) => u.unit);
      actlog.units = new Set(actlog.allUnits);
    }
    actlogRender();
  } catch (e) { $("#actlog-summary").textContent = "○ " + e.message; $("#actlog-summary").className = "mono muted"; }
  finally { actlog.busy = false; }
}
function actlogApply() {
  $("#actlog").classList.toggle("collapsed", !actlog.open);
  $("#actlog-toggle").textContent = actlog.open ? "▾" : "▸";
  $("#actlog-body").hidden = !actlog.open;
  $("#actlog-ctl").hidden = !actlog.open;
  clearInterval(actlog.timer);
  actlog.timer = setInterval(actlogRefresh, actlog.open ? 3000 : 10000);
  actlogRefresh();
}
$("#actlog-toggle").addEventListener("click", () => {
  actlog.open = !actlog.open;
  try { localStorage.setItem("actlog.open", actlog.open ? "1" : "0"); } catch (e) { /* storage blocked */ }
  actlogApply();
});
["#actlog-level", "#actlog-wait", "#actlog-follow"].forEach((s) => $(s).addEventListener("change", actlogRender));
actlogApply();

// the Map tab's live / sim switch: which route editor the Map tab embeds (its 3D button stays inside it)
document.querySelectorAll('input[name="map-source"]').forEach((r) => r.addEventListener("change", async () => {
  if (!r.checked) return;
  const s = $("#map-status");
  if (r.value === "sim") { s.textContent = "● starting the simulator on the manager's host…"; s.className = "mono muted"; }
  let d; try { d = await api("/api/map_source", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: r.value }) }); } catch (e) { return err(e); }
  if (d.start && d.start.error) err(new Error(d.start.error));
  { const fr = $("#map-frame"); fr.removeAttribute("src"); delete fr.dataset.src; fr.hidden = true; }
  if (state.view === "map") loadMapView();
}));

// ---- Maps view: the robot's nav maps (rd_ws/src/robot_disco/maps, kept by the route editor) ----
// list · activate (localization + navigation restart on it) · new map / re-map with slam_toolbox ·
// a drawing editor over the map image · delete. Routes, landmarks and tasks are tagged with the map
// they were made on; the editor serves the active map and tags new ones with it.
var mapsTimer = null, mapsData = null;   // var: showView() may run for #maps before this block is reached (TDZ)
const fmtMapSize = (m) => m.metres ? `${m.metres[0]} × ${m.metres[1]} m` : "?";
const fmtMB = (b) => b >= 1e6 ? (b / 1e6).toFixed(1) + " MB" : Math.round(b / 1e3) + " kB";
// one pill per unit, coloured by its state as everywhere in the console: running green, stopped grey, in between
// amber, failed red. (They used to be coloured by "is this right for mapping", so "navigation: running" was amber
// on an ordinary day, the same as "SLAM: stopped".) What mapping needs is in the pill's hover text.
const UNIT_STATE_CLASS = { RUNNING: " ok", STOPPED: "", STARTING: " warn", STOPPING: " warn", BACKOFF: " warn", FATAL: " bad", EXITED: " bad", UNKNOWN: " warn" };
function mapsUnitBadge(units, key, label, runningIsGood) {
  const st = units[key] || "—";
  return el("span", { class: "tag" + (UNIT_STATE_CLASS[st] || ""), title: `${key} · ` + (runningIsGood ? "runs while a map is being made" : "runs while the robot uses a map; stopped while one is being made") },
    `${label}: ${st.toLowerCase()}`);
}
function mapCard(m, d) {
  const busy = d.mapping || (d.job && d.job.running);
  const act = m.active;
  return el("div", { class: "card map-card" + (act ? " active" : "") + (m.error ? " warn" : "") },
    el("div", { class: "card-top" },
      el("span", { class: "card-name" }, m.name),
      act ? el("span", { class: "tag ok", title: "the map the robot runs: new routes and landmarks are tagged with it" }, "active") : null,
      m.posegraph ? el("span", { class: "tag", title: "made with SLAM: its posegraph is kept, so it can be continued (Edit via SLAM)" }, "SLAM") : null),
    m.error ? el("div", { class: "muted" }, m.error)
      : el("a", { href: `/api/maps/${m.name}.png?t=${Math.round(m.mtime || 0)}`, target: "_blank", title: "open the map image full size" },
          imgOr(el("img", { class: "map-thumb", src: `/api/maps/${m.name}.png?t=${Math.round(m.mtime || 0)}`, alt: "" }), "map-thumb lm-none muted", "the map's picture did not load")),
    el("div", { class: "card-meta" },
      el("span", {}, el("b", {}, fmtMapSize(m)), ` · ${m.width || "?"} × ${m.height || "?"} cells @ ${m.resolution} m`),
      el("span", {}, `origin ${m.origin ? m.origin.map((v) => v.toFixed(2)).join(", ") : "?"}`),
      el("span", {}, `${m.image || ""} · ${fmtMB(m.bytes || 0)}`),
      el("span", {}, m.mtime ? new Date(m.mtime * 1000).toLocaleString() : "")),
    el("div", { class: "card-foot" },
      el("button", { class: "btn primary", disabled: act || busy || !!m.error, title: act ? "already the robot's map" : "make this the robot's map (localization + navigation restart on it)", onclick: () => mapActivate(m) }, act ? "Active" : "Activate"),
      el("button", { class: "btn", disabled: busy || !!m.error, title: "draw on the map: walls, free space, unknown", onclick: () => mapEdit(m) }, "✎ Edit"),
      el("button", { class: "btn", disabled: busy || !m.posegraph, title: m.posegraph ? "continue mapping this map with slam_toolbox (drive around, then save)" : "no posegraph: only maps made with SLAM here can be continued", onclick: () => mapSlamStart("continue", m.name) }, "Edit via SLAM"),
      el("span", { class: "muted lm-when" }, ""),
      moreMenu([{ label: "Delete map…", danger: true, disabled: act || busy, title: act ? "activate another map first" : "delete the map files", run: () => mapDelete(m) }])));
}
function mapsRender(d) {
  mapsData = d;
  const units = d.units || {};
  const st = $("#maps-status");
  st.replaceChildren(el("span", {}, `● active: ${d.active || "?"} · ${(d.maps || []).length} maps`), " ",
    ...(d.source === "sim" ? [el("span", { class: "tag warn" }, "sim")] : [mapsUnitBadge(units, "rd_slam", "SLAM", true), " ", mapsUnitBadge(units, "rd_nav", "localization", false), " ", mapsUnitBadge(units, "rd_nav", "navigation", false)]));
  st.className = "mono ok";
  $("#btn-maps-new").disabled = !!d.mapping || (d.job && d.job.running);
  // "seed from pose": what Edit via SLAM would resume at. Only meaningful for the ACTIVE map — a pose
  // from AMCL is in that map's frame and says nothing about where the robot is in any other map.
  const seedBox = $("#maps-seed"), seedLbl = $("#maps-seed-label"), seedTxt = $("#maps-seed-pose");
  const p = d.pose;
  seedTxt.textContent = p ? `${p.x.toFixed(2)}, ${p.y.toFixed(2)} @ ${(p.yaw * 180 / Math.PI).toFixed(0)}°` : "no pose";
  seedLbl.classList.toggle("off", !p);
  seedBox.disabled = !p;
  seedLbl.title = p
    ? `Edit via SLAM on the ACTIVE map resumes at ${p.x.toFixed(2)}, ${p.y.toFixed(2)} @ ${(p.yaw * 180 / Math.PI).toFixed(0)}° instead of the posegraph's dock. Any other map resumes at its dock whatever this says.`
    : "no live map->base_footprint: localization is not running or has no fix, so SLAM can only resume at the map's dock";
  const slam = $("#maps-slam"), req = (d.slam && d.slam.request) || {};
  if (d.mapping) {
    slam.hidden = false;
    const name = req.name || "";
    slam.replaceChildren(
      el("span", {}, el("b", {}, req.mode === "continue" ? `Re-mapping ${name}` : `Mapping a new map: ${name}`), " — drive the robot around (gamepad or VLA Teleop); the Live tab shows the map grow. Save when it looks right, then Stop and Activate it."),
      el("span", { class: "muted" }, units.rd_slam ? `slam unit: ${units.rd_slam.toLowerCase()}` : ""),
      d.slam && d.slam.last_save ? el("span", { class: "tag ok" }, `saved ${d.slam.last_save.name} at ${new Date(d.slam.last_save.t * 1000).toLocaleTimeString()}`) : null,
      el("input", { id: "maps-savename", class: "robot-url", value: name, placeholder: "save as", maxlength: 40 }),
      el("button", { class: "btn primary", onclick: mapSlamSave }, "Save"),
      el("button", { class: "btn danger", onclick: mapSlamStop }, "Stop mapping"));
  } else { slam.hidden = true; slam.replaceChildren(); }
  const list = $("#maps-list");
  list.replaceChildren(...(d.maps || []).map((m) => mapCard(m, d)));
  if (d.job && (d.job.running || (d.job.log || []).length)) list.append(el("div", { class: "maps-job" + (d.job.running ? " on" : "") }, (d.job.running ? "switching map: " : "last switch: ") + (d.job.log || []).join(" · ")));
}
async function mapsRefresh() {
  let d; try { d = await api("/api/maps"); } catch (e) { $("#maps-status").textContent = "○ " + e.message; $("#maps-status").className = "mono muted"; $("#maps-list").replaceChildren(); $("#btn-maps-new").disabled = true; return; }
  mapsRender(d);
}
function loadMapsView() {
  mapsRefresh();
  clearInterval(mapsTimer);
  mapsTimer = setInterval(() => { if (state.view === "maps" && !document.querySelector(".mapedit-back")) mapsRefresh(); }, 4000);
}
$("#btn-maps-refresh").onclick = mapsRefresh;
$("#btn-maps-new").onclick = () => {
  const name = $("#maps-newname").value.trim();
  if (!name) return err("give the new map a name first");
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(name)) return err("map names: letters, digits, _ and - only");
  if (mapsData && (mapsData.maps || []).some((m) => m.name === name)) return err(`a map named ${name} exists`);
  mapSlamStart("new", name);
};
$("#maps-newname").addEventListener("keydown", (e) => { if (e.key === "Enter") $("#btn-maps-new").click(); });
async function mapSlamStart(mode, name) {
  const what = mode === "continue" ? `Re-map ${name} with SLAM?` : `Start a new map named ${name}?`;
  const seed = $("#maps-seed").checked && !$("#maps-seed").disabled;
  let where = "";
  if (mode === "continue") {
    const p = mapsData && mapsData.pose, active = mapsData && mapsData.active === name;
    where = seed && p && active
      ? `\n\nMapping resumes at the robot's pose: ${p.x.toFixed(2)}, ${p.y.toFixed(2)} @ ${(p.yaw * 180 / Math.PI).toFixed(0)}°.`
      : `\n\nMapping resumes at the map's DOCK (where the original run started), because ${!seed ? "\u201cseed from pose\u201d is off" : !active ? name + " is not the active map" : "there is no live pose"}. Park the robot there first, or the new scans will merge in at an offset.`;
  }
  if (!confirm(`${what}${where}\n\nLocalization stops and slam_toolbox starts; the robot will not navigate until a map is activated again. Drive it around by hand, then Save and Stop.`)) return;
  try {
    const d = await post("/api/maps/slam/start", { mode, name, seed_pose: seed });
    const s = d.seed || {};
    const how = s.seeded ? `from ${s.pose.map((v, i) => i === 2 ? (v * 180 / Math.PI).toFixed(0) + "\u00b0" : v.toFixed(2)).join(", ")}` : mode === "continue" ? `from the dock (${s.why})` : "";
    ok(`SLAM started (${mode}) ${how}: ${(d.units || []).join(", ") || "editor only"}`);
    $("#maps-newname").value = "";
  } catch (e) { return err(e); }
  mapsRefresh();
}
async function mapSlamSave() {
  const name = ($("#maps-savename") || {}).value?.trim();
  if (!name) return err("give the map a name");
  toast("saving the map through slam_toolbox…");
  try { const d = await post("/api/maps/slam/save", { name }); ok(`saved ${name}: map ${d.saved && d.saved.save_map === 0 ? "ok" : d.saved && d.saved.save_map}, posegraph ${d.saved && d.saved.serialize === 0 ? "ok" : d.saved && d.saved.serialize}`); }
  catch (e) { return err(e); }
  mapsRefresh();
}
async function mapSlamStop() {
  if (!confirm("Stop mapping? Anything not saved is lost. The file map comes back; activate the saved map to run on it.")) return;
  try { await post("/api/maps/slam/stop", {}); ok("SLAM stopped"); } catch (e) { return err(e); }
  mapsRefresh();
}
async function mapActivate(m) {
  if (!confirm(`Activate ${m.name}?\n\nLocalization and navigation restart on it (the robot stops what it is doing); set the initial pose afterwards. New routes and landmarks will be tagged with it.`)) return;
  try { await post(`/api/maps/${m.name}/activate`, { restart: true }); ok(`${m.name} activated — restarting localization and navigation`); } catch (e) { return err(e); }
  mapsRefresh();
}
async function mapDelete(m) {
  if (!confirm(`Delete map ${m.name} and its files? Routes and landmarks made on it stay, tagged with its name.\nThis cannot be undone.`)) return;
  try { const d = await api(`/api/maps/${m.name}`, { method: "DELETE" }); ok(`deleted ${(d.deleted || []).join(", ")}`); } catch (e) { return err(e); }
  mapsRefresh();
}

// ---- the drawing editor: paint on the map image (black = wall, white = free, grey = unknown) ----
function mapEdit(m) {
  const back = el("div", { class: "mapedit-back" });
  const view = el("div", { class: "mapedit-view" });
  const canvas = el("canvas"); view.append(canvas);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const tools = { wall: "#000000", free: "#ffffff", unknown: "#cdcdcd" };
  let tool = "wall", shape = "brush", size = 3, scale = 1, tx = 0, ty = 0, drawing = null, undo = [], redo = [];
  const stat = el("span", { class: "mono muted" }, "");
  const sizeIn = el("input", { type: "range", min: 1, max: 40, value: size, title: "brush size (cells)" });
  const saveAs = el("input", { type: "text", placeholder: "save as (new name)", maxlength: 40, title: "leave empty to overwrite " + m.name });
  const toolBtn = (key, label, title) => el("button", { class: "btn" + (tool === key ? " on" : ""), "data-tool": key, title, onclick: (e) => { tool = key; bar.querySelectorAll("[data-tool]").forEach((b) => b.classList.toggle("on", b.dataset.tool === key)); view.classList.toggle("pan", key === "pan"); } }, label);
  const shapeBtn = (key, label, title) => el("button", { class: "btn" + (shape === key ? " on" : ""), "data-shape": key, title, onclick: () => { shape = key; bar.querySelectorAll("[data-shape]").forEach((b) => b.classList.toggle("on", b.dataset.shape === key)); } }, label);
  const bar = el("div", { class: "mapedit-bar" },
    el("b", {}, `Edit map ${m.name}`), el("span", { class: "muted" }, `${m.width} × ${m.height} cells @ ${m.resolution} m`),
    toolBtn("wall", "■ wall", "paint occupied (black)"), toolBtn("free", "□ free", "paint free space (white)"), toolBtn("unknown", "▒ unknown", "paint unknown (grey)"), toolBtn("pan", "✥ pan", "drag to pan (wheel zooms anywhere)"),
    el("span", { class: "muted" }, "|"), shapeBtn("brush", "brush", "freehand"), shapeBtn("line", "line", "drag a straight line"), shapeBtn("rect", "rect", "drag a filled rectangle"),
    el("label", {}, "size", sizeIn),
    el("button", { class: "btn", title: "undo (Ctrl/⌘+Z)", onclick: () => doUndo() }, "↶ undo"), el("button", { class: "btn", title: "redo", onclick: () => doRedo() }, "↷ redo"),
    el("button", { class: "btn", title: "fit the map in the window", onclick: () => fit() }, "fit"),
    stat, el("span", { style: "flex:1" }),
    saveAs, el("button", { class: "btn primary", onclick: () => save() }, "Save"), el("button", { class: "btn", onclick: () => close() }, "Close"));
  back.append(bar, view); document.body.append(back);
  sizeIn.oninput = () => { size = parseInt(sizeIn.value, 10) || 1; };
  const img = new Image();
  img.onload = () => { canvas.width = img.naturalWidth; canvas.height = img.naturalHeight; ctx.drawImage(img, 0, 0); fit(); snapshot(); undo.length = 0; };
  img.onerror = () => err("could not load the map image");
  img.src = `/api/maps/${m.name}.png?t=${Date.now()}`;
  const apply = () => { canvas.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`; stat.textContent = `${Math.round(scale * 100)}%`; };
  function fit() { const r = view.getBoundingClientRect(); scale = Math.min(r.width / canvas.width, r.height / canvas.height) * 0.96; tx = (r.width - canvas.width * scale) / 2; ty = (r.height - canvas.height * scale) / 2; apply(); }
  function snapshot() { undo.push(ctx.getImageData(0, 0, canvas.width, canvas.height)); if (undo.length > 25) undo.shift(); redo.length = 0; }
  function doUndo() { if (undo.length < 2) return; redo.push(undo.pop()); ctx.putImageData(undo[undo.length - 1], 0, 0); }
  function doRedo() { if (!redo.length) return; const d = redo.pop(); undo.push(d); ctx.putImageData(d, 0, 0); }
  const toCell = (e) => { const r = view.getBoundingClientRect(); return [(e.clientX - r.left - tx) / scale, (e.clientY - r.top - ty) / scale]; };
  const dot = (x, y) => { ctx.fillStyle = tools[tool]; const h = size / 2; ctx.fillRect(Math.round(x - h), Math.round(y - h), size, size); };
  const line = (x0, y0, x1, y1) => { const n = Math.ceil(Math.hypot(x1 - x0, y1 - y0)) + 1; for (let i = 0; i <= n; i++) dot(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n); };
  view.addEventListener("wheel", (e) => { e.preventDefault(); const r = view.getBoundingClientRect(); const mx = e.clientX - r.left, my = e.clientY - r.top; const f = e.deltaY < 0 ? 1.15 : 1 / 1.15; const ns = Math.min(40, Math.max(0.05, scale * f)); tx = mx - (mx - tx) * ns / scale; ty = my - (my - ty) * ns / scale; scale = ns; apply(); }, { passive: false });
  view.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.button !== 1) return;
    view.setPointerCapture(e.pointerId);
    if (tool === "pan" || e.button === 1 || e.shiftKey) { drawing = { pan: true, x: e.clientX, y: e.clientY, tx, ty }; return; }
    const [x, y] = toCell(e); drawing = { x0: x, y0: y, x, y, base: ctx.getImageData(0, 0, canvas.width, canvas.height) };
    if (shape === "brush") dot(x, y);
  });
  view.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    if (drawing.pan) { tx = drawing.tx + (e.clientX - drawing.x); ty = drawing.ty + (e.clientY - drawing.y); apply(); return; }
    const [x, y] = toCell(e);
    if (shape === "brush") { line(drawing.x, drawing.y, x, y); drawing.x = x; drawing.y = y; return; }
    ctx.putImageData(drawing.base, 0, 0);
    if (shape === "line") line(drawing.x0, drawing.y0, x, y);
    else { ctx.fillStyle = tools[tool]; ctx.fillRect(Math.round(Math.min(drawing.x0, x)), Math.round(Math.min(drawing.y0, y)), Math.round(Math.abs(x - drawing.x0)) + 1, Math.round(Math.abs(y - drawing.y0)) + 1); }
  });
  const end = () => { if (drawing && !drawing.pan) snapshot(); drawing = null; };
  view.addEventListener("pointerup", end); view.addEventListener("pointercancel", end);
  const keys = (e) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? doRedo() : doUndo(); } if (e.key === "Escape") close(); };
  window.addEventListener("keydown", keys);
  function close() { if (undo.length > 1 && !confirm("Close without saving?")) return; window.removeEventListener("keydown", keys); back.remove(); }
  async function save() {
    const name = saveAs.value.trim();
    if (name && !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(name)) return err("map names: letters, digits, _ and - only");
    if (!name && !confirm(`Overwrite ${m.name}'s image? (routes and landmarks keep their coordinates; nav uses it after the next activation / restart)`)) return;
    toast("saving…");
    try { const d = await post(`/api/maps/${m.name}/draw`, { png: canvas.toDataURL("image/png"), save_as: name || null }); ok(`saved ${d.map.name}`); undo.length = 1; }
    catch (e) { return err(e); }
    window.removeEventListener("keydown", keys); back.remove(); mapsRefresh();
  }
}

// ---- Services view: supervisor's units on the robot PC, native (XML-RPC through the manager) ----
let servicesTimer = null;
const svcOpenLogs = {};                      // name -> "stdout" | "stderr" (log rows kept open across refreshes)
function svcUptime(s) { if (s == null) return ""; const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60); return h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`; }
async function svcAction(name, action) {
  try { await post(`/api/services/${encodeURIComponent(name)}`, { action }); toast(`${action}: ${name}`, "ok"); }
  catch (e) { err(e); }
  renderServices();
}
async function svcLog(name, stream, pre) {
  pre.textContent = "loading…";
  try { const d = await api(`/api/services/${encodeURIComponent(name)}/log?stream=${stream}&lines=120`); pre.textContent = d.lines.join("\n") || "(empty)"; pre.scrollTop = pre.scrollHeight; }
  catch (e) { pre.textContent = String(e); }
}
async function renderServices() {
  let d; try { d = await api("/api/services"); } catch (e) { return err(e); }
  const s = $("#services-status");
  $("#services-open").href = d.url.replace(/\/RPC2$/, "/");
  const job = $("#services-job");
  if (d.job && (d.job.running || (d.job.log || []).length)) { job.hidden = false; job.textContent = (d.job.running ? "restarting base stack: " : "last base restart: ") + (d.job.log || []).join(" · "); job.classList.toggle("on", d.job.running); }
  else job.hidden = true;
  $("#btn-restart-base").disabled = !d.reachable || !!(d.job && d.job.running);
  if (!d.reachable) { s.textContent = "○ supervisor not reachable (robot off?)"; s.className = "mono muted"; $("#services-wrap").replaceChildren(el("div", { class: "muted", style: "padding: 14px" }, d.error || "")); return; }
  const n = d.services.length, run = d.services.filter((x) => x.state === "RUNNING").length;
  s.textContent = `● ${run} of ${n} running`; s.className = "mono ok";
  const tbody = el("tbody");
  for (const x of d.services) {
    const st = x.state.toLowerCase();
    const can = { start: x.state !== "RUNNING" && x.state !== "STARTING", stop: x.state === "RUNNING" || x.state === "STARTING", restart: true };
    const logBtn = el("button", { class: "btn", title: "tail of the unit's log" }, svcOpenLogs[x.name] ? "hide log" : "log");
    const row = el("tr", { class: "svc-row" },
      el("td", { class: "name" }, x.name),
      el("td", {}, el("span", { class: `badge-status ${st}` }, x.state)),
      el("td", { class: "mono muted" }, x.pid ? `pid ${x.pid} · ${svcUptime(x.uptime_s)}` : (x.description || "")),
      el("td", { class: "acts" },
        el("button", { class: "btn", disabled: !can.start, onclick: () => svcAction(x.name, "start") }, "start"),
        el("button", { class: "btn", disabled: !can.stop, onclick: () => svcAction(x.name, "stop") }, "stop"),
        el("button", { class: "btn", disabled: !can.restart, onclick: () => svcAction(x.name, "restart") }, "restart"),
        logBtn));
    tbody.appendChild(row);
    if (svcOpenLogs[x.name]) {
      const pre = el("pre", { class: "svc-log" });
      const bar = el("div", { class: "svc-logbar" },
        ...["stdout", "stderr"].map((sname) => el("button", { class: "btn" + (svcOpenLogs[x.name] === sname ? " active" : ""), onclick: () => { svcOpenLogs[x.name] = sname; svcLog(x.name, sname, pre); renderServices(); } }, sname)),
        el("button", { class: "btn", onclick: () => svcLog(x.name, svcOpenLogs[x.name], pre) }, "↻"),
        el("span", { class: "muted" }, x[svcOpenLogs[x.name]] || ""));
      tbody.appendChild(el("tr", { class: "svc-log" }, el("td", { colspan: 4 }, bar, pre)));
      svcLog(x.name, svcOpenLogs[x.name], pre);
    }
    logBtn.onclick = () => { if (svcOpenLogs[x.name]) delete svcOpenLogs[x.name]; else svcOpenLogs[x.name] = "stdout"; renderServices(); };
  }
  const table = el("table", { class: "svc" }, el("thead", {}, el("tr", {}, el("th", {}, "unit"), el("th", {}, "state"), el("th", {}, "pid · uptime"), el("th", {}, ""))), tbody);
  $("#services-wrap").replaceChildren(table);
}
async function loadServicesView() {
  await renderServices();
  clearInterval(servicesTimer);
  servicesTimer = setInterval(() => { if (state.view === "services" && !Object.keys(svcOpenLogs).length) renderServices(); }, 4000);
}
$("#btn-services-refresh").onclick = renderServices;
$("#btn-restart-base").onclick = async () => { if (!confirm("Restart robot_disco, then localization, navigation, the collision monitor and the route editor, in order (about 45 s)? The robot must be stationary.")) return; try { await post("/api/services/restart_base", {}); } catch (e) { err(e); } renderServices(); };


// ---- "record cmd": the exact teleop launch line that appends to a dataset ----
function recordCmd(d) {
  const sq = d.capture && d.capture.squares ? d.capture.squares : null;
  const task = d.tasks && d.tasks.length ? d.tasks[0] : "";
  let cmd = `./run.sh -m ur5e_lerobot.teleop.manual_panel --engine hardware --cameras udp --input spacemouse --resume` +
    ` --root outputs/datasets/${d.name} --repo_id local/${d.name} --task "${task.replace(/"/g, '\\"')}"`;
  if (d.media === "video") cmd += " --use-videos";
  if (sq) { if (sq.scene != null) cmd += ` --scene-square ${sq.scene}`; if (sq.side != null) cmd += ` --side-square ${sq.side}`; }
  return cmd;
}
async function copyRecordCmd(d) {
  const cmd = recordCmd(d);
  try { await navigator.clipboard.writeText(cmd); ok("record command copied"); }
  catch (e) { window.prompt("copy the launch line:", cmd); }
}

// The Datasets tab, the first time it is seen: the dataset that changed last (the one being recorded), its first
// episode in the player. After that the page stays where the operator left it.
async function datasetsFirstOpen() {
  if (state.dsOpened) return;
  state.dsOpened = true;
  await loadDatasets();
  if (state.selected) return;
  const usable = state.datasets.filter((d) => !d.error && d.episodes > 0);
  if (!usable.length) return;
  const newest = usable.reduce((a, b) => ((b.modified || 0) > (a.modified || 0) ? b : a));
  await selectDataset(newest.name);
  if (state.episodes.length && state.playing == null) play(state.episodes[0].episode);
}
loadDatasets();
if (state.view === "datasets") datasetsFirstOpen();
// ---- battery (header, every tab): rd_base's battery_monitor -> /battery -> /api/battery
async function battRefresh() {
  if (document.visibilityState !== "visible") return;
  const s = $("#hdr-batt");
  let b; try { b = await api("/api/battery"); } catch (e) { return; }
  const cell = (pct) => el("span", { class: "batt-cell" }, el("b", { style: `width:${Math.max(0, Math.min(100, pct || 0))}%` }));
  if (!b || b.voltage == null || !b.present || b.age > 10) {
    s.hidden = !(b && b.voltage != null);            // never heard: nothing at all; heard and gone: say so
    s.replaceChildren(cell(0), "?"); s.className = "batt unknown"; s.title = "no battery reading for a while";
    return;
  }
  const pct = b.percentage == null ? null : Math.round(b.percentage * 100);
  s.hidden = false; s.removeAttribute("title");
  // In the bar: the cell and the percentage (the voltage when the pack gives no percentage). The rest on the card
  // under it while the pointer is on it: volts, amps (a minus = out of the pack), temperature.
  const row = (name, value) => el("div", {}, el("span", {}, name), value);
  s.replaceChildren(cell(pct), pct == null ? `${b.voltage.toFixed(1)} V` : `${pct}%`, el("span", { class: "batt-pop" },
    row("Voltage", `${b.voltage.toFixed(1)} V`),
    ...(b.current == null ? [] : [row("Current", `${b.current.toFixed(1).replace("-", "−")} A`)]),
    ...(b.temperature == null ? [] : [row("Temperature", `${b.temperature.toFixed(0)} °C`)])));
  s.className = "batt" + (pct == null ? "" : pct <= 10 ? " bad" : pct <= 25 ? " warn" : "");
}
battRefresh(); setInterval(battRefresh, 5000);
// ---- GPS (header): rd_gps -> /gps/state -> /api/gps. The kind of fix, the satellites it uses and how far off the
// receiver thinks it is. Never the position: the header is in every screenshot. Shown only when the fix is good
// enough to mean something (outdoors, within GPS_USEFUL_M): indoors "±100 m" told nobody anything, and the health
// list beside it has the GPS line at all times.
const GPS_USEFUL_M = 10;
async function gpsRefresh() {
  if (document.visibilityState !== "visible") return;
  const s = $("#hdr-gps");
  let g; try { g = await api("/api/gps"); } catch (e) { return; }
  const useful = g && !g.error && g.receiver && g.fix !== "none" && g.h_err != null && g.h_err <= GPS_USEFUL_M;
  s.hidden = !useful;
  if (!useful) return;
  s.textContent = ["🛰", g.label, `${g.satellites} sats`, `±${g.h_err < 1 ? g.h_err.toFixed(2) : g.h_err.toFixed(1)}m`].filter(Boolean).join(" ");
  s.title = "GPS: the kind of fix, the satellites used and the receiver's own estimate of its horizontal error";
  s.className = "mono hdr-batt muted";
}
gpsRefresh(); setInterval(gpsRefresh, 5000);

// ---- robot speaker volume (header, every tab): the face node on the robot serves /api/volume
// next to its Folks page; the manager relays. Polled slowly, never while the slider is being dragged.
const vol = { timer: null, dragging: false, last: null, muted: false, pending: null };
function volShow(v) {
  const r = $("#vol-range"), p = $("#vol-pct"), m = $("#vol-mute");
  if (!v || v.volume == null) {
    r.disabled = true; p.textContent = "—"; p.className = "mono muted"; m.textContent = "🔊"; m.classList.remove("off");
    m.title = v && v.error ? v.error : "robot speaker: face node not reachable";
    return;
  }
  r.disabled = false;
  if (!vol.dragging) r.value = v.volume;
  vol.muted = !!v.muted;
  p.textContent = vol.muted ? "mute" : `${v.volume}%`;
  p.className = vol.muted ? "mono warn" : "mono muted";
  m.textContent = vol.muted ? "🔇" : v.volume === 0 ? "🔈" : v.volume < 50 ? "🔉" : "🔊";
  m.classList.toggle("off", vol.muted);
  m.title = `${vol.muted ? "unmute" : "mute"} the robot speaker (${v.sink || "default sink"})`;
}
async function volRefresh() {
  if (vol.dragging || document.visibilityState !== "visible") return;
  try { volShow(await api("/api/volume")); } catch (e) { volShow({ error: e.message }); }
}
function volSend(payload) {
  // one request in flight at a time; the latest value wins (a drag fires dozens of input events)
  vol.pending = payload;
  if (vol.last) return;
  vol.last = (async () => {
    while (vol.pending) {
      const p = vol.pending; vol.pending = null;
      try { volShow(await post("/api/volume", p)); } catch (e) { err(e); }
    }
    vol.last = null;
  })();
}
// the slider is in a drop-down under the percentage (style.css .vol-drop): it stays open while it is dragged, also
// with the pointer off it
function volDragging(on) { vol.dragging = on; $("#vol-drop").classList.toggle("dragging", on); }
$("#vol-range").addEventListener("pointerdown", () => volDragging(true));
window.addEventListener("pointerup", () => { if (vol.dragging) volDragging(false); });
window.addEventListener("pointercancel", () => { if (vol.dragging) volDragging(false); });
$("#vol-range").addEventListener("input", (e) => { $("#vol-pct").textContent = `${e.target.value}%`; volSend({ volume: Number(e.target.value) }); });
$("#vol-range").addEventListener("change", (e) => { volDragging(false); volSend({ volume: Number(e.target.value) }); });
$("#vol-mute").addEventListener("click", () => volSend({ muted: !vol.muted }));
volRefresh();
vol.timer = setInterval(volRefresh, 10000);

setInterval(() => loadDatasets(true), 4000);          // folder monitor (datasets view)
setInterval(() => { if (state.view === "models") loadModels(); }, 5000);  // live training refresh
