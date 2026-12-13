import { getState, setState, subscribe, runGate, stageCaption, showStageReferences } from "/web/store.js";
import { createViewer3D } from "/web/viewer3d.js";
import { createAlignPanel } from "/web/align.js";

const REFRESH_MS = 10000;
const NO_FOLDER = Symbol("none");

const stagesEl = document.getElementById("stages");
const noticeEl = document.getElementById("creation-notice");
const masterEl = document.getElementById("master-info");
const updatedEl = document.getElementById("updated-info");
const refreshBtn = document.getElementById("refresh-btn");
const stageNav = document.getElementById("stage-nav");
const outfitSetNav = document.getElementById("outfit-set-nav");
const pipelineSummary = document.getElementById("pipeline-summary");
const focusStageBtn = document.getElementById("focus-stage");
const expandedStages = new Map();
let stageObserver = null;
const overlay = document.getElementById("overlay");
const overlayImg = document.getElementById("overlay-img");
const overlay3d = document.getElementById("overlay-3d");
const overlayCaption = document.getElementById("overlay-caption");
const overlayClose = document.getElementById("overlay-close");

/* Text the user is editing, kept across re-renders: key "<folder>|<stage>:<node>". */
const drafts = new Map();
/* Save feedback per editor, kept across re-renders. */
const editorStatus = new Map();
/* Stage 7 alignment panels by "<folder>|<stage>". They keep their 3D viewer across re-renders. */
const alignPanels = new Map();
/* Inline previews keep their chosen output and camera across polling; off-screen canvases are released. */
const savedMeshPanels = new Map();
/* The 3D viewer shown in the full-size overlay, when it shows a model. */
let overlayViewer = null;
let overlayOrigin = null;

/* ---------- Small DOM helper ---------- */

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false || value === "") continue;
    if (key === "class") node.className = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of [].concat(children)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

/* ---------- Formatting ---------- */

function fmtTime(iso) {
  if (!iso) return "unknown time";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function fmtClock(date) {
  return date.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function fmtBytes(bytes) {
  if (typeof bytes !== "number" || !Number.isFinite(bytes)) return null;
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function mmss(totalSeconds) {
  const s = Math.max(0, Math.floor(totalSeconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function baseName(path) {
  return String(path || "").replace(/ \[output\]$/, "").split(/[\\/]/).pop();
}

function valueToText(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2);
}

/* ---------- Overlay (full-size image) ---------- */

function showOverlay(name) {
  overlayOrigin = document.activeElement;
  overlayCaption.textContent = name;
  overlay.hidden = false;
  overlay.focus();
}

function openOverlay(url, name) {
  closeOverlay();
  overlayImg.hidden = false;
  overlayImg.src = url;
  overlayImg.alt = name;
  showOverlay(name);
}

/** The same overlay, showing one 3D model in the shared viewer. */
function openModel(url, name) {
  closeOverlay();
  overlayImg.hidden = true;
  overlayImg.removeAttribute("src");
  overlayViewer = createViewer3D({ toolbar: true, closeUp: true, animations: true });
  overlay3d.replaceChildren(overlayViewer.el);
  overlay3d.hidden = false;
  showOverlay(name);
  // The viewer shows its own loading and error messages.
  overlayViewer.setModels({ model: url }).catch(() => {});
}

function closeOverlay() {
  if (overlay.hidden) return;
  overlay.hidden = true;
  overlayImg.removeAttribute("src");
  overlayImg.alt = "";
  overlayCaption.textContent = "";
  if (overlayViewer) {
    overlayViewer.dispose();
    overlayViewer.el.remove();
    overlayViewer = null;
  }
  overlay3d.replaceChildren();
  overlay3d.hidden = true;
  if (overlayOrigin?.isConnected) overlayOrigin.focus({ preventScroll: true });
  overlayOrigin = null;
}

/* ---------- File rendering ---------- */

function noFile() {
  return el("div", { class: "empty-file" }, "No file yet");
}

function renderImageFile(url, name, modified) {
  const media = el("div", { class: "media" });
  const img = el("img", { class: "thumb", src: url, alt: name, decoding: "async" });
  const button = el("button", {
    class: "thumb-btn",
    type: "button",
    title: "Open full size",
    "aria-label": `Open ${name} full size`,
  }, img);
  button.addEventListener("click", () => openOverlay(url, name));
  img.addEventListener("error", () => {
    media.replaceChildren(
      el("div", { class: "empty-file" }, "Image file not found"),
      el("div", { class: "file-name" }, name),
    );
  });
  media.append(button, el("div", { class: "file-name" }, name));
  if (modified) media.append(el("div", { class: "file-meta" }, fmtTime(modified)));
  return media;
}

function renderModelFile(url, name, size, modified) {
  const meta = [fmtBytes(size), modified ? fmtTime(modified) : null].filter(Boolean);
  const view = el("button", { class: "btn btn-sm", type: "button", title: "Open the 3D view" }, "View 3D");
  view.addEventListener("click", () => openModel(url, name));
  return el("div", { class: "media model" }, [
    el("div", { class: "model-icon", "aria-hidden": "true" }, "3D"),
    el("div", { class: "model-info" }, [
      el("div", { class: "file-name" }, name),
      meta.length ? el("div", { class: "file-meta" }, meta.join(" · ")) : null,
      el("div", { class: "model-actions" }, [
        view,
        el("a", { class: "link", href: url, target: "_blank", rel: "noopener" }, "Open file"),
      ]),
    ]),
  ]);
}

function renderFileLink(url, name) {
  return el("div", { class: "media file-row" }, [
    el("div", { class: "file-name" }, name),
    el("a", { class: "link", href: url, target: "_blank", rel: "noopener" }, "Open file"),
  ]);
}

/** One file recorded for an output (kind decides the look). */
function renderOutputFile(file) {
  const name = file.name || baseName(file.url);
  switch (file.kind) {
    case "image":
      return renderImageFile(file.url, name, file.modified);
    case "model":
      return renderModelFile(file.url, name, file.size, file.modified);
    default:
      return renderFileLink(file.url, name);
  }
}

/** A single file slot of an input (loader), or "No file yet". */
function renderNamedOutputs(stage) {
  if (stage.run?.status !== "done") return null;
  const error = stage.run.namedOutputError;
  if (error) return el("div", { class:"note" }, "Named output not published: " + error);
  const recorded = stage.run.namedOutputs?.[0]?.file;
  if (!recorded) return null;
  const parts = recorded.split("/").slice(0, -1);
  const manifest = "ID" + stage.number + "_Manifest.json";
  const url = "/files/character/" + [...parts, manifest].map(encodeURIComponent).join("/");
  return el("div", { class:"note" }, [
    "Named outputs: output/" + parts.join("/") + "/ ",
    el("a", { class:"link", href:url, target:"_blank", rel:"noopener" }, "Open inventory"),
  ]);
}

function renderInputFile(item) {
  if (item.previousReference) return el("div", {class:"note"}, `Regenerate ${stageCaption(item.from?.stage)} for the revised route.`);
  const file = item.file;
  if (!item.from && file && !file.exists) return el("div", {class:"file-name"}, "Missing saved input " + file.name);
  if (!file || !file.url || file.exists === false) return noFile();
  const name = file.name || baseName(item.value);
  if (item.kind === "model") return renderModelFile(file.url, name, file.size, file.modified);
  if (item.kind === "checkpoint") return renderFileLink(file.url, name);
  return renderImageFile(file.url, name, file.modified);
}

function renderTextBox(text) {
  const value = valueToText(text);
  if (!value.trim()) return el("div", { class: "empty-file" }, "Empty");
  return el("pre", { class: "text-box" }, value);
}

function renderOther(item) {
  if (item.note) return el("div", { class: "note" }, item.note);
  if (item.value === undefined || item.value === null) return el("div", { class: "empty-file" }, "No value");
  return el("pre", { class: "text-box mono" }, valueToText(item.value));
}

/* ---------- Editable text input ---------- */

function editorKeyOf(item, stage) {
  return `${stage}:${item.node}`;
}

function setEditorStatus(dk, key, tone, text) {
  if (text) editorStatus.set(dk, { tone, text });
  else editorStatus.delete(dk);
  const holder = stagesEl.querySelector(`[data-status-for="${key}"]`);
  if (holder) {
    holder.textContent = text || "";
    if (tone) holder.dataset.tone = tone;
    else delete holder.dataset.tone;
  }
}

async function saveEditor(ta, dk, key) {
  const stage = Number(ta.dataset.stage);
  const node = Number(ta.dataset.node);
  const value = ta.value;
  setEditorStatus(dk, key, "saving", "Saving…");
  updateGates();
  try {
    const { ok, status, data } = await api("/api/character/input", { method: "POST", body: { stage, node, value } });
    if (!ok || !data || !data.ok) {
      throw new Error((data && data.error) || `Save failed (HTTP ${status}).`);
    }
    ta.dataset.serverValue = value;
    if (ta.value === value) drafts.delete(dk);
    else drafts.set(dk, ta.value);
    setEditorStatus(dk, key, "ok", "Saved");
    requestRefresh();
  } catch (err) {
    setEditorStatus(dk, key, "error", err.unreachable ? "Server not reachable." : err.message);
  } finally {
    updateGates();
  }
}

function renderEditor(item, stage, folder) {
  const key = editorKeyOf(item, stage);
  const dk = `${folder}|${key}`;
  const serverValue = valueToText(item.value);
  const hasCharacter = Boolean(folder);
  const ta = el("textarea", {
    class: "editor-input",
    rows: "6",
    spellcheck: "false",
    "data-editor": key,
    "aria-label": `${item.title}: text`,
    title: hasCharacter ? "" : "Create or open a character to edit this text.",
    disabled: !hasCharacter,
  });
  ta.value = drafts.has(dk) ? drafts.get(dk) : serverValue;
  ta.dataset.serverValue = serverValue;
  ta.dataset.stage = String(stage);
  ta.dataset.node = String(item.node);

  const saveBtn = el("button", { class: "btn btn-sm", type: "button", "data-save": key }, "Save");
  saveBtn.addEventListener("click", () => saveEditor(ta, dk, key));

  ta.addEventListener("input", () => {
    drafts.set(dk, ta.value);
    if (editorStatus.has(dk) && editorStatus.get(dk).tone !== "saving") setEditorStatus(dk, key, "", "");
    updateGates();
  });
  ta.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      if (!saveBtn.disabled) saveEditor(ta, dk, key);
    }
  });

  const pending = editorStatus.get(dk);
  const statusEl = el("span", { class: "editor-status", role: "status", "data-status-for": key });
  if (pending) {
    statusEl.textContent = pending.text;
    statusEl.dataset.tone = pending.tone;
  }

  return el("div", { class: "editor", "data-editor-wrap": key }, [
    ta,
    el("div", { class: "editor-actions" }, [saveBtn, statusEl]),
  ]);
}

/* ---------- Items ---------- */

function itemBox(item, extra) {
  return el("div", { class: "item" }, [
    el("div", { class: "item-head" }, [
      el("span", { class: "item-title" }, item.title || "Untitled"),
      el("span", { class: "item-type mono" }, item.nodeType || ""),
    ]),
    extra.from,
    el("div", { class: "item-body" }, extra.body),
    extra.count,
  ]);
}

function renderInput(item, stage, folder) {
  let body;
  switch (item.kind) {
    case "text":
      body = item.editable ? renderEditor(item, stage, folder) : renderTextBox(item.value);
      break;
    case "image":
    case "model":
    case "checkpoint":
      body = Array.isArray(item.files)
        ? (item.files.length ? el("div", { class: "file-stack" }, item.files.map(renderOutputFile)) : noFile())
        : renderInputFile(item);
      break;
    default:
      body = renderOther(item);
  }
  return itemBox(item, {
    from: item.outfitName ? el("div", {class:"from"}, item.outfitName + " / " + stageCaption(item.from.stage)) : item.from ? el("div", { class: "from" }, `From ${stageCaption(item.from.stage)}`) : item.file ? el("div", { class: "from" }, "Saved workflow input") : null,
    body,
    count: null,
  });
}

function renderOutput(item, stage) {
  const files = Array.isArray(item.files) ? item.files : [];
  const body = files.length
    ? el("div", { class: files.length > 1 && files.every(file => file.kind === "image") ? "file-stack file-gallery" : "file-stack" }, files.map(file => renderOutputFile(stage && file.kind === "model" ? {...file, url: savedMeshUrl(stage, file)} : file)))
    : item.note
      ? el("div", { class: "note" }, item.note)
      : noFile();
  return itemBox(item, {
    from: null,
    body,
    count: files.length > 1 ? el("div", { class: "count muted small" }, `${files.length} files`) : null,
  });
}

/* ---------- Stage status ---------- */

/** Status of a stage as the page shows it: the live run wins over the saved character.json state. */
function stageView(number) {
  const s = getState();
  const run = s.run;
  const data = lastData && lastData.stages ? lastData.stages.find((st) => st.number === number) : null;
  if (run && run.active && !s.advisorActive && !s.viewedCharacter) {
    const current = run.current;
    if (current && current.stage === number) {
      return { status: current.status, started: current.started || null, seconds: null, error: null };
    }
    if ((run.pending || []).includes(number)) {
      return { status: run.paused ? "paused" : "queued", started: null, seconds: null, error: null };
    }
  }
  if (s.route?.outdated?.includes(number)) return {status:null};
  const saved = data && data.run ? data.run : null;
  if (!saved) return { status: null, started: null, seconds: null, error: null };
  return {
    status: saved.status || null,
    started: saved.started || null,
    seconds: typeof saved.seconds === "number" ? saved.seconds : null,
    error: saved.error || null,
  };
}

function chipText(view) {
  switch (view.status) {
    case "queued":
      return { text: "Queued", cls: "chip--queued" };
    case "paused":
      return { text: "Paused", cls: "chip--queued" };
    case "running": {
      const started = view.started ? Date.parse(view.started) : NaN;
      const text = Number.isNaN(started) ? "Running" : `Running ${mmss((Date.now() - started) / 1000)}`;
      return { text, cls: "chip--running" };
    }
    case "done":
      return {
        text: typeof view.seconds === "number" ? `Done (${mmss(view.seconds)})` : "Done",
        cls: "chip--done",
      };
    case "error":
      return { text: "Error", cls: "chip--error" };
    case "stopped":
      return { text: "Stopped", cls: "chip--stopped" };
    default:
      return { text: "Not run", cls: "chip--idle" };
  }
}

/* ---------- Stage cards ---------- */

function renderProblems(problems) {
  return el("div", { class: "problems", role: "note" }, [
    el("div", { class: "problems-title" }, "Needs attention"),
    el("ul", {}, problems.map((text) => el("li", {}, text))),
  ]);
}

function renderStageError(stage) {
  const run = stage.run;
  if (!run || run.status !== "error" || !run.error) return null;
  return el("div", { class: "error-box", role: "alert" }, [
    el("div", { class: "error-title" }, `${stageCaption(stage.number)} failed`),
    el("div", { class: "error-text" }, showStageReferences(run.error)),
  ]);
}

function renderColumn(title, items, role, stage, folder) {
  const children = items.length
    ? items.map((item) => (role === "input" ? renderInput(item, stage.number, folder) : renderOutput(item, stage)))
    : [el("div", { class: "muted small" }, role === "input" ? "No inputs" : "No outputs")];
  const mediaGrid = role === "output" && items.length > 1 && items.every(item => item.kind === "image");
  return el("section", { class: role === "output" ? "col stage-output" : "col" }, [el("h3", { class: "col-title" }, title),
    el("div", { class: mediaGrid ? "output-gallery" : "column-items" }, children)]);
}


const MESH_FIT_TITLE = "INPUT : Mesh fit adjustments";
const MPFB_PROJECT_TITLE = "INPUT : Native MPFB editor project";
const MPFB_BODY_ROWS = [
  ["head_width", "Head width"], ["head_depth", "Head depth"],
  ["upper_arm", "Upper arms"], ["forearm", "Forearms"],
  ["torso_width", "Torso width"], ["torso_depth", "Torso depth"],
  ["hip_width", "Hip width"], ["hip_depth", "Hip depth"],
  ["thigh", "Thighs"], ["calf", "Calves"], ["chest", "Chest"], ["waist", "Waist"],
];
function mpfbProfileReceipt(buffer) {
  const view = new DataView(buffer);
  if (view.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67 ||
      view.getUint32(16, true) !== 0x4e4f534a) return null;
  const length = view.getUint32(12, true);
  if (length > view.byteLength - 20) return null;
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, length)));
  return json.extras?.cs_mpfb_body_profile ?? null;
}

function meshFitInput(stage) {
  return stage.inputs?.find(item => item.title === MESH_FIT_TITLE);
}

function loadComparisonImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Could not open reference"));
    image.src = url;
  });
}

/** Presentation only: use the saved side mask, or the flat gray Stage 4 backdrop.
 * No source image is edited and no image is fed back to the pipeline. */
async function greenFitReference(imageUrl, maskUrl) {
  const [image, mask] = await Promise.all([loadComparisonImage(imageUrl),
    maskUrl ? loadComparisonImage(maskUrl) : Promise.resolve(null)]);
  const w = image.naturalWidth, h = image.naturalHeight;
  if (!w || !h || (mask && (mask.naturalWidth !== w || mask.naturalHeight !== h))) return null;
  const bitmap = document.createElement("canvas");
  bitmap.width = w; bitmap.height = h;
  const ctx = bitmap.getContext("2d", {willReadFrequently: true});
  ctx.drawImage(image, 0, 0);
  const data = ctx.getImageData(0, 0, w, h);
  let maskPixels;
  if (mask) {
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(mask, 0, 0);
    maskPixels = ctx.getImageData(0, 0, w, h).data;
  }
  let x0 = w, y0 = h, x1 = 0, y1 = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = 4 * (y*w+x);
    const r = data.data[i], g = data.data[i+1], b = data.data[i+2];
    const contrast = Math.max(Math.abs(r-128), Math.abs(g-128), Math.abs(b-128));
    const alpha = maskPixels ? maskPixels[i] : Math.max(0, Math.min(255, (contrast-4)*24));
    const tone = (r + 2*g + b) / 4;
    data.data[i] = tone*.16;
    data.data[i+1] = 105 + tone*.56;
    data.data[i+2] = 15 + tone*.35;
    data.data[i+3] = alpha;
    if (alpha >= 128) {
      x0 = Math.min(x0,x); x1 = Math.max(x1,x); y0 = Math.min(y0,y); y1 = Math.max(y1,y);
    }
  }
  if (x1 <= x0 || y1 <= y0 || y1-y0 < h*.2) return null;
  ctx.putImageData(data, 0, 0);
  return {bitmap, x:x0, y:y0, w:x1-x0+1, h:y1-y0+1};
}

function createMeshFitPanel() {
  const viewer = createViewer3D({ frameMargin: 0.14, transparent: true });
  const canvas = viewer.el.querySelector(".v3d-canvas");
  canvas.classList.add("stage8-camera-canvas");
  const greenLayer = el("canvas", {class:"stage8-green-reference", hidden:true, "aria-hidden":"true"});
  canvas.prepend(greenLayer);
  const guideLayer = el("canvas", {class:"stage4-comparison-guides", hidden:true, "aria-hidden":"true"});
  const guideToggle = el("input", {type:"checkbox", checked:true, "aria-label":"Horizontal and vertical comparison guides"});
  canvas.append(guideLayer);
  guideToggle.addEventListener("change", () => syncOverlay());

  function drawFitGuides(bodyHeight, centerX, centerY) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    guideLayer.hidden = !guideToggle.checked || !bodyHeight || !w || !h;
    if (guideLayer.hidden) return;
    const dpr = window.devicePixelRatio || 1;
    guideLayer.width = Math.round(w*dpr); guideLayer.height = Math.round(h*dpr);
    const ctx = guideLayer.getContext("2d");
    ctx.scale(dpr,dpr);
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 5]);
    for (const f of [-.25,-.125,0,.125,.25]) {
      const x = Math.round(centerX + f*bodyHeight) + .5;
      if (x < 1 || x >= w-1) continue;
      ctx.strokeStyle = f ? "rgba(255,206,111,.62)" : "rgba(255,222,146,.96)";
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x,h); ctx.stroke();
    }
    ctx.strokeStyle = "rgba(113,221,242,.79)";
    for (const f of [-.5,-.25,0,.25,.5]) {
      const y = Math.round(centerY + f*bodyHeight) + .5;
      if (y < 1 || y >= h-1) continue;
      ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(w,y); ctx.stroke();
    }
  }
  const greenToggle = el("input", {type:"checkbox", checked:true, "aria-label":"Green reference behind mesh"});
  const greenNote = el("span", {class:"muted small", role:"status"});
  const backing = new Map();
  let backingKey, backingGeneration = 0;
  const angleSpec = {
    Front:{view:"front",sign:1}, Left:{view:"side",sign:-1},
    Right:{view:"side",sign:1}, Back:{view:"back",sign:1}
  };
  function updateGreenSources() {
    if (section !== "creation") return;
    const source = lastData?.tabs?.creation?.stages?.find(s => s.number === 61);
    const uri = node => source?.outputs?.find(o => Number(o.node) === node)?.files?.[0]?.url;
    const refs = {Front:[uri(7123)],Left:[uri(7119),uri(7128)],Back:[uri(7117)]};
    const key = JSON.stringify(refs);
    if (key === backingKey) return;
    backingKey = key;
    const generation = ++backingGeneration;
    backing.clear();
    for (const [name, [image, mask]] of Object.entries(refs)) {
      if (!image || (["Left","Right"].includes(name) && !mask)) continue;
      greenFitReference(image, mask).then(result => {
        if (generation !== backingGeneration || !result) return;
        backing.set(name, result);
        syncOverlay();
      }).catch(() => {});
    }
  }

  function syncGreen() {
    const view = viewer.currentView();
    const angle = angleSpec[view];
    const mirrorRight = view === "Right";
    const ref = backing.get(mirrorRight ? "Left" : view);
    const bbox = viewer.boundsOf();
    const meshHeight = bbox.max.y - bbox.min.y;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const show = greenToggle.checked && !overlayToggle.checked && !viewer.isCloseUp() &&
      angle && ref && meshHeight > 0 && Number.isFinite(meshHeight) && width > 1 && height > 1;
    greenLayer.hidden = !show;
    delete canvas.dataset.greenView;
    delete canvas.dataset.referenceView;
    delete canvas.dataset.referenceScale;
    if (!greenToggle.checked || overlayToggle.checked) {greenNote.textContent=""; return false;}
    if (!angle || viewer.isCloseUp()) {greenNote.textContent="Choose a full Front, Left, Right or Back view."; return false;}
    if (!ref) {greenNote.textContent="Run Stage 4 to load the matching reference."; return false;}
    if (!show) {greenNote.textContent="Waiting for the fitted mesh."; return false;}
    const extent = Math.max(bbox.max.x-bbox.min.x, bbox.max.z-bbox.min.z, .98*meshHeight,
      ...Array.from(backing.values(), r => meshHeight*r.w/r.h));
    const scale = Math.min(height*.88/meshHeight, width*.88/extent);
    const drawnHeight = meshHeight*scale;
    const drawnWidth = ref.w*(drawnHeight/ref.h);
    const meshCenter = angle.view === "side" ? (bbox.min.z+bbox.max.z)/2 : (bbox.min.x+bbox.max.x)/2;
    greenLayer.width = width; greenLayer.height = height;
    const context = greenLayer.getContext("2d");
    context.save();
    if (mirrorRight) {
      context.translate(width,0);
      context.scale(-1,1);
    }
    context.drawImage(ref.bitmap, ref.x,ref.y,ref.w,ref.h,
      (width-drawnWidth)/2,(height-drawnHeight)/2,drawnWidth,drawnHeight);
    context.restore();
    viewer.setOrtho({...angle,scale,h:meshCenter,y:(bbox.min.y+bbox.max.y)/2});
    drawFitGuides(drawnHeight, width/2, height/2);
    canvas.dataset.greenView = view;
    canvas.dataset.referenceView = mirrorRight ? "mirrored-left" : view.toLowerCase();
    canvas.dataset.referenceScale = String(drawnHeight/ref.h);
    greenNote.textContent = (mirrorRight ? "Right reference: horizontally mirrored from the left." :
      view + " reference.") + " Centered and height-matched; no width or depth stretch.";
    return true;
  }
  greenToggle.addEventListener("change", () => {
    if (greenToggle.checked) overlayToggle.checked = false;
    syncOverlay();
  });
  viewer.el.addEventListener("viewchange", syncOverlay);
  const overlayImage = el("img", { class: "mesh-fit-overlay", alt: "Fitted outline on reference", hidden: true });
  canvas.append(overlayImage);
  const overlayToggle = el("input", { type: "checkbox", "aria-label": "Fitted outline overlay" });
  const opacity = el("input", { type: "range", min: 0, max: 100, value: 45, "aria-label": "Outline opacity" });
  const opacityValue = el("output", {}, "45%");
  let overlayUrl;
  const inspectCamera = el("button", {type:"button", class:"btn btn-sm", "aria-pressed":"false"}, "Inspect mesh");
  const compareCamera = el("button", {type:"button", class:"btn btn-sm", "aria-pressed":"true"}, "Compare reference");
  const resetCamera = el("button", {type:"button", class:"btn btn-sm", hidden:true}, "Reset view");
  const cameraHint = el("p", {class:"muted small", "aria-live":"polite"});
  let rememberedOverlay = "green";
  function freeCamera() {
    if (overlayToggle.checked) rememberedOverlay = "outline";
    else if (greenToggle.checked) rememberedOverlay = "green";
    greenToggle.checked = overlayToggle.checked = false;
    syncOverlay();
  }
  inspectCamera.addEventListener("click", freeCamera);
  compareCamera.addEventListener("click", () => {
    overlayToggle.checked = rememberedOverlay === "outline" && !overlayToggle.disabled;
    greenToggle.checked = !overlayToggle.checked;
    if (viewer.isCloseUp()) viewer.setCloseUp(false);
    if (overlayToggle.checked || !angleSpec[viewer.currentView()]) viewer.setView("Front");
    syncOverlay();
  });
  resetCamera.addEventListener("click", () => viewer.fit());
  // Exit the fixed comparison before OrbitControls handles the first canvas gesture.
  function inspectOnGesture(event) {
    if ((greenToggle.checked || overlayToggle.checked) && event.target.closest(".v3d-gl") &&
        (event.type === "wheel" || event.button === 0 || event.button === 1 || event.button === 2)) freeCamera();
  }
  canvas.addEventListener("pointerdown", inspectOnGesture, true);
  canvas.addEventListener("wheel", inspectOnGesture, {capture:true, passive:true});
  const observer = new ResizeObserver(syncOverlay);
  observer.observe(canvas);
  overlayImage.addEventListener("load", syncOverlay);
  overlayToggle.addEventListener("change", () => {
    if (overlayToggle.checked) greenToggle.checked = false;
    syncOverlay();
  });
  opacity.addEventListener("input", () => {
    overlayToggle.checked = true;
    greenToggle.checked = false;
    syncOverlay();
  });
  viewer.el.addEventListener("click", event => {
    if (!overlayToggle.checked || !event.target.closest(".v3d-toolbar button")) return;
    const button = event.target.closest("button");
    if (button.textContent.trim() !== "Front") {
      overlayToggle.checked = false;
      syncOverlay();
    }
  }, true);

  function syncOverlay() {
    const camera = stage?.fitCamera;
    const width = overlayImage.naturalWidth;
    const height = overlayImage.naturalHeight;
    const enabled = Boolean(overlayUrl && camera?.scale && width && height);
    overlayToggle.disabled = opacity.disabled = !enabled;
    const compare = greenToggle.checked || overlayToggle.checked;
    inspectCamera.setAttribute("aria-pressed",String(!compare));
    compareCamera.setAttribute("aria-pressed",String(compare));
    resetCamera.hidden = compare;
    const hint = compare
      ? "Reference is locked for alignment. Drag or scroll the mesh to enter inspection."
      : "Drag to rotate. Scroll or pinch to zoom. Right-drag or Shift-drag to pan.";
    if (cameraHint.textContent !== hint) cameraHint.textContent = hint;
    const on = enabled && overlayToggle.checked && canvas.clientHeight && canvas.clientWidth;
    opacityValue.textContent = `${opacity.value}%`;
    overlayImage.hidden = !on;
    if (!on) {
      if (!syncGreen()) {
        guideLayer.hidden = true;
        if (viewer.isOrtho()) viewer.clearOrtho();
      }
      return;
    }
    greenLayer.hidden = true;
    greenNote.textContent = "";
    const fit = Math.min(canvas.clientWidth / width, canvas.clientHeight / height);
    overlayImage.style.width = `${width * fit}px`;
    overlayImage.style.height = `${height * fit}px`;
    overlayImage.style.opacity = String(Number(opacity.value) / 100);
    viewer.setOrtho({ view: "front", scale: camera.scale * fit,
      h: (width / 2 - camera.offset[0]) / camera.scale,
      y: (camera.offset[1] - height / 2) / camera.scale });
    const ref = backing.get("Front");
    const refHeight = ref?.h / ref?.bitmap.height;
    drawFitGuides((refHeight || 1)*height*fit, canvas.clientWidth/2,
      ref ? (canvas.clientHeight-height*fit)/2+(ref.y+ref.h/2)/ref.bitmap.height*height*fit : canvas.clientHeight/2);
  }
  const root = el("section", { class: "align-panel mesh-fit-panel", "aria-label": "Mesh fit" });
  const reference = el("div", { class: "mesh-fit-reference" });
  const status = el("p", { class: "align-status", role: "status" });
  let completedFit;
  const auto = el("button", { type: "button", class: "btn" }, "Auto Adjust");
  const applyBody = el("button", { type: "button", class: "btn btn-primary" }, "Apply MPFB values and refit body");
  let openingChoice = null;
  const openingToggle = el("input", {type:"checkbox", checked:true, "aria-label":"Refine inner-leg opening after native fit"});
  const openingInfo = el("p", {class:"muted small", role:"status"},
    "Separate local surface correction after Auto Adjust; MPFB slider values stay unchanged.");
  openingToggle.addEventListener("change", () => {
    openingChoice = openingToggle.checked;
    openingInfo.textContent = "This setting takes effect the next time you run Auto Adjust.";
  });
  const depthNote = el("p", { class: "muted small", "aria-live": "polite" },
    "Run the Qwen profiles before fitting the body to review front-to-back thickness.");
  const valuesNote = el("p", { class: "muted small" },
    "Summary edits the same native sliders as Advanced. Auto measures slider effects against the verified Stage 3 outlines; unmeasurable values stay unchanged.");
  const autoNote = el("p", { class: "align-status", role: "status" });
  const profileCells = new Map();
  const profileDraft = new Map();
  let profileUrl, autoProfileUrl, profileDisposed = false, lastAutoWeights, fitReceipt;
  let catalog, catalogError;
  const detailed = el("details", { class: "mpfb-body-controls" }, el("summary", {}, "Advanced (311 native sliders)"));
  const search = el("input", { type: "search", placeholder: "Find a native MPFB slider", "aria-label": "Find a native MPFB slider" });
  const groups = el("div", {});
  const columns = ["MPFB target", "Default", "Before fit", "After Auto", "On mesh", "Manual adjustment"];
  function rowFor({ id, label, min, max, keys = [id] }) {
    const fields = Array.from({length:4}, () => el("td", {}, "-"));
    const input = el("input", { type:"number", min, max, step:0.01, placeholder:"Unchanged", "aria-label":label });
    const range = el("input", { type:"range", min, max, step:0.01, value:0, class:"mpfb-adjust-slider", "aria-label":label+" slider" });
    const row=el("tr",{},[el("th",{scope:"row"},label),...fields,el("td",{},el("div",{class:"mpfb-slider-pair"},[range,input]))]);
    function stageDraft() {
      for (const key of keys) {
        if (!input.value && !input.validity.badInput) profileDraft.delete(key);
        else profileDraft.set(key, input.value);
      }
      if (input.value && input.validity.valid) range.value=input.value;
      syncManual(); refreshGates();
    }
    input.addEventListener("input",stageDraft);
    range.addEventListener("input",()=>{input.value=range.value;stageDraft();});
    profileCells.set(id,{fields,input,range,keys,row,label});
    return row;
  }
  const makeTable = rows => el("table",{class:"mpfb-body-table"},[
    el("thead",{},el("tr",{},columns.map(label=>el("th",{scope:"col"},label)))),
    el("tbody",{},rows)]);
  const profileTable=el("div",{}, "Loading native MPFB controls…");
  const posePanel=el("details",{class:"mpfb-body-controls"},
    el("summary",{},"Pose angles (separate from body shape)"));
  detailed.append(search,groups);
  fetch("/web/mpfb-controls-2.0.18.json",{cache:"no-store"}).then(r=>{
    if(!r.ok)throw new Error("Native MPFB catalog unavailable");
    return r.json();
  }).then(data=>{
    if(profileDisposed)return;
    if(data.controls.length!==311)throw new Error("Incomplete native MPFB catalog");
    catalog=data;
    profileTable.replaceChildren(makeTable(MPFB_BODY_ROWS.map(([id,label])=>rowFor(
      {id:"summary:"+id,label,min:-1,max:1,keys:catalog.aliases[id]}))));
    if(data.pose?.length)posePanel.append(
      el("p",{class:"muted small"},"Joint angles are relative to the existing MPFB rig pose, in degrees. 0° leaves the joint unchanged."),
      makeTable(data.pose.map(rowFor)));
    const panels=new Map();
    for(const def of catalog.controls){
      if(!panels.has(def.panel))panels.set(def.panel,[]);
      panels.get(def.panel).push(rowFor(def));
    }
    for(const [panel,rows] of panels)groups.append(el("details",{"data-panel":panel},[
      el("summary",{},panel+" ("+rows.length+")"),makeTable(rows)]));
    showProfile(fitReceipt);
  }).catch(error=>{catalogError=error.message;profileTable.textContent=catalogError;refreshGates();});
  search.addEventListener("input",()=>{
    let term=search.value.trim().toLowerCase();
    for(const block of [...groups.children]){
      let found=0;
      for(const tr of block.querySelectorAll("tbody tr")){
        const match=!term||(block.dataset.panel+" "+tr.firstElementChild.textContent).toLowerCase().includes(term);
        tr.hidden=!match;if(match)found++;
      }
      block.hidden=!found;if(term&&found)block.open=true;
    }
  });
  const displayValue = record => typeof record?.value === "number" ? String(Number(record.value.toFixed(6))) :
    record?.sides?.length > 1 ? record.sides.map(value => Number(value).toFixed(2)).join(" / ") : "—";
  function manualProfile() {
    let values={};
    try { values=JSON.parse(item?.value||"{}").mpfb_profile||{}; } catch {}
    const detailed={};
    for(const [key,value] of Object.entries(values))
      for(const id of catalog?.aliases?.[key]||[key])detailed[id]=value;
    return {...detailed,...(fitReceipt?.auto?.proposed||{})};
  }

  function syncManual() {
    const saved=manualProfile();
    for(const {input,range,keys} of profileCells.values()){
      if(document.activeElement===input)continue;
      const values=keys.map(k=>profileDraft.has(k)?profileDraft.get(k):saved[k]);
      if(values.every(v=>v===values[0])&&values[0]!==undefined)input.value=values[0];
      else input.value="";
      input.placeholder=values.some(v=>v!==undefined)&&!values.every(v=>v===values[0])?"Mixed":"Unchanged";
      const centre=values[0]??fitReceipt?.applied?.[keys[0]]?.value??fitReceipt?.default?.[keys[0]]?.value??0;
      range.value=String(centre);
    }
  }

  function showProfile(receipt) {
    fitReceipt=receipt;
    if(receipt?.auto)lastAutoWeights=receipt.auto.proposed;
    const defaults=Object.fromEntries([...(catalog?.controls||[]),...(catalog?.pose||[])].map(r=>[r.id,{value:r.default}]));
    const valueAt=(map,keys)=>keys.map(key=>displayValue(map?.[key])).join(" / ").replace(/^([\d.-]+) \/ \1$/,"$1");
    const proposals=Object.fromEntries(Object.entries(lastAutoWeights||{}).map(([k,v])=>[k,{value:v}]));
    for(const {fields,keys} of profileCells.values()){
      fields[0].textContent=valueAt(receipt?.default||defaults,keys);
      fields[1].textContent=valueAt(receipt?.before,keys);
      fields[2].textContent=keys.some(k=>k in proposals)?valueAt(proposals,keys):(lastAutoWeights?"Unchanged":"—");
      fields[3].textContent=valueAt(receipt?.applied,keys);
    }
    if(receipt?.auto){
      const a=receipt.auto;
      const independent=Object.entries(a.views_after||{}).map(([view,after])=>{
        const before=a.views_before?.[view];const max=a.max_absolute_edge_error_fraction?.[view];
        return view+": "+(100*before).toFixed(2)+"% → "+(100*after).toFixed(2)+
          "% RMS edge error"+(Number.isFinite(max)?" (max "+(100*max).toFixed(2)+"% of height)":"");
      });
      const keys=Object.keys(a.proposed||{});
      const joints=keys.filter(k=>k.startsWith("pose/")).length;
      const detected=a.pose_phase;
      const ordered=detected?" Detected "+detected.observations.length+
        " visible front/side center points; matched height to "+detected.reference_height_px+
        " px; fitted pose before body sizes. Pose status: "+detected.status.replaceAll("_"," ")+". ":"";
      const local=a.regional_refinement;
      const referencePixels=detected?.reference_height_px||1024;
      const zones=Object.entries(local?.after_normalized_rms||{}).map(([name,metrics])=>{
        const prior=local.before_normalized_rms[name];
        const report=Object.entries(metrics).map(([view,value])=>view+" "+
          (prior[view]*referencePixels).toFixed(1)+" → "+(value*referencePixels).toFixed(1)+" px").join(", ");
        return name+" RMS: "+report;
      });
      const region=local?" Chest/hips refinement: "+local.status+" ("+
        Object.keys(local.applied||{}).length+" native controls; pose held). "+zones.join(" · ")+".":"";
      autoNote.textContent=a.evaluated+" / 311 body sliders evaluated; "+(keys.length-joints)+
        " changed. "+(a.pose_evaluated?(a.pose_evaluated+" pose controls evaluated; "+joints+" changed. "):"")+
        a.reason+ordered+region+" "+(a.references||[]).join(" · ")+
        (Number.isFinite(a.before_error)?" Outline error: "+a.before_error.toFixed(4)+" → "+a.after_error.toFixed(4)+".":"")+
        (a.rejected_topology?" Rejected "+a.rejected_topology+" combinations for folded or collapsed triangles.":"")+
        (a.manual_only_reason?" "+a.manual_only_reason+" These remain manually editable.":"")+" "+a.limits+
        (independent.length?" "+independent.join(" · ")+". "+(a.exact_at_sampled_edges?"Sampled edges match within half a pixel at 1024px.":"Not an exact match."):"");
    }
    if(receipt?.registration)
      depthNote.textContent="Projection placement: uniformly centered and height-aligned (scale "+
        receipt.registration.toFixed(4)+")."+
        (Array.isArray(receipt.placement_offset)?" Offset X/Y/Z (scene units): "+receipt.placement_offset.map(Number).map(v=>v.toFixed(4)).join(" / ")+".":"")+
        " Native weight changes are in the table. Separate refinements are reported here.";
    else depthNote.textContent="The stock preview has not been fitted yet.";
    const localOpening = receipt?.local_inner_opening;
    if (localOpening?.state === "applied" && openingChoice === null) {
      openingInfo.textContent = "Separate correction: " + localOpening.applied_lift_px.toFixed(1) +
        " px lift. Opening starts at row " + localOpening.corrected_start_y +
        " (reference " + localOpening.reference_start_y + "). MPFB values were not changed by this pass.";
    } else if (localOpening && openingChoice === null) {
      openingInfo.textContent = localOpening.reason || "No separate inner-leg correction was applied.";
    }
    const eyeFit = receipt?.native_eye_shape_fit;
    if (eyeFit?.status === "applied") {
      depthNote.textContent += " Native eye globes adjusted inside the locked head and eyelids.";
    } else if (eyeFit?.reason) depthNote.textContent += " Eye geometry: " + eyeFit.reason;
    const analysis = receipt?.alignment_analysis;
    if (analysis?.views?.front) {
      const landmarks = analysis.views.front.landmarks || {};
      const thumbs = ["image left", "image right"].map(side => {
        const thumb = landmarks[side + " Thumb silhouette"];
        const offset = thumb?.current_offset_px;
        const candidate = thumb?.current;
        return side + ": " + (Array.isArray(offset) ? "visible contour offset " + offset.join(", ") + " px"
          : Array.isArray(candidate) ? "mesh silhouette candidate (" + candidate.join(", ") + ") px; reference not measurable"
          : "not measurable");
      });
      depthNote.textContent += " Automatic fit analysis: see the marked review below. Thumb — " + thumbs.join("; ") + ".";
    }
    syncManual();refreshGates();
  }
  function readProfile(next) {
    const url = next.outputs?.find(output => output.node === 3023)?.files?.[0]?.url;
    const autoUrl = next.fitReview?.automaticGeometry?.url;
    if (profileUrl === url && autoProfileUrl === autoUrl) return;
    profileUrl = url;
    autoProfileUrl = autoUrl;
    const read = source => source ? fetch(source, {cache: "no-store"}).then(response => {
      if (!response.ok) throw new Error("Could not read fitted model");
      return response.arrayBuffer();
    }).then(mpfbProfileReceipt).catch(() => null) : Promise.resolve(null);
    Promise.all([read(url), autoUrl === url ? Promise.resolve(null) : read(autoUrl)])
      .then(([receipt, automatic]) => {
        if (profileDisposed || profileUrl !== url || autoProfileUrl !== autoUrl) return;
        if (automatic?.auto) lastAutoWeights = automatic.auto.proposed;
        showProfile(receipt);
      });
  }

  function syncBodyResult(next) {
    const current = next.outputs?.find(output => output.node === 3023)?.files?.[0];
    if (completedFit && current?.url && completedFit !== current.url && next.run?.status === "done") {
      status.textContent = "Body fit complete. Run Stage 5 to refine the face.";
      completedFit = null;
    } else if (completedFit && ["error","stopped"].includes(next.run?.status)) {
      status.textContent = next.run?.error || "The body fit did not finish.";
      completedFit = null;
    }
  }

  const editNative = el("button", { type: "button", class: "btn" }, "Open MPFB in Blender");
  const applyNative = el("button", { type: "button", class: "btn btn-primary" }, "Apply saved MPFB body");
  const useStock = el("button", { type: "button", class: "btn" }, "Use stock body");
  const nativeMode = el("span", { class: "muted small" });
  const missing = el("p", { class: "muted" }, "No fitted or source mesh was found.");
  const modelCaption = el("p", { class: "muted small", role: "status" });
  const manualHint = el("p", { class: "muted small", role: "status" });
  let stage, item, currentModel, referenceUrl;
  let saving = false;


  function refreshGates() {
    const state = getState();
    const blocked = saving || !catalog || catalogError || !item?.editable || !referenceUrl || state.run?.active ||
      runGate(state) || state.route?.guards?.[stage?.number];
    auto.disabled = Boolean(blocked);
    openingToggle.disabled = Boolean(blocked);
    const native = stage?.inputs?.find(input => input.title === MPFB_PROJECT_TITLE);
    const nativeBusy = saving || state.run?.active || !native?.editable || state.viewedCharacter || state.advisorActive;
    editNative.disabled = Boolean(nativeBusy);
    applyNative.disabled = useStock.disabled = Boolean(blocked || nativeBusy);
    // Editing a draft only needs an open project, not a completed fit or a rendered mesh.
    const manualLocked = saving || !catalog || !item?.editable || !state.character || state.viewedCharacter ||
      state.advisorActive || state.run?.active;
    const fitBlocked = Boolean(blocked || nativeBusy || state.route?.blocked);
    const hasDraft = profileDraft.size > 0;
    const validDraft = Array.from(profileCells.values()).every(({input}) => input.validity.valid);
    applyBody.disabled = Boolean(manualLocked || fitBlocked || !hasDraft || !validDraft);
    for (const {input, range} of profileCells.values()) input.disabled = range.disabled = Boolean(manualLocked);
    manualHint.textContent = manualLocked ? "Open the project and wait for any active run to finish before editing." :
      !hasDraft ? "Enter a native weight (-1 to 1) or move a slider. You can edit without a fitted result." :
      !validDraft ? "Enter a weight from -1 to 1 in steps of 0.01." :
      fitBlocked ? "Draft entered. Body fitting is unavailable until the stage inputs and ComfyUI are ready." :
      "Draft entered. Apply saves these values and runs this stage only.";
    let savedManual = false;
    try { savedManual = Object.keys(JSON.parse(item?.value || "{}").mpfb_profile || {}).length > 0; } catch {}
    useStock.hidden = !native?.value && !savedManual;
    nativeMode.textContent = native?.value ? "Using the saved MPFB body" : "Using the stock MPFB body";
  }

  async function clearLegacyStretch() {
    const previous = JSON.parse(item?.value || "{}");
    if (!Object.keys(previous).length) return;
    const {ok, data} = await api("/api/character/input", {
      method: "POST", body: { stage: stage.number, node: item.node, value: "{}" },
    });
    if (!ok || !data?.ok) throw new Error(data?.error || "Could not clear the earlier body stretch.");
  }

  async function saveProfileInput(profile, operation="manual") {
    const {ok, data} = await api("/api/character/input", {
      method: "POST", body: { stage: stage.number, node: item.node, value: JSON.stringify({ mpfb_profile: profile, mpfb_operation: operation, local_inner_opening: openingToggle.checked }) },
    });
    if (!ok || !data?.ok) throw new Error(data?.error || "Could not save the MPFB values.");
  }

  applyBody.addEventListener("click", async () => {
    saving = true;
    refreshGates();
    try {
      const current = manualProfile();
      const values = Object.fromEntries(Array.from(profileDraft, ([key, value]) => [key, Number(value)]));
      const previousFit = stage.outputs?.find(output => output.node === 3023)?.files?.[0]?.url;
      await saveProfileInput({...current, ...values});
      status.textContent = "Applying the native MPFB targets to the body.";
      const started = await actions.startRun(stage.number, "one");
      if (!started) throw new Error("Values saved, but body fit did not start. Review the run status and retry Apply.");
      completedFit = previousFit || "(first fitted result)";
      profileDraft.clear();
      requestRefresh();
    } catch (error) {
      status.textContent = error.message;
    } finally {
      saving = false;
      refreshGates();
    }
  });

  async function nativeAction(action, captureProfile = false) {
    saving = true;
    refreshGates();
    try {
      if (action !== "open") await clearLegacyStretch();
      if (captureProfile) await saveProfileInput({});
      const {ok, data} = await api("/api/character/mpfb", {
        method: "POST", body: { action, character: getState().character?.folder },
      });
      if (!ok || !data?.ok) throw new Error(data?.error || "Could not use the MPFB editor.");
      if (action === "open") {
        status.textContent = data.alreadyOpen
          ? "The MPFB editor is already open."
          : "Blender opened. Use the MPFB Model panel, then save the file.";
      } else {
        status.textContent = "Rebuilding this stage with the selected MPFB body.";
        await actions.startRun(stage.number, "one");
        profileDraft.clear();
        for (const {input} of profileCells.values()) input.value = "";
        requestRefresh();
      }
    } catch (error) {
      status.textContent = error.message;
    } finally {
      saving = false;
      refreshGates();
    }
  }

  editNative.addEventListener("click", () => nativeAction("open"));
  applyNative.addEventListener("click", () => nativeAction("use"));
  useStock.addEventListener("click", () => nativeAction("stock"));
  auto.addEventListener("click", async()=>{
    saving=true;refreshGates();
    try{
      const changes=Object.fromEntries(Array.from(profileDraft,([k,v])=>[k,Number(v)]));
      if([...profileCells.values()].some(({input})=>!input.validity.valid))throw new Error("Correct the out-of-range MPFB edits first.");
      await saveProfileInput({...manualProfile(),...changes},"auto");
      status.textContent="Detecting front and side pose, aligning height and joint angles, then fitting body sliders.";
      if(!await actions.startRun(stage.number,"one"))throw new Error("Auto Adjust did not start.");
      profileDraft.clear();requestRefresh();
    }catch(error){status.textContent=error.message;}
    finally{saving=false;refreshGates();}
  });

  function loadModel() {
    const node = 3023;
    const fitted = stage?.outputs?.find(item => item.node === node)?.files?.[0];
    const stock = stage?.fitStockMesh;
    const file = fitted?.url ? fitted : stock;
    viewer.el.hidden = !file?.url;
    missing.hidden = Boolean(file?.url);
    modelCaption.textContent = fitted?.url ? "Fitted body geometry" :
      stock?.url ? "Stock MPFB body preview. No fitted result yet; sliders edit manual targets." : "";
    const url = fitted?.url ? savedMeshUrl(stage, fitted) : stock?.url;
    if (currentModel === url) return;
    currentModel = url;
    if (url) viewer.setModels({ body: url }).then(syncOverlay).catch(() => {});
    else {viewer.reset(); syncOverlay();}
  }

  const controls = el("div", { class: "align-controls stage8-settings" }, [
    el("h3", {}, "Fit mesh to reference"),
    el("div", { class: "align-buttons" }, [editNative, applyNative, auto, useStock, nativeMode]),
    el("label", {}, [openingToggle, " Refine inner-leg opening after native fit (Auto only)"]),
    openingInfo,
    el("p", { class: "muted small" }, "In Blender, open the sidebar with N, then MPFB > Model > Eyes. Use the eye spacing, height and size targets. Save before applying the edited body."),
    status,
    el("details", { class: "mpfb-body-controls", open: true }, [
      el("summary", {}, "Summary MPFB values"), valuesNote, autoNote, profileTable, detailed, posePanel, applyBody, manualHint, depthNote,
    ]),
  ]);
  const preview = el("div", { class: "stage8-preview" }, [
    el("div", { class: "align-head" }, [
      el("h3", {}, "Mesh preview"),
      el("span", {class:"muted small"}, "Painted preview is in Stage 6."),
    ]),
    el("div", { class: "mesh-fit-overlay-controls" }, [
      el("label", {}, [greenToggle, " Green reference behind mesh"]), greenNote,
      el("label", {}, [overlayToggle, " Fitted outline on reference"]),
      el("label", {title:"Gold vertical offsets and cyan height guides share the same body-height scale."},
        [guideToggle, " Comparison guides (horizontal + vertical)"]),
      el("label", {}, ["Opacity", opacity, opacityValue]),
    ]),
    el("div", {class:"align-buttons", role:"group", "aria-label":"Mesh camera mode"},
      [inspectCamera, compareCamera, resetCamera]),
    cameraHint, modelCaption,
    el("div", { class: "align-stage stage8-live-view" }, [viewer.el, missing]),
  ]);
  root.append(el("div", {class: "stage8-workspace"}, [controls, preview]),
    el("details", {class:"stage8-source-reference", open:false}, [
      el("summary", {}, "Original front reference"), reference,
    ]));

  return {
    el: root,
    update(next) {
      stage = next;
      item = meshFitInput(next);
      if (openingChoice === null) {
        try { openingToggle.checked = JSON.parse(item?.value || "{}").local_inner_opening !== false; }
        catch { openingToggle.checked = true; }
      }
      readProfile(next);
      syncManual();
      syncBodyResult(next);
      updateGreenSources();
      const nextOverlay = next.outputs?.find(output => output.node === 6717)?.files?.[0]?.url;
      if (overlayUrl !== nextOverlay) {
        overlayUrl = nextOverlay;
        if (overlayUrl) overlayImage.src = overlayUrl;
        else overlayImage.removeAttribute("src");
      }
      syncOverlay();
      const file = next.inputs?.find(input => input.kind === "image" && input.from?.stage === 61 && input.from?.node === 7123)?.file;
      if (referenceUrl !== file?.url || !reference.childElementCount) {
        referenceUrl = file?.url;
        reference.replaceChildren(el("h4", {}, "Front reference"),
          referenceUrl ? renderImageFile(referenceUrl, file.name) : noFile());
      }
      loadModel();
      refreshGates();
    },
    refreshGates,
    dispose() {
      profileDisposed = true;
      backingGeneration++;
      observer.disconnect();
      viewer.dispose();
    },
  };
}

/** The Alignment panel of a stage (kept per character and stage, so the viewer survives re-renders). */
function alignPanelFor(folder, stage) {
  const key = `${folder || ""}|${stage.number}`;
  let panel = alignPanels.get(key);
  if (!panel) {
    panel = meshFitInput(stage) ? createMeshFitPanel() : createAlignPanel({
      api,
      startRun: (n, mode) => actions.startRun(n, mode),
      onChanged: () => requestRefresh(),
    });
    alignPanels.set(key, panel);
  }
  panel.update(stage);
  return panel.el;
}

/** Disposes the panels of stages that are no longer shown (another character, a removed stage). */
function pruneAlignPanels(stages, folder) {
  const keep = new Set(stages.filter((s) => s.align || meshFitInput(s)).map((s) => `${folder || ""}|${s.number}`));
  for (const [key, panel] of alignPanels) {
    if (!keep.has(key)) {
      panel.dispose();
      alignPanels.delete(key);
    }
  }
}

function savedMeshUrl(stage, file) {
  const published = stage.run?.namedOutputs?.find(out => out.source === file.name);
  const revision = JSON.stringify([published?.sha256 || "", stage.run?.promptId || "",
    stage.run?.finished || "", file.modified || "", file.size || ""]);
  const url = new URL(file.url, window.location.origin);
  url.searchParams.set("revision", revision);
  return url.pathname + url.search;
}

function savedStageMeshes(stage, folder) {
  const seen = new Set();
  const candidates = [];
  for (const output of stage.outputs || []) {
    if (output.kind !== "model") continue;
    for (const [slot, file] of (output.files || []).entries()) {
      // Never use INPUT, stock, earlier-stage or loose Comfy previews for this panel.
      const path = String(file.name || "");
      const match = /^Stage([0-9]+)\/[^/].*[.]glb$/i.exec(path);
      if (!match || Number(match[1]) !== stage.number || file.exists === false || seen.has(file.url)) continue;
      if (!folder || !file.url?.startsWith("/files/character/") ||
          path.split("/").some(part => part === "." || part === "..")) continue;
      try {
        if (decodeURIComponent(file.url) !== "/files/character/" + folder + "/" + path) continue;
      } catch { continue; }
      seen.add(file.url);
      candidates.push({key: JSON.stringify([output.node, slot]), label: baseName(path),
        title: output.title || "Saved mesh", primary: /Save3D/.test(output.nodeType || ""),
        url: savedMeshUrl(stage, file)});
    }
  }
  return candidates.sort((a, b) => Number(b.primary) - Number(a.primary));
}

function hasSavedMeshPanel(stage) {
  return stage.outputs?.some(output => output.kind === "model" &&
    (/\bSave3D/.test(output.nodeType || "") || output.files?.some(file => /[.]glb$/i.test(file.name))));
}

function createSavedMeshPanel() {
  const picker = el("select", {"aria-label": "Saved mesh output"});
  const resetCamera = el("button", {class:"btn btn-sm", type:"button"}, "Reset camera");
  const caption = el("div", {class:"muted small"});
  const status = el("div", {class:"muted align-placeholder", role:"status"});
  const canvas = el("div", {class:"align-stage stage8-live-view"}, status);
  const root = el("section", {class:"stage8-preview saved-mesh-preview", "aria-label":"Mesh preview"}, [
    el("div", {class:"align-head"}, [el("h3", {}, "Mesh preview"), resetCamera]),
    picker, caption, canvas,
  ]);
  let viewer = null, wanted = null, current = null, releases = null;
  let options = [], selectedKey = null, optionSignature = null, visible = false;
  let lastView = "Front", closeUp = false;
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    window.clearTimeout(releases);
    if (visible) updateViewer();
    else if (viewer) releases = window.setTimeout(releaseViewer, 400);
  }, {rootMargin:"120px 0px"});
  observer.observe(root);

  function releaseViewer() {
    if (viewer) {
      lastView = viewer.currentView();
      closeUp = viewer.isCloseUp();
      viewer.dispose();
      viewer.el.remove();
      viewer = null;
    }
    current = null;
    status.hidden = false;
    resetCamera.disabled = true;
  }

  function updateViewer() {
    caption.textContent = wanted ? wanted.title.replace(/^OUTPUT\s*:\s*/i, "") + " · " + wanted.label : "";
    if (!wanted) releaseViewer();
    status.textContent = wanted ? "Scroll to the preview to load the saved 3D model." : "No GLB saved for this stage yet.";
    if (!wanted || !visible || !root.isConnected) return;
    if (!viewer) {
      viewer = createViewer3D({toolbar:true, closeUp:true, animations:true, frameMargin:0.14});
      viewer.setView(lastView);
      viewer.setCloseUp(closeUp);
      canvas.prepend(viewer.el);
    }
    resetCamera.disabled = false;
    status.hidden = true;
    if (current === wanted.url) return;
    current = wanted.url;
    viewer.setModels({model:current}).catch(() => {}); // shared viewer displays the actual error
  }
  resetCamera.addEventListener("click", () => {
    viewer?.setCloseUp(false);
    viewer?.setView("Front");
  });
  picker.addEventListener("change", () => {
    selectedKey = picker.value;
    wanted = options.find(option => option.key === selectedKey) || null;
    updateViewer();
  });
  return {
    el:root,
    update(stage, folder) {
      options = savedStageMeshes(stage, folder);
      wanted = options.find(option => option.key === selectedKey) || options[0] || null;
      selectedKey = wanted?.key || null;
      const signature = JSON.stringify(options.map(({key, label}) => [key, label]));
      if (signature !== optionSignature) {
        picker.replaceChildren(...options.map(({key, label}) => new Option(label, key)));
        optionSignature = signature;
      }
      picker.hidden = options.length < 2;
      if (selectedKey !== null) picker.value = selectedKey;
      updateViewer();
    },
    dispose() {
      observer.disconnect();
      window.clearTimeout(releases);
      releaseViewer();
    },
  };
}

function savedMeshPanelKey(folder, stage) {
  return JSON.stringify([folder, section, stage.number]);
}

function savedMeshPanelFor(folder, stage) {
  const key = savedMeshPanelKey(folder, stage);
  if (!savedMeshPanels.has(key)) savedMeshPanels.set(key, createSavedMeshPanel());
  const panel = savedMeshPanels.get(key);
  panel.update(stage, folder);
  return panel.el;
}

function pruneSavedMeshPanels(stages, folder) {
  const keep = new Set(stages.filter(stage => !meshFitInput(stage) && hasSavedMeshPanel(stage))
    .map(stage => savedMeshPanelKey(folder, stage)));
  for (const [key, panel] of savedMeshPanels) if (!keep.has(key)) {
    panel.dispose();
    savedMeshPanels.delete(key);
  }
}

function setStageExpanded(card, expanded) {
  const body = card.querySelector(".stage-body");
  const toggle = card.querySelector(".stage-toggle");
  body.hidden = !expanded;
  toggle.setAttribute("aria-expanded", String(expanded));
  toggle.textContent = expanded ? "Hide details" : "Show details";
  toggle.setAttribute("aria-label", `${expanded ? "Hide" : "Show"} details for ${stageCaption(card.dataset.stage)}`);
  card.dataset.collapsed = String(!expanded);
  expandedStages.set(`${getState().character?.folder || ""}|${card.dataset.stage}`, expanded);
}

function jumpToStage(number) {
  const card = document.getElementById(`stage-${number}`);
  if (!card) return;
  setStageExpanded(card, true);
  const toolbar = document.querySelector(".runbar");
  const offset = Math.min(toolbar.getBoundingClientRect().height, window.innerHeight - 150) + 24;
  window.scrollTo({ top: card.getBoundingClientRect().top + window.scrollY - offset, behavior: "instant" });
  card.querySelector(".card-title").focus({ preventScroll: true });
  for (const link of stageNav.querySelectorAll("a")) {
    if (Number(link.dataset.stageLink) === number) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}

function renderStageNav(stages) {
  if (outfitSetNav) {
    const setSteps = [
      ["Full Outfit Set - Shared Master Reference", "1. Full-set reference"],
      ["Outfit Part Subworkflow - Qwen Extraction", "2. Extract parts"],
      ["Outfit Part Subworkflow - Refine Isolated References", "3. Refine parts"],
      ["Outfit Part Subworkflow - Six Views Per Part", "4. Six views per part"],
    ];
    const found = setSteps.flatMap(([name, label]) => {
      const stage = stages.find(item => (item.title || "").endsWith(name));
      if (!stage) return [];
      const button = el("button", { class: "btn btn-sm", type: "button",
        title: stage.title, "data-outfit-stage": stage.number }, label);
      button.addEventListener("click", () => jumpToStage(stage.number));
      return [button];
    });
    outfitSetNav.hidden = found.length === 0;
    outfitSetNav.replaceChildren(...(found.length ? [
      el("p", { class: "small muted" }, "Full outfit set · review each step before continuing"),
      el("div", { class: "pipeline-tools" }, found),
    ] : []));
  }
  stageNav.replaceChildren(...stages.map(stage => {
    const name = cleanStageTitle(stage.title || `Stage ${stage.number}`);
    const link = el("a", { href: `#stage-${stage.number}`, "data-stage-link": stage.number, title: stage.title || name }, [
      el("span", { class: "pipeline-number", title: `ID ${stage.number}` },
        getState().route?.displayStages?.[stage.number] ?? stage.number),
      el("span", { class: "pipeline-name" }, name),
      el("span", { class: "pipeline-state", "aria-hidden": "true" }),
    ]);
    link.addEventListener("click", event => { event.preventDefault(); jumpToStage(stage.number); });
    return link;
  }));
  stageObserver?.disconnect();
  stageObserver = new IntersectionObserver(entries => {
    const visible = entries.filter(entry => entry.isIntersecting).sort((a,b) => a.boundingClientRect.top - b.boundingClientRect.top);
    if (!visible.length) return;
    const number = visible[0].target.dataset.stage;
    for (const link of stageNav.querySelectorAll("a")) {
      if (link.dataset.stageLink === number) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  }, { rootMargin: "-220px 0px -40% 0px" });
  for (const card of stagesEl.querySelectorAll(".card")) stageObserver.observe(card);
}

function cleanStageTitle(title) {
  return title.replace(/^\s*(?:stage|step|aşama)\s*(?:\d+\s*[:.\-]?|:)\s*/iu, "");
}

function renderPromptInputs(stage, folder) {
  const prompts = (stage.promptInputs || []).filter(prompt => typeof prompt.key === "string");
  if (!prompts.length) return null;
  const tab = section;
  const shared = prompts.every(p => p.saveToJson);
  const canEdit = shared || Boolean(folder);
  return el("section", {class:"workflow-prompt-panel", "aria-label":"Workflow prompts"}, [
    el("h3", {class:"col-title"}, "Workflow prompts"),
    el("p", {class:"muted small"}, shared
      ? "Save to the workflow JSON for all characters. Existing results are unchanged."
      : folder ? "Save edits to this project only. Restore returns a field to the ComfyUI default. Existing results are unchanged."
      : "Open a project to save prompt edits; the ComfyUI defaults are shown here."),
    el("div", {class:"workflow-prompt-grid"}, prompts.map(prompt => {
      const key = "prompt:" + tab + ":" + stage.number + ":" + prompt.key;
      const draftKey = (shared ? "workflow" : folder) + "|" + key;
      const ta = el("textarea", {class:"editor-input", rows:"6", maxlength:"24000",
        spellcheck:"false", "aria-label":prompt.label, "data-editor":key, disabled:!canEdit});
      ta.value = drafts.has(draftKey) ? drafts.get(draftKey) : prompt.text;
      const save = el("button", {class:"btn btn-sm", type:"button"}, shared ? "Save to JSON" : "Save to project");
      const restore = el("button", {class:"btn btn-sm", type:"button"}, shared ? "Discard unsaved edits" : "Restore workflow default");
      const loadLegacy = shared && typeof prompt.legacyProjectText === "string"
        ? el("button", {class:"btn btn-sm", type:"button", title:"Loads previous project text as an unsaved draft."}, "Load old project text")
        : null;
      const state = el("span", {class:"editor-status", role:"status"}, "");
      let baseline = prompt.text, overridden = prompt.overridden, saving = false;
      function controls() {
        save.disabled = !canEdit || saving || ta.value === baseline;
        restore.disabled = !canEdit || saving || (!overridden && ta.value === baseline);
        if (loadLegacy) loadLegacy.disabled = saving;
      }
      async function persist(value) {
        if (saving) return;
        saving = true; controls(); ta.disabled = true;
        state.textContent = "Saving...";
        try {
          const {ok, data} = await api("/api/character/prompt", {method:"POST",
            body:{folder,tab,stage:stage.number,key:prompt.key,value,expected:baseline,overridden}});
          if (!ok || !data?.ok) throw new Error(data?.error || "Could not save this prompt.");
          baseline = data.text; overridden = data.overridden;
          ta.value = baseline; drafts.delete(draftKey);
          const pending = {tone:"ok",text:shared
            ? (data.applied ? "Saved to JSON." : "Saved to JSON; waiting for ComfyUI to refresh.")
            : overridden ? "Saved to project." : "Workflow default restored."};
          editorStatus.set(draftKey,pending);
          state.textContent = pending.text; state.dataset.tone = pending.tone;
          requestRefresh();
        } catch (error) {
          state.textContent = error.message; state.dataset.tone = "error";
        } finally {
          saving = false; ta.disabled = !canEdit; controls();
        }
      }
      ta.addEventListener("input", () => {
        if (ta.value === baseline) drafts.delete(draftKey);
        else drafts.set(draftKey,ta.value);
        editorStatus.delete(draftKey);
        state.textContent = ""; controls();
      });
      loadLegacy?.addEventListener("click", () => {
        ta.value = prompt.legacyProjectText;
        ta.dispatchEvent(new Event("input", {bubbles:true}));
      });
      save.addEventListener("click", () => persist(ta.value));
      restore.addEventListener("click", () => {
        if (overridden) persist(null);
        else { ta.value = baseline; drafts.delete(draftKey); controls(); }
      });
      ta.addEventListener("keydown", event => {
        if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !save.disabled) {
          event.preventDefault(); persist(ta.value);
        }
      });
      const feedback = editorStatus.get(draftKey);
      if (feedback) { state.textContent = feedback.text; state.dataset.tone = feedback.tone; }
      controls();
      return el("div", {class:"workflow-prompt"}, [el("h4", {}, prompt.label),ta,
        el("div", {class:"editor-actions"}, [save,restore,loadLegacy,state])]);
    })),
  ]);
}

function renderStage(stage, folder) {
  const n = stage.number;
  const problems = Array.isArray(stage.problems) ? stage.problems : [];
  const inputs = Array.isArray(stage.inputs) ? stage.inputs : [];
  const outputs = Array.isArray(stage.outputs) ? stage.outputs : [];
  const masks = outputs.filter(output => /depth silhouette mask$/i.test(output.title || ""));

  const chip = el("span", { class: "chip chip--idle", "data-chip": String(n) }, "Not run");
  const runBtn = el("button", { class: "btn btn-sm", type: "button", "data-run": "one" }, "Run");
  const fromBtn = el("button", { class: "btn btn-sm", type: "button", "data-run": "from" }, "Run from here");
  const pauseBtn = el("button", { class: "btn btn-sm", type: "button", "data-stage-pause": String(n) }, "Pause");
  const stopBtn = el("button", { class: "btn btn-sm btn-danger", type: "button", "data-stage-stop": String(n) }, "Stop");
  runBtn.addEventListener("click", () => actions.startRun(n, "one"));
  fromBtn.addEventListener("click", () => actions.startRun(n, "from"));
  pauseBtn.addEventListener("click", () => actions.pauseRun(!getState().run?.paused));
  stopBtn.addEventListener("click", () => actions.stopStage(n));

  const meshFit = meshFitInput(stage);
  const alignEl = stage.align || meshFit ? alignPanelFor(folder, stage) : null;
  const stageMeshEl = !meshFit && hasSavedMeshPanel(stage) ? savedMeshPanelFor(folder, stage) : null;
  const fitReview = meshFit && outputs.find(output => output.node === 3026 && output.files?.length);

  const expanded = expandedStages.get(`${folder || ""}|${n}`) !== false;
  const toggle = el("button", { class: "btn btn-sm stage-toggle", type: "button", "aria-expanded": String(expanded), "aria-controls": `stage-body-${n}`, "aria-label": `${expanded ? "Hide" : "Show"} details for ${stageCaption(n)}` }, expanded ? "Hide details" : "Show details");
  toggle.addEventListener("click", () => setStageExpanded(toggle.closest(".card"), toggle.getAttribute("aria-expanded") !== "true"));
  return el("article", { class: "card", "data-stage": n, id: `stage-${n}`, "data-collapsed": String(!expanded) }, [
    el("header", { class: "card-head" }, [
      el("div", { class: "card-title-row" }, [
        el("span", { class: "badge stage-position" }, stageCaption(n)),
        getState().route?.displayStages?.[n] != null ?
          el("span", { class: "stage-technical-id", title: "Stable workflow ID" }, `ID ${n}`) : null,
        el("h2", { class: "card-title", tabindex: "-1" }, cleanStageTitle(stage.title || `Stage ${n}`)),
        el("div", { class: "card-actions" }, [chip, runBtn, fromBtn, pauseBtn, stopBtn, toggle]),
      ]),
      el("details", { class: "card-workflow" }, [
        el("summary", {}, "Workflow details"),
        el("div", { class: "card-meta" }, [
          el("span", { class: "mono" }, stage.file || "No file"),
          el("span", {}, `modified ${fmtTime(stage.modified)}`),
        ]),
      ]),
    ]),
    renderStageError(stage),
    problems.length ? renderProblems(problems) : null,
    el("div", { class: "stage-body", id: `stage-body-${n}`, hidden: !expanded }, [
      alignEl,
      stageMeshEl,
      fitReview ? el("section", { class: "stage-fit-rulers" }, [
        renderOutput(fitReview),
        el("a", { class: "link", href: fitReview.files[0].url, target: "_blank", rel: "noopener" }, "Open full-resolution comparison"),
      ]) : null,
      el("div", { class: "columns" }, [
        renderColumn("Inputs", inputs.filter(item => ![MESH_FIT_TITLE, MPFB_PROJECT_TITLE].includes(item.title)), "input", stage, folder),
        renderColumn("Outputs", outputs.filter(output => output !== fitReview && !masks.includes(output)), "output", stage, folder),
      ]),
      renderNamedOutputs(stage),
      renderPromptInputs(stage, folder),
      masks.length ? el("details", { class: "card-workflow" }, [
        el("summary", {}, "Technical outputs: depth masks"),
        renderColumn("Depth masks", masks, "output", stage, folder),
      ]) : null,
    ]),
  ]);
}

/* ---------- Gates and live status (patch in place, no rebuild) ---------- */

let lastData = null;
let api = null;
let actions = { startRun() {}, pauseRun() {}, stopStage() {} };
let lastJson = null;
let inFlight = false;
let pending = false;
let active = false;

function updateGates() {
  const s = getState();
  const gate = runGate(s) || s.route?.blocked || s.route?.assetBlocked;
  for (const btn of stagesEl.querySelectorAll("[data-run]")) {
    const number = Number(btn.closest("[data-stage]").dataset.stage);
    const selected = !s.advisorActive && !s.viewedCharacter && s.run?.active && (s.run.executing === number || (s.run.pending || []).includes(number));
    btn.disabled = Boolean(gate || s.route?.guards?.[number]) || (btn.dataset.run === "one" && selected);
    btn.hidden = btn.dataset.run === "one" && selected;
    if (btn.dataset.run === "one") btn.textContent = selected
      ? (s.run.executing === number ? "Running" : "Queued") : s.run?.active ? "Queue" : "Run";
    else btn.textContent = s.run?.active ? "Queue from here" : "Run from here";
    if (btn.dataset.run === "from") btn.hidden = Boolean(s.route?.manual) || number === s.route?.ids.at(-1);
    const hint = btn.dataset.run === "from" ? "Run this stage and the remaining stages in this selection" : "Run only this stage";
    btn.title = gate || s.route?.guards?.[number] || hint;
  }
  for (const btn of stagesEl.querySelectorAll("[data-stage-pause], [data-stage-stop]")) {
    const number = Number(btn.dataset.stagePause || btn.dataset.stageStop);
    const selected = s.run?.active && (s.run.executing === number || (s.run.pending || []).includes(number));
    btn.disabled = !selected || Boolean(s.run?.stopping);
    btn.hidden = !selected;
    if (btn.hasAttribute("data-stage-pause")) {
      btn.textContent = s.run?.paused ? "Resume" : "Pause";
      btn.title = "Pause the queue after the current stage finishes; Resume continues it.";
    } else {
      btn.title = s.run?.executing === number ? "Stop this stage and pause the remaining queue" : "Remove this stage from the queue";
    }
  }
  const hasCharacter = Boolean(s.character);
  for (const wrap of stagesEl.querySelectorAll("[data-editor-wrap]")) {
    const ta = wrap.querySelector("textarea");
    const saveBtn = wrap.querySelector("[data-save]");
    const saving = wrap.querySelector(".editor-status")?.dataset.tone === "saving";
    ta.disabled = !hasCharacter;
    ta.title = hasCharacter ? "" : "Create or open a character to edit this text.";
    const dirty = ta.value !== ta.dataset.serverValue;
    saveBtn.disabled = !hasCharacter || !dirty || saving;
  }
}

function updateChips() {
  let completed = 0;
  for (const link of stageNav.querySelectorAll("[data-stage-link]")) {
    const number = Number(link.dataset.stageLink);
    const view = stageView(number);
    const chip = chipText(view);
    link.dataset.status = view.status || "idle";
    link.setAttribute("aria-label", `${stageCaption(number)}: ${link.title}. ${chip.text}`);
    if (view.status === "done") completed++;
  }
  const total = stageNav.children.length;
  pipelineSummary.textContent = `${completed} of ${total} stages complete`;
  const current = (getState().viewedCharacter || getState().advisorActive) ? null : getState().run?.executing;
  focusStageBtn.hidden = !current;
  focusStageBtn.disabled = !current;
  focusStageBtn.textContent = current ? `Go to ${stageCaption(current)}` : "No stage running";
  for (const chip of stagesEl.querySelectorAll("[data-chip]")) {
    const c = chipText(stageView(Number(chip.dataset.chip)));
    if (chip.textContent !== c.text) chip.textContent = c.text;
    const cls = `chip ${c.cls}`;
    if (chip.className !== cls) chip.className = cls;
  }
}

/* ---------- Refresh ---------- */

function setNotice(message) {
  if (!message) {
    noticeEl.hidden = true;
    noticeEl.textContent = "";
    return;
  }
  noticeEl.hidden = false;
  noticeEl.textContent = message;
}

function captureFocus() {
  const a = document.activeElement;
  if (a && a.tagName === "TEXTAREA" && a.dataset.editor && stagesEl.contains(a)) {
    return { key: a.dataset.editor, start: a.selectionStart, end: a.selectionEnd };
  }
  return null;
}

function restoreFocus(saved) {
  if (!saved) return;
  const ta = stagesEl.querySelector(`textarea[data-editor="${saved.key}"]`);
  if (!ta || ta.disabled) return;
  ta.focus({ preventScroll: true });
  try {
    ta.setSelectionRange(saved.start, saved.end);
  } catch (err) {
    /* selection not supported here: leave the caret where the browser puts it */
  }
}

// Each connected route starts from the actual deliverable. Follow only the
// file handoffs declared by the generated workflow, including shared inputs.
const products = {
  creation: [
    ["Basic character", [65,28], "Create and paint the bald base character. No hair, role clothing or accessories are generated here."],
    ["Qwen turnaround and profiles", [61], "Generate the Stage 2 Qwen turnaround and prepare its four mesh-fitting references."],
  ],
  tryon: [
    ["Fit a clothing set", [31], "Fit saved garments to the open character from Stage 30. The base mesh stays unchanged."],
    ["Fit and review movement", [32], "Try the outfit on the saved character and review the fit in motion."],
    ["Try a saved jacket", [39], "Use the open project's saved jacket and web character."],
    ["Try cap, pouch and belt", [53], "Use saved accessories and the saved web character."],
  ],
  export: [
    ["Assemble and optimize", [34], "Fit the selected wardrobe to the Stage 30 character, then optimize the dressed GLB."],
    ["Optimize saved fitting", [34], "Reuse the open project's Stage 31 assembly."],
    ["Equipped Ranger", [115], "Optimize the fixed Ranger hood and jacket assembly. Check the saved input.", true],
  ],
  clothes: [
    ["Tunic, trousers and boots", [14,15,16], "Design and paint three separate garments from one outfit reference."],
    ["Tunic", [14], "Creates the painted tunic mesh."],
    ["Trousers", [15], "Creates the painted trousers mesh."],
    ["Boot", [16], "Creates the painted boot for mirrored fitting."],
    ["Ranger jacket", [38], "Creates the painted jacket from the Ranger reference."],
  ],
  armor: [
    ["Paladin · fitted cuirass", [71,72,74,77,81], "Check each saved input, especially the rigid plate and body at Stage 81. These steps use fixed files.", true],
    ["Guard · brigandine mesh", [54,55,56], "Reconstructs the brigandine geometry from saved references. This branch ends before paint.", true],
  ],
  hair: [
    ["Hair creation and fitting", [30], "Use the saved bald base image to create a separate hair asset, then optionally fit it to the saved base mesh."],
    ["Separate painted hair", [18], "Create the hair asset without fitting it to the body."],
  ],
  headwear: [
    ["Guard · open helmet", [96,99,101,103,104], "Uses registered views and a saved character for the final fit.", true],
    ["Wizard · wide-brim hat", [86,87,89,90,92,94], "Uses the measured brim and lining, then a saved head fit.", true],
    ["Ranger · cloth hood", [107,109,110,113,114], "Fits the painted hood to a saved jacket character.", true],
    ["Townsfolk · linen cap", [46], "Creates the separate painted cap."],
  ],
  accessories: [
    ["Townsfolk · belt and pouch set", [47,52], "Creates a painted waist belt and pouch as separate meshes."],
    ["Waist belt", [52], "Creates the painted waist belt."],
    ["Belt pouch", [47], "Creates the painted leather pouch."],
  ],
};
const displayTitles = {
  1: "Create the base character in T-pose", 60: "Generate four Qwen body views",
  65: "Extract albedo from front, left and back",
  61: "Split front, left, back and right references", 2: "Extract head, hair and body",
  121: "Design the clothing set", 122: "Optimize the assembled web GLB",
  3: "Prepare tunic views", 4: "Prepare trouser views", 5: "Prepare boot views",
  6: "Prepare head views", 7: "Design the hair and prepare views",
  9: "Build the tunic", 10: "Build the trousers", 11: "Build the boot",
  12: "Build the head", 13: "Build the hair", 14: "Paint the tunic",
  15: "Paint the trousers", 16: "Paint the boot", 17: "Paint the head",
  18: "Paint the hair", 19: "Paint the body", 20: "Fit hair to the head",
  21: "Join head and body", 22: "Rig the character", 23: "Fit the wardrobe",
  24: "Review motion", 25: "Prepare the short-haired T-pose reference", 26: "Fit body proportions and stance",
  27: "Prepare matching body views", 28: "Paint the intact head and body",
  30: "Fit painted hair to the painted character", 31: "Fit the wardrobe",
  32: "Review motion", 33: "Export full-quality GLB", 34: "Export web GLB",
  36: "Prepare jacket views", 37: "Build the jacket", 38: "Paint the jacket", 39: "Fit the jacket",
  35: "Generate the jacket reference", 54: "Create the brigandine reference",
  55: "Prepare brigandine views", 56: "Reconstruct the brigandine",
  71: "Prepare cuirass views", 72: "Reconstruct the cuirass", 74: "Check the lower rim",
  77: "Paint the silver plate", 81: "Fit the cuirass to the body",
  86: "Prepare hat views", 87: "Reconstruct the hat", 89: "Check the brim",
  90: "Prepare the lining", 92: "Paint the hat", 94: "Fit the hat for web export",
  96: "Prepare the helmet front", 99: "Correct the rear and underside", 101: "Build the helmet rim",
  103: "Paint the helmet", 104: "Fit the helmet and check motion",
  107: "Prepare the hood reference", 109: "Prepare hood views", 110: "Reconstruct the hood",
  113: "Paint the hood", 114: "Fit the hood and check motion",
};
const wardrobe = document.getElementById("wardrobe-select");
const outfitChoices = new Map();
wardrobe.addEventListener("change", () => {
  outfitChoices.set(lastData.character?.folder, wardrobe.value);
  renderSelection();
});
const picker = document.getElementById("product-select");
const destination = document.getElementById("product-output");
const routeNote = document.getElementById("product-note");
const assetNameChoice = document.getElementById("asset-name-choice");
const assetNameField = document.getElementById("asset-name");
const assetNameDrafts = new Map();
const assetNameExamples = {
  hair:"Hair Type Short Pixie Cut", clothes:"Town Guard Tunic", armor:"Paladin Cuirass",
  headwear:"Wizard Wide Brim Hat", accessories:"Leather Belt Pouch",
};
function readAssetName(selectedFolder, tab, product) {
  const required = Object.hasOwn(assetNameExamples, tab);
  assetNameChoice.hidden = !required;
  if (!required) return {};
  const assetKey = JSON.stringify([selectedFolder, tab, product]);
  assetNameField.disabled = !selectedFolder;
  assetNameField.placeholder = assetNameExamples[tab];
  const saved = lastData.character?.assetNames?.[tab]?.[product] || "";
  assetNameField.value = assetNameDrafts.get(assetKey) ?? saved;
  const assetName = assetNameField.value.trim();
  return {assetKey, assetProduct:product, assetName, assetBlocked:assetName ? "" : "Enter an asset name for this design."};
}
assetNameField.addEventListener("input", () => {
  const route = getState().route;
  if (!route?.assetKey || assetNameChoice.hidden) return;
  const assetName = assetNameField.value.trim();
  assetNameDrafts.set(route.assetKey, assetNameField.value);
  const assetBlocked = assetName ? "" : "Enter an asset name for this design.";
  routeNote.textContent = route.blocked || assetBlocked || route.note;
  setState({route:{...route, assetName, assetBlocked}});
  updateGates();
});
let section = "creation";
const productKeys = new Map();
function selectSection(name) {
  section = name;
  const options = products[name] || [];
  picker.replaceChildren(...options.map(([label], i) => new Option(label, String(i))));
  let saved = productKeys.get(name);
  try { saved ??= localStorage.getItem("studio.intact." + name); } catch {}
  picker.value = options[saved] ? saved : "0";
  document.getElementById("product-bar").hidden = name === "testing";
  document.querySelector(".pipeline-heading").textContent = name === "testing" ? "All stages" : "Selected stages";
  document.getElementById("advisor-queue").hidden = name !== "testing" && !getState().advisorActive;
  renderSelection();
}
function renderSelection() {
  if (!lastData) return;
  const pane = lastData.tabs?.[section];
  if (!pane) return;
  renderMaster(pane);
  const testing = section === "testing";
  const paneIds = new Set(pane.stages.map(s => s.number));
  const [label, targets, note, manual] = products[section]?.[picker.value] || ["Testing", [], "", false];
  const byId = new Map([...lastData.stages, ...(lastData.tabs?.hair?.stages || []), ...pane.stages].map(stage => [stage.number, stage]));
  const wanted = new Set();
  let invalid = Boolean(pane.error) || (!testing && !targets.length);
  function visit(id) {
    if (wanted.has(id) || !paneIds.has(id)) return;
    const stage = byId.get(id);
    if (!stage) { invalid = true; return; }
    wanted.add(id);
    for (const input of stage.inputs || []) if (input.from?.stage) visit(input.from.stage);
  }
  const fitting = section === "tryon" || section === "export";
  const final = targets.at(-1);
  const optimizeOnly = section === "export" && picker.value === "1";
  const useSet = fitting && !optimizeOnly && [31,32,34].includes(final);
  const folder = lastData.character?.folder;
  const asset = readAssetName(folder, section, picker.value);
  const sets = lastData.wardrobes || [];
  const choice = outfitChoices.get(folder) || folder;
  wardrobe.replaceChildren(new Option("Choose a saved set", ""), ...sets.map(w => new Option(w.name, w.folder)));
  wardrobe.value = sets.some(w => w.folder === choice) ? choice : "";
  const selected = sets.find(w => w.folder === wardrobe.value);
  document.getElementById("wardrobe-choice").hidden = !useSet;
  const ready = id => byId.get(id)?.run?.status === "done" &&
    byId.get(id).outputs.some(o => o.kind === "model" && o.files?.some(f => f.exists !== false && /[.]glb$/i.test(f.name)));
  let blocked = "";
  if (fitting) {
    if (useSet && !selected) blocked = "Choose a painted set or build one in Clothing Sets first.";
    if (useSet) {
      wanted.add(31);
      if (!ready(30)) blocked = "Fit the saved hair in Hair Creation first (ID 30).";
    } else if (optimizeOnly && !ready(31)) blocked = "Save a Stage 31 fitting in Try On first.";
    else if ([39,53].includes(final) && byId.get(final)?.inputs.some(i => i.from && !i.file?.exists))
      blocked = "This fitting needs the saved meshes listed below.";
    wanted.add(final);
    if ([...wanted].some(id => !byId.has(id))) invalid = true;
  } else {
    targets.forEach(visit);
    if (section === "creation" && picker.value === "0") {
      pane.stages.filter(stage => stage.automaticStageId && stage.outputs?.length).forEach(stage => visit(stage.number));
    }
  }
  if (!testing && targets.some(id => !paneIds.has(id))) invalid = true;
  const stages = testing ? pane.stages : invalid ? [] : pane.stages.filter(s => wanted.has(s.number))
    .map(s => ({...s, title:displayTitles[s.number] || s.title}));
  if (section === "creation") {
    // The older interactive aligner expects separate Stage 5 and 6 loaders.
    for (const stage of stages) stage.align = null;
  }
  if (useSet) {
    for (const stage of stages) if (stage.number === 31) {
      stage.inputs = stage.inputs.map(i => [14,15,16].includes(i.from?.stage)
        ? {...i, file:selected?.files[i.from.stage], outfitName:selected?.name} : i);
    }
  }
  const ids = stages.map(s => s.number);
  const displayStages = ["creation", "hair"].includes(section) ? Object.fromEntries(ids.map((id,index) => [id,index+1])) : null;
  const describe = id => stageCaption(id, {displayStages});
  const mode = document.getElementById("product-mode");
  mode.textContent = manual ? "Saved inputs · run individually" : "Linked stages";
  if (fitting && !manual) mode.textContent = blocked ? "Needs saved inputs" : "Using saved meshes";
  mode.classList.toggle("manual", Boolean(manual || blocked));
  const surfaceNote = invalid ? "This selection is missing stages in this tab’s workflow." : note;
  routeNote.textContent = blocked || asset.assetBlocked || surfaceNote;
  const outputs = manual ? targets.slice(-1) : targets;
  destination.parentElement.querySelectorAll(".extra-output").forEach(b => b.remove());
  destination.textContent = outputs[0] != null ? describe(outputs[0]) : "View final stage";
  for (const id of outputs.slice(1).reverse()) {
    const button = el("button", {class:"btn btn-sm extra-output", type:"button"}, describe(id));
    button.disabled = invalid;
    button.onclick = () => jumpToStage(id);
    destination.after(button);
  }
  destination.disabled = invalid;
  destination.onclick = () => jumpToStage(manual ? targets.at(-1) : targets[0]);
  const guards = {};
  const outdated = [];
  for (const stage of stages) {
    const previous=stage.inputs.find(i=>i.previousReference && i.from?.stage);
    if (previous) {
      const id=previous.from.stage;
      guards[stage.number]=`Run ${describe(id)} first to regenerate the reference.`;
      if (!outdated.includes(id)) outdated.push(id);
    }
  }
  if (selected && useSet) {
    const fit = byId.get(31);
    if ((fit?.run?.wardrobeSource || folder) !== selected.folder) {
      for (const id of [32,34]) if (wanted.has(id)) guards[id] = "Fit the selected clothing set first.";
      if (fit) {
        const card = stages.find(s => s.number === fit.number);
        outdated.push(fit.number);
        card.outputs = card.outputs.map(o => ({...o, files:[], note:"Run the fit to preview this selection."}));
      }
    }
  }
  if (fitting) for (const stage of stages) {
    const missing = stage.inputs.find(i => i.from && wanted.has(i.from.stage) &&
      (!i.file?.exists || !ready(i.from.stage)));
    if (missing) guards[stage.number] = `Finish ${describe(missing.from.stage)} first.`;
  }
  setState({route: {testing, tab:section, ids, displayStages, manual, label, master:pane.master, folder, blocked, guards, outdated,
    note:surfaceNote, ...asset, wardrobe:useSet ? selected?.folder : null}});
  renderAll({...lastData, stages},lastData.character?.folder || null);
  updateGates();
  updateChips();
}
picker.addEventListener("change", () => {
  productKeys.set(section,picker.value);
  try { localStorage.setItem("studio.intact." + section,picker.value); } catch {}
  renderSelection();
});
 
function renderAll(data, folder) {
  const focus = captureFocus();
  const scrollY = window.scrollY;
  pruneSavedMeshPanels(data.stages, folder);
  if (!data.stages.length) {
    stagesEl.replaceChildren(
      el("div", { class: "empty" }, `No stages found in ${data.folder || "the workflows folder"}.`),
    );
  } else {
    stagesEl.replaceChildren(...data.stages.map((stage) => renderStage(stage, folder)));
  }
  renderStageNav(data.stages);
  restoreFocus(focus);
  window.scrollTo(window.scrollX, scrollY);
  pruneAlignPanels(data.stages, folder);
}

function renderMaster(data) {
  masterEl.replaceChildren(
    data.master && !data.error
      ? el("a", {href:"/files/workflow/" + encodeURIComponent(section), download:data.master,
                 title:"Download this tab’s ComfyUI workflow"}, data.master)
      : el("strong", {}, data.master || "No workflow"),
    document.createTextNode(` · modified ${fmtTime(data.masterModified)}`),
  );
  masterEl.title = data.folder || "";
}

function viewFile(folder, path, kind = "other") {
  if (typeof path !== "string" || !/^Stage[0-9]+\//i.test(path)
      || path.split("/").some(p => p === "." || p === "..")) return null;
  return { name: path, kind, exists: true,
    url: "/files/character/" + [folder, ...path.split("/")].map(encodeURIComponent).join("/") };
}

function stagesForView(data, view, manifest) {
  const rec = manifest.stages || {};
  const files = entries => (entries || []).map(x => viewFile(view.folder, x.file, x.kind)).filter(Boolean);
  return { ...data, character: view, stages: data.stages.map(stage => {
    const run = rec[stage.number] || null;
    const saved = run?.outputs || {};
    const outputs = stage.outputs.map(item => {
      const preview = (run?.previews || []).find(x => String(x.node) === String(item.node));
      const list = preview
        ? (preview.saved || []).map(path => viewFile(view.folder, path, "model")).filter(Boolean)
        : files(saved[item.node]);
      return { ...item, files: list, count: list.length, note: list.length ? null : item.note };
    });
    for (const [node, items] of Object.entries(saved)) {
      if (outputs.some(x => String(x.node) === node)) continue;
      const list = files(items);
      if (list.length) outputs.push({ node, title: "Saved output", kind: list[0].kind,
        files: list, count: list.length });
    }
    const inputs = stage.inputs.map(item => {
      const source = item.from;
      if (!source && item.file) return item;
      const sourceRecord = source && rec[source.stage];
      const passed = sourceRecord && sourceRecord.draftCheck?.valid !== false && sourceRecord.sheetCheck?.valid !== false;
      const entries = passed ? sourceRecord.outputs?.[source.node] : null;
      const selected = entries?.find(x => x.slot === source.slot) || entries?.[0];
      const value = manifest.inputs?.[stage.number]?.[item.node] ?? run?.inputsUsed?.[item.node] ?? null;
      return { ...item, value, file: selected ? viewFile(view.folder, selected.file, selected.kind) : null, editable: false };
    });
    return { ...stage, run, inputs, outputs, align: null };
  }) };
}

async function refresh() {
  if (inFlight) {
    pending = true;
    return;
  }
  inFlight = true;
  refreshBtn.disabled = true;
  try {
    const view = getState().viewedCharacter;
    let { ok, status, data } = await api("/api/stages");
    if (!ok || !data || !Array.isArray(data.stages)) {
      throw new Error((data && data.error) || `Could not read the stages (HTTP ${status}).`);
    }
    if (view) {
      const file = await api("/files/character/" + encodeURIComponent(view.folder) + "/character.json");
      if (getState().viewedCharacter !== view) return;
      if (!file.ok || file.data?.folder !== view.folder) throw new Error("Could not load the selected character.");
      const panes = Object.fromEntries(Object.entries(data.tabs || {}).map(([key, pane]) =>
        [key, stagesForView(pane, view, file.data)]));
      data = {...stagesForView(data, view, file.data), tabs:panes};
    }
    if (getState().viewedCharacter !== view) return;
    setNotice(view ? "Viewing " + view.name + " without changing the running job." : data.error ? `Workflow problem: ${data.error}` : "");

    const character = data.character && data.character.folder
      ? { folder: data.character.folder, name: data.character.name || data.character.folder }
      : null;
    const current = getState().character;
    if (!view && (character ? character.folder : null) !== (current ? current.folder : null)) {
      setState({ character });
    }

    const json = JSON.stringify(data);
    if (json !== lastJson) {
      lastJson = json;
      lastData = data;
      renderSelection();
    }
    updateGates();
    updateChips();
    updatedEl.textContent = `Updated ${fmtClock(new Date())} · auto-refresh every ${REFRESH_MS / 1000} s`;
  } catch (err) {
    const message = err.unreachable
      ? "Server not reachable. The stages shown are the last ones loaded."
      : err.message;
    setNotice(message);
  } finally {
    inFlight = false;
    refreshBtn.disabled = false;
    if (pending) {
      pending = false;
      refresh();
    }
  }
}

function requestRefresh() {
  refresh();
}

export function initCreation({ api: apiFn, actions: actionFns }) {
  api = apiFn;
  actions = actionFns;

  refreshBtn.addEventListener("click", () => refresh());
  focusStageBtn.addEventListener("click", () => {
    const n = getState().run?.executing;
    if (n && !document.getElementById("stage-" + n)) document.getElementById("tab-testing").click();
    jumpToStage(n);
  });
  document.getElementById("expand-stages").addEventListener("click", () => {
    for (const card of stagesEl.querySelectorAll(".card")) setStageExpanded(card, true);
  });
  document.getElementById("collapse-stages").addEventListener("click", () => {
    for (const card of stagesEl.querySelectorAll(".card")) setStageExpanded(card, false);
  });
  // A 3D view must not close when the user drags to orbit it: only the backdrop or Close closes it.
  overlay.addEventListener("click", (event) => {
    if (!overlay3d.hidden && event.target !== overlay && event.target !== overlayClose) return;
    closeOverlay();
  });
  overlayClose.addEventListener("click", closeOverlay);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeOverlay();
  });

  let lastFolder = NO_FOLDER;
  let lastRunKey = null;
  let lastViewed = null;
  subscribe((s) => {
    const folder = s.viewedCharacter?.folder || s.character?.folder || null;
    const folderChanged = folder !== lastFolder || lastViewed !== s.viewedCharacter;
    lastViewed = s.viewedCharacter;
    const runChanged = s.runKey !== lastRunKey;
    lastFolder = folder;
    lastRunKey = s.runKey;
    if ((folderChanged || runChanged) && active) requestRefresh();
    updateGates();
    updateChips();
    for (const panel of alignPanels.values()) panel.refreshGates();
  });

  setInterval(() => {
    if (active) refresh();
  }, REFRESH_MS);
  setInterval(updateChips, 1000);

  return {
    refresh,
    setActive(on, name) {
      active = Boolean(on);
      if (active) { selectSection(name); refresh(); }
      else {
        pruneSavedMeshPanels([], null);
        closeOverlay();
      }
    },
  };
}
