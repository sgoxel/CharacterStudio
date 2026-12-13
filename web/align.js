import { getState, runGate } from "/web/store.js";
import { createViewer3D } from "/web/viewer3d.js";
import { createCompare } from "/web/compare.js";

/*
 * Stage 7 "Alignment" panel: the head and body GLBs from Stages 5 and 6 in a 3D viewer, the manual
 * adjustment (X, Y, Z in mm and Size in %), saving those values and merging them with Stage 7.
 * Contract: API3.md and API4.md (per-axis sizes). The transform below is the one the server uses
 * (csv2/reference/align_core.py `final_transform`). "Compare with reference" (API4) shows the Stage 3 reference
 * view next to the same model; see compare.js, which gets the same transform through its placement callback.
 */

function applyBodyProfile(root, profile) {
  const key=JSON.stringify(profile || null);
  root.updateMatrixWorld(true);
  root.traverse(mesh => {
    if (!mesh.isMesh) return;
    let geometry=mesh.geometry;
    if (!geometry.userData.csBodyOriginal) {
      if (!profile) return;
      geometry=mesh.geometry=geometry.clone();
      const p=geometry.attributes.position, original=new Float32Array(p.count*3);
      for(let i=0;i<p.count;i++){original[i*3]=p.getX(i);original[i*3+1]=p.getY(i);original[i*3+2]=p.getZ(i);}
      geometry.userData.csBodyOriginal=original;
    }
    if (geometry.userData.csBodyKey===key) return;
    const p=geometry.attributes.position, original=geometry.userData.csBodyOriginal;
    const m=mesh.matrixWorld.elements, inverse=mesh.matrixWorld.clone().invert().elements;
    const levels=profile?.y, sections=profile?.sections;
    for(let i=0;i<p.count;i++){
      const x=original[i*3], y=original[i*3+1], z=original[i*3+2];
      if(!profile){p.setXYZ(i,x,y,z);continue;}
      const wx=m[0]*x+m[4]*y+m[8]*z+m[12], wy=m[1]*x+m[5]*y+m[9]*z+m[13], wz=m[2]*x+m[6]*y+m[10]*z+m[14];
      const u=Math.max(0,Math.min(levels.length-1,(wy-levels[0])/(levels.at(-1)-levels[0])*(levels.length-1)));
      const a=Math.min(Math.floor(u),levels.length-2), t=u-a, v=sections[a], next=sections[a+1];
      const sx=v[0]+(next[0]-v[0])*t, dx=v[1]+(next[1]-v[1])*t, sz=v[2]+(next[2]-v[2])*t, dz=v[3]+(next[3]-v[3])*t;
      const ox=wx*sx+dx, oz=wz*sz+dz;
      p.setXYZ(i,inverse[0]*ox+inverse[4]*wy+inverse[8]*oz+inverse[12],inverse[1]*ox+inverse[5]*wy+inverse[9]*oz+inverse[13],inverse[2]*ox+inverse[6]*wy+inverse[10]*oz+inverse[14]);
    }
    p.needsUpdate=true; geometry.computeBoundingBox();geometry.computeBoundingSphere();geometry.userData.csBodyKey=key;
  });
}

const DEFAULTS = { x: 0, y: 0, z: 0, scale: 100, width: 100, height: 100, depth: 100 };
const AXES = ["width", "height", "depth"];
const CONTROLS = [
  { key: "x", label: "X (mm)", hint: "left / right", field: "xyz" },
  { key: "y", label: "Y (mm)", hint: "down / up", field: "xyz" },
  { key: "z", label: "Z (mm)", hint: "back / forward", field: "xyz" },
  { key: "scale", label: "Size (%)", hint: "all axes", field: "scale" },
  { key: "width", label: "Width (%)", hint: "left / right size", field: "axis" },
  { key: "height", label: "Height (%)", hint: "crown / chin size", field: "axis" },
  { key: "depth", label: "Depth (%)", hint: "front / back size", field: "axis" },
];
const FALLBACK_RANGES = { xyz: [-500, 500, 0.5], scale: [50, 200, 0.1], axis: [50, 200, 0.1] };

/** Per-axis scale of the auto placement; an older record has only the scalar scale (API4). */
function autoScales(auto) {
  const xyz = Array.isArray(auto.scaleXYZ) && auto.scaleXYZ.length === 3 ? auto.scaleXYZ : null;
  return xyz ? xyz.map(Number) : [auto.scale, auto.scale, auto.scale];
}

/**
 * Final placement of the head for the given adjustment (API3.md, API4.md). Per axis i (x, y, z):
 *   k_i = (size / 100) * (axis_i / 100)      S_i = scaleXYZ_i * k_i      T_i = k_i * translation_i + (1 - k_i) * pivot_i + move_i * unitsPerMm
 * Returns { scale: [Sx, Sy, Sz], position: [Tx, Ty, Tz] }. The viewer and the Compare view both use this function.
 */
export function headTransform(auto, values) {
  const base = autoScales(auto);
  const size = values.scale / 100;
  const axis = [values.width ?? 100, values.height ?? 100, values.depth ?? 100];
  const offset = [values.x, values.y, values.z];
  const k = [0, 1, 2].map((i) => size * (axis[i] / 100));
  const scale = [0, 1, 2].map((i) => base[i] * k[i]);
  const position = [0, 1, 2].map((i) =>
    k[i] * auto.translation[i] + (1 - k[i]) * auto.pivot[i] + offset[i] * auto.unitsPerMm);
  return { scale, position };
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of [].concat(children)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const KEYS = ["x", "y", "z", "scale", ...AXES];

function normalize(values) {
  const v = values || {};
  const out = {};
  for (const key of KEYS) {
    const fallback = DEFAULTS[key];
    out[key] = Number.isFinite(+v[key]) && v[key] !== null && v[key] !== "" ? +v[key] : fallback;
  }
  return out;
}

const same = (a, b) => KEYS.every((k) => Math.abs(a[k] - b[k]) < 1e-9);
const fmt = (v) => String(Math.round(v * 10) / 10);
/** "head silhouette front 90 %, side 88 %" from auto.silhouettes (the overall head and hair fit), or "" when absent. */
function silhouetteText(silhouettes) {
  if (!silhouettes) return "";
  const parts = [];
  if (Number.isFinite(silhouettes.front?.iou)) parts.push(`front ${Math.round(silhouettes.front.iou * 100)} %`);
  if (Number.isFinite(silhouettes.side?.iou)) parts.push(`side ${Math.round(silhouettes.side.iou * 100)} %`);
  return parts.length ? `head silhouette ${parts.join(", ")}` : "";
}

/** "x 0 mm, y 0 mm, z 0 mm, size 100%" and each axis that is not 100 %, e.g. "width 120%". */
const describe = (v) => {
  const axes = AXES.filter((k) => v[k] !== 100).map((k) => `${k} ${fmt(v[k])}%`);
  return [`x ${fmt(v.x)} mm`, `y ${fmt(v.y)} mm`, `z ${fmt(v.z)} mm`, `size ${fmt(v.scale)}%`, ...axes].join(", ");
};

export function createAlignPanel({ api, startRun, onChanged }) {
  const viewer = createViewer3D({ toolbar: true, closeUp: true });
  // The live head placement (the same S and T as the viewer) gives the model side of the landmark guides.
  const compare = createCompare({
    viewer,
    placement: () => (align?.auto ? headTransform(align.auto, local) : null),
  });
  let align = null; // the stage's align block (API3.md item 4)
  let tab = "3d"; // "3d" (the viewer with its own camera) or "compare" (reference and model side by side)
  let stageNumber = null;
  let local = { ...DEFAULTS }; // what the controls show (the live preview)
  let server = { ...DEFAULTS }; // the saved override (align.saved)
  let mode = "live"; // "live" (head + body, adjustable) or "merged"
  let saving = false;
  let statusTone = "";
  let statusOverride = ""; // a save or load message until the next change
  let modelKey = null; // head/body/merged urls and auto; a change reloads the models
  let shown = null; // what the viewer currently shows
  let generation = 0;
  let disposed = false;

  const root = el("section", { class: "align", "aria-label": "Head and body alignment" });

  const liveButton = el("button", { type: "button", "aria-pressed": "true" }, "Head + body (live)");
  const mergedButton = el("button", { type: "button", "aria-pressed": "false" }, "Merged result");
  liveButton.addEventListener("click", () => setMode("live"));
  mergedButton.addEventListener("click", () => setMode("merged"));
  const head = el("div", { class: "align-head" }, [
    el("div", { class: "align-title" }, [
      el("h3", {}, "Alignment"),
      el("p", {}, "Head and body from Stages 5 and 6, merged by this stage."),
    ]),
    el("div", { class: "segmented", role: "group", "aria-label": "Show" }, [liveButton, mergedButton]),
  ]);

  const placeholderText = el("p", { class: "align-placeholder-text" });
  const placeholderButton = el("button", { class: "btn btn-primary btn-sm", type: "button" }, "Run Stage 7 once");
  placeholderButton.addEventListener("click", () => startRun(stageNumber, "one"));
  const placeholder = el("div", { class: "align-placeholder", hidden: true }, [placeholderText, placeholderButton]);
  const tab3dButton = el("button", { type: "button", "aria-pressed": "true" }, "3D view");
  const tabCompareButton = el("button", { type: "button", "aria-pressed": "false" }, "Compare with reference");
  tab3dButton.addEventListener("click", () => setTab("3d"));
  tabCompareButton.addEventListener("click", () => setTab("compare"));
  const tabs = el("div", { class: "segmented align-tabs", role: "group", "aria-label": "View" }, [tab3dButton, tabCompareButton]);
  const stage = el("div", { class: "align-stage" }, [viewer.el, compare.el, placeholder]);
  const view = el("div", { class: "align-view" }, [tabs, stage]);

  const rows = {};
  const rowsEl = el("div", { class: "align-rows" });
  for (const c of CONTROLS) {
    const range = el("input", { type: "range", class: "align-range", "aria-label": `${c.label} slider` });
    const number = el("input", { type: "number", class: "align-number", "aria-label": `${c.label} value`, inputmode: "decimal" });
    const row = el("div", { class: "align-row", "data-key": c.key }, [
      el("div", { class: "align-label" }, [el("span", {}, c.label), el("span", { class: "muted small" }, c.hint)]),
      range,
      number,
    ]);
    rows[c.key] = { def: c, range, number, row };
    range.addEventListener("input", () => setLocal(c.key, Number(range.value)));
    number.addEventListener("input", () => {
      const v = Number(number.value);
      if (number.value !== "" && Number.isFinite(v) && v >= rangeOf(c)[0] && v <= rangeOf(c)[1]) setLocal(c.key, v);
    });
    number.addEventListener("change", () => {
      const [low, high] = rangeOf(c);
      const v = Number(number.value);
      setLocal(c.key, Number.isFinite(v) ? Math.min(high, Math.max(low, v)) : local[c.key]);
      syncRows();
    });
    rowsEl.append(row);
  }

  const autoButton = el("button", { class: "btn", type: "button", title: "Clears the manual adjustment" }, "Auto Align");
  const saveButton = el("button", { class: "btn", type: "button" }, "Save values");
  const applyButton = el("button", { class: "btn btn-primary", type: "button" }, "Apply & merge");
  autoButton.addEventListener("click", () => {
    local = { ...DEFAULTS };
    statusOverride = "";
    syncRows();
    applyHead();
    renderControls();
  });
  saveButton.addEventListener("click", () => save());
  applyButton.addEventListener("click", () => applyAndMerge());

  const statusEl = el("p", { class: "align-status", role: "status" });
  const warningEl = el("p", { class: "align-warning", role: "note", hidden: true });
  const controls = el("div", { class: "align-controls" }, [
    rowsEl,
    el("div", { class: "align-buttons" }, [autoButton, saveButton, applyButton]),
    statusEl,
    warningEl,
  ]);

  const body = el("div", { class: "align-body" }, [view, controls]);
  root.append(head, body);

  /** [low, high, step] of a control: from align.ranges (API3.md), else the server's defaults. */
  function limitsOf(c) {
    const ranges = align?.ranges || {};
    return ranges[c.field] || FALLBACK_RANGES[c.field];
  }

  function rangeOf(c) {
    const [low, high] = limitsOf(c);
    return [low, high];
  }

  function stepOf(c) {
    return limitsOf(c)[2] ?? 0.1;
  }

  function isDirty() {
    return !same(local, server);
  }

  function setLocal(key, value) {
    if (!Number.isFinite(value)) return;
    local[key] = value;
    statusOverride = "";
    syncRows();
    applyHead();
    renderControls();
  }

  function syncRows() {
    for (const c of CONTROLS) {
      const { range, number, row } = rows[c.key];
      const [low, high] = rangeOf(c);
      range.min = low;
      range.max = high;
      range.step = stepOf(c);
      number.min = low;
      number.max = high;
      number.step = stepOf(c);
      if (document.activeElement !== range) range.value = String(local[c.key]);
      if (document.activeElement !== number) number.value = String(local[c.key]);
      row.dataset.changed = String(local[c.key] !== server[c.key]);
    }
  }

  /** Places the head in the viewer with the same math as the server (no drawing, no status). */
  function placeHead() {
    const part = viewer.part("head");
    if (!part || !align?.auto) return;
    const body = viewer.part("body");
    const bodyTransform = align.auto.bodyTransform;
    if (body) {
      body.scale.fromArray(bodyTransform?.scale || [1, 1, 1]);
      body.position.fromArray(bodyTransform?.position || [0, 0, 0]);
      body.updateMatrixWorld(true);
      applyBodyProfile(body, align.auto.bodyProfile);
    }
    const t = headTransform(align.auto, local);
    part.scale.set(t.scale[0], t.scale[1], t.scale[2]);
    part.position.set(t.position[0], t.position[1], t.position[2]);
    part.updateMatrixWorld(true);
  }

  /** Live preview: places the head and redraws (no server call). The camera refits only if the head leaves the frame. */
  function applyHead() {
    placeHead();
    if (compare.isActive()) {
      compare.refresh();
      renderStatus();
      return;
    }
    if (viewer.isCloseUp()) viewer.fit();
    else viewer.keepInView("head");
    renderStatus();
  }

  function renderStatus() {
    if (!align) return;
    let text = "";
    let tone = "";
    const a = align.auto;
    if (!getState().character) {
      text = "Create or open a character to adjust the placement.";
    } else if (mode === "merged") {
      const applied = align.applied ? normalize(align.applied) : null;
      text = applied
        ? `Merged file from the last Stage ${stageNumber} run (${describe(applied)}). Switch to Head + body (live) to adjust the placement.`
        : `Merged file from the last Stage ${stageNumber} run.`;
    } else if (!align.head || !align.body) {
      text = "Stages 5 and 6 must be done first.";
    } else if (!a) {
      text = "No automatic placement yet. The controls unlock after the first Stage " + stageNumber + " run.";
    } else {
      const face = a.landmarks ? `face fit error ${fmt(a.landmarks.rmsMm)} mm` : "head outline";
      const silhouette = silhouetteText(a.silhouettes);
      const side = silhouette || (a.side ? `side fit ${Math.round(a.side.iou * 100)}%` : "no side reference");
      const dirty = isDirty();
      text = same(local, DEFAULTS)
        ? `Automatic placement (${face}; ${side})`
        : `Adjusted: ${describe(local)}`;
      text += dirty ? " · not saved" : "";
      if (align.applied && !same(normalize(align.applied), server)) {
        text += ` · the merged file was made with ${describe(normalize(align.applied))}; Apply & merge to update it.`;
      }
    }
    if (statusOverride) {
      text = statusOverride;
      tone = statusTone;
    }
    statusEl.textContent = text;
    if (tone) statusEl.dataset.tone = tone;
    else delete statusEl.dataset.tone;
    warningEl.textContent = align?.auto?.warning || "";
    warningEl.hidden = !align?.auto?.warning || mode === "merged";
  }

  function gates() {
    const s = getState();
    return {
      hasCharacter: Boolean(s.character),
      runActive: Boolean(s.run && s.run.active),
      runBlock: runGate(s),
    };
  }

  function renderControls() {
    if (!align) return;
    const g = gates();
    const hasAuto = Boolean(align.auto);
    const editable = hasAuto && g.hasCharacter;
    for (const c of CONTROLS) {
      rows[c.key].range.disabled = !editable;
      rows[c.key].number.disabled = !editable;
    }
    autoButton.disabled = !editable;
    saveButton.disabled = !g.hasCharacter || g.runActive || !isDirty() || saving;
    saveButton.title = g.runActive ? "A run is active." : "";
    applyButton.disabled = Boolean(g.runBlock) || !hasAuto || saving || !g.hasCharacter;
    applyButton.title = g.runBlock || (isDirty() ? "Save the values, then run Stage 7" : "Run Stage 7 with the saved values");
    placeholderButton.disabled = Boolean(g.runBlock);
    placeholderButton.title = g.runBlock || "";
    liveButton.setAttribute("aria-pressed", String(mode === "live"));
    mergedButton.setAttribute("aria-pressed", String(mode === "merged"));
    mergedButton.disabled = !align.merged;
    mergedButton.title = align.merged ? "" : "No merged file yet. Run Stage 7 first.";
    syncRows();
  }

  function setMode(next) {
    if (next === "merged" && !align?.merged) return;
    mode = next;
    statusOverride = "";
    renderView(false);
    renderControls();
    applyHead();
  }

  /** What the viewer should show now, or null with the reason for the placeholder. */
  function wanted() {
    if (!getState().character) return { reason: "Create or open a character first." };
    if (mode === "merged") {
      return align.merged ? { models: { merged: align.merged.url } } : { reason: "No merged file yet. Run Stage 7 first." };
    }
    if (!align.head || !align.body) return { reason: "Stages 5 and 6 must be done first." };
    if (!align.auto) return { reason: `Run Stage ${stageNumber} once to compute the automatic placement.`, runButton: true };
    return { models: { head: align.head.url, body: align.body.url } };
  }

  /** Puts the viewer element in the 3D view (the stage) or in the compare pane (the model side of the comparison). */
  function placeViewer(comparing) {
    const target = comparing ? compare.modelSlot : stage;
    if (viewer.el.parentNode === target) return;
    if (comparing) target.append(viewer.el);
    else target.insertBefore(viewer.el, placeholder);
  }

  function setCompare(comparing) {
    compare.show(comparing);
    if (comparing && !compare.isActive()) compare.activate();
    else if (!comparing && compare.isActive()) compare.deactivate();
  }

  function syncTabButtons() {
    tab3dButton.setAttribute("aria-pressed", String(tab === "3d"));
    tabCompareButton.setAttribute("aria-pressed", String(tab === "compare"));
  }

  function setTab(next) {
    if (next === tab || disposed) return;
    tab = next;
    statusOverride = "";
    renderView(false);
    renderControls();
    applyHead();
  }

  function renderView(force) {
    if (disposed) return;
    const want = wanted();
    const comparing = tab === "compare" && Boolean(want.models);
    syncTabButtons();
    if (!want.models) {
      viewer.el.hidden = true;
      setCompare(false);
      placeholder.hidden = false;
      placeholderText.textContent = want.reason;
      placeholderButton.hidden = !want.runButton;
      shown = null;
      return;
    }
    viewer.el.hidden = false;
    placeholder.hidden = true;
    placeViewer(comparing);
    setCompare(comparing);
    const key = JSON.stringify(want.models);
    if (!force && key === shown) return;
    if (force) {
      viewer.reset();
      compare.modelsChanged();
    }
    shown = key;
    const gen = ++generation;
    // The head is placed before the camera is framed, so the first view already fits head and body.
    viewer.setModels(want.models, { beforeFit: placeHead }).then(() => {
      if (gen !== generation || disposed) return;
      statusOverride = "";
      compare.refresh();
      renderStatus();
    }, (err) => {
      if (gen !== generation) return;
      statusOverride = `Could not load the 3D file (${err?.message || "error"}). Save the stage again or refresh the page.`;
      statusTone = "error";
      renderStatus();
    });
  }

  /** Called with the stage (with its align block) each time the stages are rendered. */
  function update(stage) {
    if (disposed) return;
    stageNumber = stage.number;
    const next = stage.align;
    align = next;
    compare.setCalibration({ auto: next.auto || null, references: next.references || null, stage: stage.number });
    const savedNow = normalize(next.saved);
    if (!same(savedNow, server)) {
      const dirty = isDirty();
      server = savedNow;
      if (!dirty) local = { ...savedNow };
    }
    if (!getState().character) mode = "live";
    if (mode === "merged" && !next.merged) mode = "live";
    const nextKey = JSON.stringify([next.head?.url, next.body?.url, next.merged?.url, next.auto]);
    const force = nextKey !== modelKey;
    modelKey = nextKey;
    if (force) statusOverride = "";
    renderView(force);
    renderControls();
    applyHead();
  }

  async function save() {
    const s = getState();
    if (!s.character || saving) return false;
    saving = true;
    statusOverride = "Saving…";
    statusTone = "";
    renderControls();
    renderStatus();
    try {
      const values = normalize(local);
      const { ok, status, data } = await api("/api/character/align", {
        method: "POST",
        body: { stage: stageNumber, node: align.node, values },
      });
      if (!ok || !data || !data.ok) {
        throw new Error((data && data.error) || `Save failed (HTTP ${status}).`);
      }
      server = normalize(data.values || values);
      statusOverride = "Saved.";
      statusTone = "ok";
      return true;
    } catch (err) {
      statusOverride = err.unreachable ? "Server not reachable." : err.message;
      statusTone = "error";
      return false;
    } finally {
      saving = false;
      renderControls();
      renderStatus();
      if (onChanged) onChanged();
    }
  }

  async function applyAndMerge() {
    if (isDirty()) {
      const saved = await save();
      if (!saved) return;
    }
    startRun(stageNumber, "one");
  }

  /** Store changes (run started or finished, ComfyUI state, character) only change the buttons. */
  function refreshGates() {
    if (disposed || !align) return;
    renderControls();
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    compare.dispose();
    viewer.dispose();
  }

  renderStatus();
  return { el: root, update, refreshGates, dispose, get disposed() { return disposed; } };
}
