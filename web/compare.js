/*
 * Stage 7 "Compare with reference" (API4). Left: the Stage 3 reference view (front or side) drawn on a canvas at its
 * calibrated place. Right: the 3D model (the shared viewer, orthographic camera). Both panels use one world-to-screen
 * scale and centre, so wheel zoom, drag pan, Full body / Head and Match view move both together.
 *
 *   screen x = W/2 + sign * (h - cx) * scale       h = x (front) or z (side)
 *   screen y = H/2 - (y - cy) * scale
 *   reference pixel (U, V) -> world: h = H0 + sign * (U - U0) * w,  y = Y0 + (V0 - V) * w   (w = worldPerPx)
 * so the reference is drawn with uniform scale k = w * scale at e = W/2 - U0*k + sign*(H0 - cx)*scale and
 * f = H/2 - (Y0 - cy)*scale - V0*k (no stretching).
 *
 * Guides (front view, when auto.landmarks.points exists): for Eye, Nose tip, Mouth and Chin a dashed line at the
 * reference height (cyan) and at the model height (orange, the head's live transform: x = Sx * mesh_x + Tx,
 * y = Sy * mesh_y + Ty, API4 per-axis sizes), with dots at the landmark x, y and the signed gap in mm =
 * (model_y - reference_y) / auto.unitsPerMm. Side view, or no landmarks: one movable guide line. Both: a dashed
 * centre line and a 50 mm ruler at the left edge.
 *
 *   const compare = createCompare({ viewer, placement: () => ({ scale: [Sx, Sy, Sz], position: [Tx, Ty, Tz] }) | null });
 *   compare.modelSlot receives the viewer element; compare.el is placed by the page.
 *   compare.setCalibration({ auto, references, stage }); compare.activate() / deactivate(); compare.refresh().
 */

const VIEW_ORDER = ["front", "side"];
const VIEW_NAMES = { front: "Front", side: "Side" };
const LANDMARK_ROWS = [
  { label: "Eye", names: ["eye_l", "eye_r"] },
  { label: "Nose tip", names: ["nose_tip"] },
  { label: "Mouth", names: ["lip_center"] },
  { label: "Chin", names: ["chin"] },
];
const KNOCK_LOW = 200; // overlay: a pixel whose darkest channel is above KNOCK_HIGH is transparent (white paper)
const KNOCK_HIGH = 246;
const LABEL_ROOM = 15; // CSS px a landmark label needs above the previous one
const GUIDE_HIT = 8; // CSS px from the movable guide where a drag moves it instead of panning
const ZOOM_MIN = 0.2; // relative to Fit (the whole figure)
const ZOOM_MAX = 25;
const REF_COLOUR = "#7fd6ff";
const MODEL_COLOUR = "#ffb38a";
const GUIDE_COLOUR = "#f2c46d";
const CENTRE_COLOUR = "rgba(200, 208, 222, 0.55)";
const FONT = "12px system-ui, -apple-system, Segoe UI, Roboto, sans-serif";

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

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const mean = (points) => [
  points.reduce((sum, p) => sum + p[0], 0) / points.length,
  points.reduce((sum, p) => sum + p[1], 0) / points.length,
];

/** Overlay copy of a reference: white paper made transparent, the figure keeps its colours. */
function knockout(image) {
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(image, 0, 0);
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const d = data.data;
  const w=canvas.width, h=canvas.height;
  let border=0, count=0;
  for (let y=0;y<h;y++) for (const x of [0,w-1]) {
    const i=(y*w+x)*4; border+=Math.max(d[i],d[i+1],d[i+2]); count++;
  }
  if (border/count<128) {
    const seen=new Uint8Array(w*h), queue=new Int32Array(w*h); let start=0,end=0;
    function add(pixel) {
      if (seen[pixel]) return;
      const i=pixel*4;
      if (Math.max(d[i],d[i+1],d[i+2])>13) return;
      seen[pixel]=1; queue[end++]=pixel;
    }
    for(let x=0;x<w;x++){add(x);add((h-1)*w+x);}
    for(let y=0;y<h;y++){add(y*w);add(y*w+w-1);}
    while(start<end){const pixel=queue[start++],x=pixel%w;d[pixel*4+3]=0;
      if(x>0)add(pixel-1);if(x<w-1)add(pixel+1);if(pixel>=w)add(pixel-w);if(pixel<w*(h-1))add(pixel+w);}
    canvas.dataset.background="black";
    ctx.putImageData(data,0,0);return canvas;
  }
  for (let i = 0; i < d.length; i += 4) {
    const dark = Math.min(d[i], d[i + 1], d[i + 2]);
    d[i + 3] = dark >= KNOCK_HIGH ? 0 : dark <= KNOCK_LOW ? 255
      : Math.round((255 * (KNOCK_HIGH - dark)) / (KNOCK_HIGH - KNOCK_LOW));
  }
  ctx.putImageData(data, 0, 0);
  return canvas;
}

export function createCompare({ viewer, placement = () => null }) {
  const root = el("section", { class: "cmp", hidden: true, "aria-label": "Compare with reference" });

  // ---- headers (one per panel, as in the v1 Stage 5 comparison) ----
  const prevView = el("button", { class: "cmp-arrow", type: "button", "aria-label": "Previous reference view" }, "‹");
  const nextView = el("button", { class: "cmp-arrow", type: "button", "aria-label": "Next reference view" }, "›");
  const refTitle = el("span", { class: "cmp-title" });
  const refHeader = el("div", { class: "cmp-head" }, [prevView, refTitle, nextView]);
  const modelTitle = el("span", { class: "cmp-title" });
  const fullBodyButton = el("button", { class: "btn btn-sm", type: "button", "aria-pressed": "false",
    title: "Show the whole figure instead of the head and neck" }, "Full body");
  const matchButton = el("button", { class: "btn btn-sm", type: "button",
    title: "Frame both views again on the matched pose" }, "Match view");
  const modelHeader = el("div", { class: "cmp-head" }, [modelTitle, el("div", { class: "cmp-head-actions" }, [fullBodyButton, matchButton])]);
  prevView.addEventListener("click", () => stepView(-1));
  nextView.addEventListener("click", () => stepView(1));
  fullBodyButton.addEventListener("click", () => {
    fullBody = !fullBody;
    syncFramingButton();
    frame();
    refresh();
  });
  matchButton.addEventListener("click", () => { frame(); refresh(); });

  // ---- panels ----
  const refCanvas = el("canvas", { class: "cmp-2d", "aria-hidden": "true" });
  const refPane = el("div", { class: "cmp-pane cmp-ref" }, [refCanvas]);
  const modelSlot = el("div", { class: "cmp-slot" });
  const overCanvas = el("canvas", { class: "cmp-2d cmp-over", "aria-hidden": "true" });
  const modelPane = el("div", { class: "cmp-pane cmp-model" }, [modelSlot, overCanvas]);
  const grid = el("div", { class: "cmp-grid" }, [
    el("div", { class: "cmp-col" }, [refHeader, refPane]),
    el("div", { class: "cmp-col" }, [modelHeader, modelPane]),
  ]);
  const refNote = el("p", { class: "cmp-note", role: "note", hidden: true });
  refPane.append(refNote);

  // ---- footer ----
  const matchedEl = el("span", { class: "cmp-matched mono small" });
  const zoomOut = el("button", { class: "btn btn-sm", type: "button", "aria-label": "Zoom out" }, "−");
  const zoomIn = el("button", { class: "btn btn-sm", type: "button", "aria-label": "Zoom in" }, "+");
  zoomOut.addEventListener("click", () => zoomCentre(1 / 1.25));
  zoomIn.addEventListener("click", () => zoomCentre(1.25));
  const guideCheck = el("input", { type: "checkbox", id: "cmp-guides" });
  guideCheck.addEventListener("change", () => {
    guidesOn = guideCheck.checked;
    if (guidesOn && guideY === null) guideY = defaultGuide();
    refresh();
  });
  const overlayCheck = el("input", { type: "checkbox", id: "cmp-overlay" });
  overlayCheck.addEventListener("change", () => {
    overlayOn = overlayCheck.checked;
    syncOverlay();
    refresh();
  });
  const overlayRange = el("input", { type: "range", min: "0", max: "100", step: "1", value: "50", "aria-label": "Opacity" });
  const overlayValue = el("span", { class: "cmp-value mono small" }, "50 %");
  overlayRange.addEventListener("input", () => {
    opacity = Number(overlayRange.value) / 100;
    overlayValue.textContent = `${overlayRange.value} %`;
    if (!overlayOn) { overlayOn = true; overlayCheck.checked = true; syncOverlay(); } // moving the slider shows the overlay
    refresh();
  });
  const footer = el("div", { class: "cmp-foot" }, [
    matchedEl,
    el("div", { class: "cmp-group" }, [zoomOut, zoomIn]),
    el("label", { class: "cmp-check", for: "cmp-guides" }, [guideCheck, " Guides"]),
    el("label", { class: "cmp-check", for: "cmp-overlay" }, [overlayCheck, " Reference overlay"]),
    el("label", { class: "cmp-opacity" }, [el("span", {}, "Opacity"), overlayRange, overlayValue]),
  ]);
  const help = el("p", { class: "cmp-help muted small" },
    "Wheel or drag in either panel: both move together. Without landmarks, drag the amber guide line.");
  root.append(grid, footer, help);

  // ---- state: one world-to-screen mapping for both panels ----
  let view = "front";
  let auto = null;
  let references = { front: null, side: null };
  let stageNumber = null;
  let cx = 0; // world coordinate at the horizontal centre (x for the front, z for the side)
  let cy = 0; // world height at the centre
  let scale = 1; // screen px per world unit
  let fitScale = 1;
  let fullBody = false;
  let guideY = null;
  let overlayOn = false;
  let opacity = 0.5;
  let guidesOn = false;
  let active = false;
  let needFit = true;
  let drag = null;
  let calibrated = false; // the reference and the model share one mapping (false: the reference cannot be placed)
  const images = new Map(); // url -> { image, knock, state }
  const dpr = () => Math.min(window.devicePixelRatio || 1, 2);

  // ---- calibration ----
  function viewCal() {
    return auto && auto.calibration ? auto.calibration[view] || null : null;
  }

  function signOf() {
    const cal = viewCal();
    return cal && cal.sign === -1 ? -1 : 1;
  }

  function unitsPerMm() {
    return auto && Number.isFinite(auto.unitsPerMm) && auto.unitsPerMm > 0 ? auto.unitsPerMm : null;
  }

  /** Why the comparison cannot be shown, or null. */
  function problem() {
    if (!auto) return `Run Stage ${stageNumber ?? ""} once to compute the automatic placement.`;
    if (!auto.calibration) return `Run Stage ${stageNumber ?? ""} again to calibrate the references.`;
    if (!references[view]) return `The ${VIEW_NAMES[view].toLowerCase()} reference image is not available. Run Stage 3 first.`;
    if (!viewCal()) {
      return view === "side"
        ? "The side reference could not be fitted to the body. Check the side image, then run Stage 7 again."
        : "The front reference has no calibration. Run Stage 7 again.";
    }
    return null;
  }

  function imageEntry(kind) {
    const reference = references[kind];
    if (!reference || !reference.url) return null;
    let entry = images.get(reference.url);
    if (!entry) {
      const image = new Image();
      entry = { image, knock: null, state: "loading" };
      images.set(reference.url, entry);
      image.onload = () => {
        entry.state = "ready";
        try {
          entry.knock = knockout(image);
        } catch (err) {
          entry.knock = null; // overlay unavailable; the reference itself still shows
        }
        refresh();
      };
      image.onerror = () => {
        entry.state = "error";
        refresh();
      };
      image.src = reference.url;
    }
    return entry;
  }

  /** Reference image placement for a panel of w x h CSS px (API4). */
  function referenceMatrix(cal, w, h) {
    const k = cal.worldPerPx * scale;
    const s = signOf();
    const [U0, V0] = cal.originPx;
    const [H0, Y0] = cal.originWorld;
    return { k, e: w / 2 - U0 * k + s * (H0 - cx) * scale, f: h / 2 - (Y0 - cy) * scale - V0 * k };
  }

  // ---- world <-> screen ----
  const screenX = (h, w) => w / 2 + signOf() * (h - cx) * scale;
  const screenY = (y, h) => h / 2 - (y - cy) * scale;
  const worldY = (sy, h) => cy - (sy - h / 2) / scale;

  /** Landmark rows of the front view: reference and model heights and points (empty for the side view). */
  function landmarkRows() {
    const points = auto && auto.landmarks && auto.landmarks.points;
    if (!points || typeof points !== "object" || view !== "front") return [];
    const place = placement();
    // The head is placed per axis: x uses S0 and T0, y uses S1 and T1 (the same transform as the viewer).
    const modelOf = (mesh) => (place
      ? [place.scale[0] * mesh[0] + place.position[0], place.scale[1] * mesh[1] + place.position[1]]
      : null);
    const rows = [];
    for (const row of LANDMARK_ROWS) {
      const names = row.names.filter((name) => points[name] && points[name].reference && points[name].mesh);
      if (!names.length) continue;
      const dots = names.map((name) => ({ ref: points[name].reference, model: modelOf(points[name].mesh) }));
      rows.push({
        label: row.label,
        ref: mean(dots.map((d) => d.ref)),
        model: place ? mean(dots.map((d) => d.model)) : null,
        dots,
      });
    }
    return rows;
  }

  function gapText(gap) {
    if (Math.abs(gap) < 0.05) return "0.0 mm";
    return `${gap > 0 ? "+" : ""}${gap.toFixed(1)} mm`;
  }

  // ---- drawing ----
  function sizePane(canvas, pane) {
    const w = pane.clientWidth;
    const h = pane.clientHeight;
    if (w < 2 || h < 2) return null;
    const ratio = dpr();
    const pw = Math.round(w * ratio);
    const ph = Math.round(h * ratio);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function dashed(ctx, colour, width, y, x0, x1) {
    ctx.save();
    ctx.strokeStyle = colour;
    ctx.lineWidth = width;
    ctx.setLineDash([7, 4]);
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x1, y);
    ctx.stroke();
    ctx.restore();
  }

  function drawCentre(ctx, w, h) {
    const x = screenX(cx, w);
    ctx.save();
    ctx.strokeStyle = CENTRE_COLOUR;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 6]);
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
    ctx.restore();
  }

  function drawRuler(ctx, w, h, tone) {
    const mm = unitsPerMm();
    if (!mm) return;
    const length = 50 * mm * scale;
    if (length < 3) return;
    const colour = tone === "light" ? "#e4e7ee" : "#1b1f27";
    const x = 14;
    const bottom = h - 18;
    const top = bottom - length;
    ctx.save();
    ctx.strokeStyle = colour;
    ctx.fillStyle = colour;
    ctx.font = FONT;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, bottom);
    ctx.lineTo(x, top);
    ctx.stroke();
    ctx.lineWidth = 1.5;
    for (let i = 0; i <= 5; i += 1) {
      const y = bottom - (i / 5) * length;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + (i % 5 === 0 ? 10 : 6), y);
      ctx.stroke();
    }
    ctx.fillText("50 mm", x + 14, top + 4);
    ctx.restore();
  }

  /** A small box with text, right-aligned at x1 and centred on y. */
  function gapBox(ctx, text, x1, y) {
    ctx.save();
    ctx.font = FONT;
    const width = ctx.measureText(text).width + 12;
    const x0 = x1 - width;
    ctx.fillStyle = "rgba(12, 18, 32, 0.86)";
    ctx.strokeStyle = "rgba(200, 208, 222, 0.45)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(x0, y - 9, width, 18, 4) : ctx.rect(x0, y - 9, width, 18);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e4e7ee";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x0 + 6, y + 0.5);
    ctx.restore();
  }

  /** Guides over one panel: landmark rows (both heights, dots, labels, gap boxes), or the movable guide line. */
  function drawGuides(ctx, w, h) {
    if (!guidesOn) return;
    drawCentre(ctx, w, h);
    const rows = landmarkRows();
    const mm = unitsPerMm();
    if (rows.length) {
      let labelled = -Infinity; // screen y of the last label drawn; closer rows keep only their lines
      for (const row of rows) {
        const yRef = screenY(row.ref[1], h);
        dashed(ctx, REF_COLOUR, 1.2, yRef, 0, w);
        const room = yRef - labelled >= LABEL_ROOM;
        if (room) {
          ctx.save();
          ctx.font = FONT;
          ctx.fillStyle = REF_COLOUR;
          ctx.textBaseline = "alphabetic";
          ctx.fillText(row.label, 8, yRef - 4);
          ctx.restore();
          labelled = yRef;
        }
        if (row.model) {
          const yModel = screenY(row.model[1], h);
          dashed(ctx, MODEL_COLOUR, 1.2, yModel, 0, w);
          if (mm && room) gapBox(ctx, gapText((row.model[1] - row.ref[1]) / mm), w - 8, (yRef + yModel) / 2);
        }
        for (const dot of row.dots) {
          ctx.fillStyle = REF_COLOUR;
          ctx.beginPath();
          ctx.arc(screenX(dot.ref[0], w), screenY(dot.ref[1], h), 3, 0, Math.PI * 2);
          ctx.fill();
          if (dot.model) {
            ctx.fillStyle = MODEL_COLOUR;
            ctx.beginPath();
            ctx.arc(screenX(dot.model[0], w), screenY(dot.model[1], h), 3, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    } else if (guideY !== null) {
      const y = screenY(guideY, h);
      if (y >= -2 && y <= h + 2) {
        dashed(ctx, GUIDE_COLOUR, 1.5, y, 0, w);
        ctx.save();
        ctx.font = FONT;
        ctx.fillStyle = GUIDE_COLOUR;
        ctx.textAlign = "right";
        ctx.fillText("guide", w - 8, y - 6);
        ctx.restore();
      }
    }
  }

  function draw() {
    const cal = viewCal();
    const reference = sizePane(refCanvas, refPane);
    const over = sizePane(overCanvas, modelPane);
    if (!reference || !over) return;
    const entry = imageEntry(view);
    const ready = Boolean(cal && entry && entry.state === "ready");

    // Left: the reference on white paper.
    const rc = reference.ctx;
    const darkPaper=entry?.knock?.dataset.background === "black";
    rc.fillStyle = darkPaper ? "#0d1016" : "#ffffff";
    rc.fillRect(0, 0, reference.w, reference.h);
    if (ready) {
      const m = referenceMatrix(cal, reference.w, reference.h);
      rc.save();
      rc.transform(m.k, 0, 0, m.k, m.e, m.f);
      rc.drawImage(entry.image, 0, 0);
      rc.restore();
    }
    drawRuler(rc, reference.w, reference.h, darkPaper ? "light" : "dark");
    drawGuides(rc, reference.w, reference.h);

    // Right: the overlay (over the 3D view, transparent around the figure), then the same guides and ruler.
    const oc = over.ctx;
    if (ready && overlayOn) {
      const m = referenceMatrix(cal, over.w, over.h);
      oc.save();
      oc.globalAlpha = opacity;
      oc.transform(m.k, 0, 0, m.k, m.e, m.f);
      oc.drawImage(entry.knock || entry.image, 0, 0);
      oc.restore();
    }
    drawRuler(oc, over.w, over.h, "light");
    drawGuides(oc, over.w, over.h);
  }

  function syncText() {
    const index = VIEW_ORDER.indexOf(view);
    refTitle.textContent = `${VIEW_NAMES[view]} · ${index + 1}/${VIEW_ORDER.length}`;
    modelTitle.textContent = `3D model · ${VIEW_NAMES[view]}`;
    prevView.disabled = index <= 0;
    nextView.disabled = index >= VIEW_ORDER.length - 1;
    const mm = unitsPerMm();
    const framing = fullBody ? "full body" : "head zoom";
    matchedEl.textContent = mm
      ? `Matched view · ${(scale * mm).toFixed(2)} px/mm · ${framing}`
      : `Matched view · ${framing}`;
  }

  function syncFramingButton() {
    fullBodyButton.setAttribute("aria-pressed", String(fullBody));
  }

  function syncOverlay() {
    overlayRange.classList.toggle("is-off", !overlayOn); // always usable: moving it turns the overlay on
  }

  /** Pushes the shared mapping to the 3D viewer (orthographic camera) and redraws both panels. */
  function pushViewer() {
    if (!viewCal()) return;
    viewer.setOrtho({ view, sign: signOf(), scale, h: cx, y: cy });
  }

  function refresh() {
    if (!active) return;
    const text = problem();
    calibrated = !text;
    refNote.hidden = !text;
    refNote.textContent = text || "";
    footer.hidden = Boolean(text);
    help.hidden = Boolean(text);
    if (text) {
      // Without calibration the reference cannot be placed: the panel says why and the 3D model stays visible.
      sizePane(refCanvas, refPane);
      sizePane(overCanvas, modelPane);
      if (viewer.isOrtho()) viewer.clearOrtho();
      else viewer.render();
      syncText();
      return;
    }
    if (needFit && frame()) needFit = false;
    pushViewer();
    draw();
    syncText();
  }

  // ---- framing ----
  function horizontalRange(box) {
    return view === "front" ? [box.min.x, box.max.x] : [box.min.z, box.max.z];
  }

  /** Scale at which the whole figure (box) fills 90 % of the panel height. Also the zoom reference (Fit = 100 %). */
  function fitScaleFor(box) {
    const height = modelPane.clientHeight || 400;
    return (height * 0.9) / Math.max(box.max.y - box.min.y, 1e-6);
  }

  function fitView() {
    const box = viewer.boundsOf();
    if (box.isEmpty()) return false;
    const [lo, hi] = horizontalRange(box);
    cx = (lo + hi) / 2;
    cy = (box.min.y + box.max.y) / 2;
    fitScale = fitScaleFor(box);
    scale = fitScale;
    return true;
  }

  /** Head and neck (the head box plus the neck below it), 80 % of the panel height. */
  function headView() {
    const box = viewer.boundsOf();
    if (box.isEmpty()) return false;
    fitScale = fitScaleFor(box);
    const head = viewer.boundsOf("head");
    if (head.isEmpty()) return fitView();
    const [lo, hi] = horizontalRange(head);
    const top = head.max.y;
    const bottom = head.min.y - 0.6 * (head.max.y - head.min.y);
    cx = (lo + hi) / 2;
    cy = (top + bottom) / 2;
    const height = modelPane.clientHeight || 400;
    scale = (height * 0.8) / Math.max(top - bottom, 1e-6);
    return true;
  }

  /** Frames the shared view as the Full body toggle says. Returns false when there are no models. */
  function frame() {
    return fullBody ? fitView() : headView();
  }

  function defaultGuide() {
    const head = viewer.boundsOf("head");
    if (!head.isEmpty()) return head.min.y;
    const box = viewer.boundsOf();
    return box.isEmpty() ? 0 : box.min.y + 0.5 * (box.max.y - box.min.y);
  }

  /** Zoom by factor, keeping the world point under pane position (sx, sy) of a panel of w x h. */
  function zoomAt(factor, sx, sy, w, h) {
    const s = signOf();
    const hUnder = cx + (s * (sx - w / 2)) / scale;
    const yUnder = cy - (sy - h / 2) / scale;
    scale = clamp(scale * factor, fitScale * ZOOM_MIN, fitScale * ZOOM_MAX);
    cx = hUnder - (s * (sx - w / 2)) / scale;
    cy = yUnder + (sy - h / 2) / scale;
    refresh();
  }

  function zoomCentre(factor) {
    const w = modelPane.clientWidth;
    const h = modelPane.clientHeight;
    zoomAt(factor, w / 2, h / 2, w, h);
  }

  function pan(dx, dy) {
    cx -= (signOf() * dx) / scale;
    cy += dy / scale;
    refresh();
  }

  function setView(name) {
    if (!VIEW_NAMES[name] || name === view) return;
    view = name;
    frame();
    refresh();
  }

  function stepView(delta) {
    const index = VIEW_ORDER.indexOf(view) + delta;
    if (index < 0 || index >= VIEW_ORDER.length) return;
    setView(VIEW_ORDER[index]);
  }

  // ---- pointer and wheel (both panels share them) ----
  function panelHandlers(pane) {
    const local = (event) => {
      const rect = pane.getBoundingClientRect();
      return { sx: event.clientX - rect.left, sy: event.clientY - rect.top, w: pane.clientWidth, h: pane.clientHeight };
    };
    const onMovableGuide = (p) => guidesOn && guideY !== null && !landmarkRows().length
      && Math.abs(p.sy - screenY(guideY, p.h)) <= GUIDE_HIT;
    pane.addEventListener("pointerdown", (event) => {
      if (!active || event.button > 0 || !calibrated) return;
      const p = local(event);
      drag = { pointer: event.pointerId, mode: onMovableGuide(p) ? "guide" : "pan", x: event.clientX, y: event.clientY };
      pane.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    pane.addEventListener("pointermove", (event) => {
      if (!active) return;
      if (!drag) {
        pane.style.cursor = onMovableGuide(local(event)) ? "ns-resize" : "grab";
        return;
      }
      if (drag.pointer !== event.pointerId) return;
      if (drag.mode === "guide") {
        const p = local(event);
        guideY = worldY(p.sy, p.h);
        refresh();
      } else {
        pan(event.clientX - drag.x, event.clientY - drag.y);
        drag.x = event.clientX;
        drag.y = event.clientY;
      }
    });
    const end = (event) => {
      if (!drag || drag.pointer !== event.pointerId) return;
      drag = null;
      try {
        pane.releasePointerCapture(event.pointerId);
      } catch (err) {
        /* capture already released */
      }
    };
    pane.addEventListener("pointerup", end);
    pane.addEventListener("pointercancel", end);
    pane.addEventListener("wheel", (event) => {
      if (!active || !calibrated) return;
      event.preventDefault();
      const p = local(event);
      zoomAt(Math.exp(-event.deltaY * 0.0015), p.sx, p.sy, p.w, p.h);
    }, { passive: false });
  }

  panelHandlers(refPane);
  panelHandlers(modelPane);

  const observer = new ResizeObserver(() => { if (active) refresh(); });
  observer.observe(refPane);
  observer.observe(modelPane);

  // ---- public ----
  /** Calibration, references and stage of the align block (called on every stage refresh). */
  function setCalibration({ auto: nextAuto, references: nextRefs, stage }) {
    const changed = JSON.stringify(nextAuto) !== JSON.stringify(auto);
    auto = nextAuto || null;
    references = { front: nextRefs?.front || null, side: nextRefs?.side || null };
    stageNumber = stage ?? stageNumber;
    if (changed) needFit = true;
    refresh();
  }

  /** The 3D models changed (another file or a new run): frame them again on the next refresh. */
  function modelsChanged() {
    needFit = true;
  }

  function activate() {
    if (active) return;
    active = true;
    viewer.setToolbarVisible(false);
    syncFramingButton();
    syncOverlay();
    refresh();
  }

  function deactivate() {
    if (!active) return;
    active = false;
    drag = null;
    viewer.setToolbarVisible(true);
    viewer.clearOrtho();
  }

  function show(visible) {
    root.hidden = !visible;
  }

  function dispose() {
    observer.disconnect();
    active = false;
    drag = null;
  }

  syncFramingButton();
  syncOverlay();
  syncText();
  return {
    el: root,
    modelSlot,
    dispose,
    setCalibration,
    modelsChanged,
    activate,
    deactivate,
    isActive: () => active,
    show,
    refresh,
  };
}
