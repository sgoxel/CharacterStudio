// Character Studio Head / Body Align: 3D review panel (head and body together), live manual adjustment, Auto Align.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import * as THREE from "./three/three.module.js";
import { GLTFLoader } from "./three/GLTFLoader.js";
import { OrbitControls } from "./three/OrbitControls.js";

const NODE = "CharacterStudioHeadBodyAlign";
const FIELDS = ["move_x_mm", "move_y_mm", "move_z_mm", "size_percent", "width_percent", "height_percent", "depth_percent"];
const VIEWS = { Front: 0, "3/4": 45, Left: 90, Right: -90, Back: 180 };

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

function fileUrl(f) {
  return api.apiURL(`/view?filename=${encodeURIComponent(f.filename)}&subfolder=${encodeURIComponent(f.subfolder || "")}&type=${f.type || "temp"}`);
}

// Unlit base colour (texture only): the generated vertex colours would darken it, and lighting hides the outline.
function unlit(root) {
  root.traverse((o) => {
    if (!o.isMesh) return;
    const src = o.material;
    o.material = new THREE.MeshBasicMaterial({ map: src.map || null, color: src.map ? 0xffffff : src.color, side: THREE.DoubleSide });
    if (!src.map && o.geometry.attributes.color) o.material.vertexColors = true;
  });
}

function createPanel(node) {
  const el = document.createElement("div");
  el.style.cssText = "display:flex;flex-direction:column;gap:6px;width:100%;height:100%;box-sizing:border-box;font:12px sans-serif;color:#ddd";
  const bar = document.createElement("div");
  bar.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;align-items:center";
  const main = document.createElement("div");
  main.style.cssText = "display:flex;gap:6px;flex:1;min-height:260px";
  const holder = document.createElement("div");
  holder.style.cssText = "position:relative;flex:1;min-width:0;background:#262626;border-radius:4px;overflow:hidden";
  const refs = document.createElement("div");
  refs.style.cssText = "display:none;flex-direction:column;gap:4px;max-width:34%";
  const reference = document.createElement("img"), sideReference = document.createElement("img");
  for (const img of [reference, sideReference]) { img.style.cssText = "display:none;min-height:0;flex:1;width:100%;object-fit:contain;background:#fff;border-radius:4px"; refs.append(img); }
  // Manual adjustment (same values as the node's widgets): head move in mm and uniform size in %.
  const sliders = document.createElement("div");
  sliders.style.cssText = "display:grid;grid-template-columns:auto 1fr 64px;gap:2px 8px;align-items:center";
  const sliderInputs = {};
  for (const [name, label, min, max, step] of [["move_x_mm", "Left / right (mm)", -150, 150, 0.5], ["move_y_mm", "Down / up (mm)", -150, 150, 0.5],
                                               ["move_z_mm", "Back / forward (mm)", -150, 150, 0.5], ["size_percent", "Head size (%)", 70, 150, 0.1],
                                               ["width_percent", "Width (%)", 70, 150, 0.1], ["height_percent", "Height (%)", 70, 150, 0.1],
                                               ["depth_percent", "Depth (%)", 70, 150, 0.1]]) {
    const text = document.createElement("span"); text.textContent = label;
    const range = document.createElement("input"); range.type = "range"; range.min = min; range.max = max; range.step = step;
    const number = document.createElement("input"); number.type = "number"; number.step = step;
    number.style.cssText = "width:60px;background:#222;color:#eee;border:1px solid #555;border-radius:3px";
    const set = (value) => { const w = node.widgets?.find((x) => x.name === name); if (!w) return; w.value = +value; w.callback?.(+value); node.setDirtyCanvas?.(true, true); };
    range.oninput = () => set(range.value); number.onchange = () => set(number.value);
    for (const control of [range, number]) control.addEventListener("pointerdown", (e) => e.stopPropagation());
    sliders.append(text, range, number); sliderInputs[name] = [range, number];
  }
  const status = document.createElement("div");
  status.style.cssText = "min-height:16px;color:#aab";
  status.textContent = "Run the node once to load the head and body.";
  main.append(holder, refs);
  el.append(bar, main, sliders, status);

  const button = (label, title, onClick, primary) => {
    const b = document.createElement("button");
    b.textContent = label; b.title = title;
    b.style.cssText = `padding:3px 8px;border-radius:4px;border:1px solid #555;cursor:pointer;background:${primary ? "#3d6b4f" : "#333"};color:#eee`;
    b.onclick = (e) => { e.stopPropagation(); onClick(); };
    bar.append(b); return b;
  };

  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  holder.append(renderer.domElement);
  renderer.domElement.style.cssText = "width:100%;height:100%;display:block";
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x262626);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.001, 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  const grid = new THREE.GridHelper(2, 20, 0x555555, 0x3a3a3a); scene.add(grid);
  const loader = new GLTFLoader();
  const state = { review: null, body: null, head: null, loaded: "", view: "Front", close: false, halfHeight: 1 };

  const widget = (name) => node.widgets?.find((w) => w.name === name);
  const values = () => ({ x: +widget("move_x_mm")?.value || 0, y: +widget("move_y_mm")?.value || 0,
                          z: +widget("move_z_mm")?.value || 0, scale: +(widget("size_percent")?.value ?? 100),
                          sx: +(widget("width_percent")?.value ?? 100), sy: +(widget("height_percent")?.value ?? 100),
                          sz: +(widget("depth_percent")?.value ?? 100) });

  // Same transform as the Python node: automatic placement, then the adjustment about the placed head centre.
  function applyHead() {
    if (!state.head || !state.review) return;
    const a = state.review.auto, v = values(), u = a.unitsPerMm, c = a.pivot, t = a.translation;
    const base = a.scaleXYZ || [a.scale, a.scale, a.scale], k = [v.sx, v.sy, v.sz].map((p) => (v.scale / 100) * (p / 100));
    if (state.body) {
      state.body.scale.fromArray(a.bodyTransform?.scale || [1, 1, 1]);
      state.body.position.fromArray(a.bodyTransform?.position || [0, 0, 0]);
      state.body.updateMatrixWorld(true);
      applyBodyProfile(state.body, a.bodyProfile);
    }
    state.head.scale.set(base[0] * k[0], base[1] * k[1], base[2] * k[2]);
    state.head.position.set(k[0] * t[0] + (1 - k[0]) * c[0] + v.x * u, k[1] * t[1] + (1 - k[1]) * c[1] + v.y * u, k[2] * t[2] + (1 - k[2]) * c[2] + v.z * u);
    state.head.updateMatrixWorld(true);
    for (const [name, value] of [["move_x_mm", v.x], ["move_y_mm", v.y], ["move_z_mm", v.z], ["size_percent", v.scale],
                                 ["width_percent", v.sx], ["height_percent", v.sy], ["depth_percent", v.sz]]) {
      const [range, number] = sliderInputs[name]; if (document.activeElement !== number) number.value = value; if (document.activeElement !== range) range.value = value;
    }
    const off = Math.abs(v.x) + Math.abs(v.y) + Math.abs(v.z) + Math.abs(v.scale - 100) + Math.abs(v.sx - 100) + Math.abs(v.sy - 100) + Math.abs(v.sz - 100);
    const face = a.landmarks ? `face landmarks, error ${a.landmarks.rmsMm.toFixed(1)} mm` : "head outline" + (a.faceNote ? ` (${a.faceNote.split(";")[0]})` : "");
    const side = ` (${face}; ` + (a.side ? `side reference, side fit ${Math.round(a.side.iou * 100)}%)` : "no side reference)");
    status.textContent = (off < 1e-6 ? "Automatic placement" + side : `Adjusted: x ${v.x} mm, y ${v.y} mm, z ${v.z} mm, size ${v.scale}% (w ${v.sx}, h ${v.sy}, d ${v.sz} %)`)
      + " · run the node again to merge with these values." + (a.warning ? " · " + a.warning : "");
    render();
  }

  function frame() {
    const box = new THREE.Box3();
    if (state.body) box.expandByObject(state.body);
    if (state.head) box.expandByObject(state.head);
    if (box.isEmpty()) return;
    const size = box.getSize(new THREE.Vector3()), centre = box.getCenter(new THREE.Vector3());
    let target = centre.clone(), half = Math.max(size.y, size.x * 0.6) * 0.55;
    if (state.close && state.head) {
      const head = new THREE.Box3().expandByObject(state.head), hs = head.getSize(new THREE.Vector3());
      target = head.getCenter(new THREE.Vector3()); target.y -= hs.y * 0.25; half = hs.y * 0.9;
    }
    const angle = THREE.MathUtils.degToRad(VIEWS[state.view]), distance = Math.max(size.x, size.y, size.z) * 3;
    camera.position.set(target.x + Math.sin(angle) * distance, target.y, target.z + Math.cos(angle) * distance);
    camera.up.set(0, 1, 0); controls.target.copy(target); camera.lookAt(target);
    state.halfHeight = half; camera.near = 0.001; camera.far = distance * 4;
    grid.position.y = box.min.y; grid.scale.setScalar(Math.max(size.x, size.z) * 1.5 / 2);
    resize();
  }

  function resize() {
    const w = Math.max(1, holder.clientWidth), h = Math.max(1, holder.clientHeight);
    renderer.setSize(w, h, false);
    const half = state.halfHeight / (camera.zoom || 1);
    camera.left = -half * w / h; camera.right = half * w / h; camera.top = half; camera.bottom = -half;
    camera.zoom = 1; camera.updateProjectionMatrix(); render();
  }

  function render() { renderer.render(scene, camera); }
  controls.addEventListener("change", render);
  new ResizeObserver(() => resize()).observe(holder);

  for (const name of Object.keys(VIEWS)) button(name, `${name} view (orthographic)`, () => { state.view = name; frame(); });
  const closeButton = button("Neck close-up", "Frame the head and neck", () => {
    state.close = !state.close; closeButton.textContent = state.close ? "Full body" : "Neck close-up"; frame();
  });
  button("Auto Align", "Automatic placement from the reference (Character Studio Stage 5); clears the manual adjustment", () => {
    for (const [name, value] of [["move_x_mm", 0], ["move_y_mm", 0], ["move_z_mm", 0], ["size_percent", 100],
                                 ["width_percent", 100], ["height_percent", 100], ["depth_percent", 100]]) {
      const w = widget(name); if (w) { w.value = value; w.callback?.(value); }
    }
    node.setDirtyCanvas?.(true, true); applyHead();
  }, true);

  async function load(review) {
    state.review = review;
    for (const [img, file] of [[reference, review.front], [sideReference, review.side]]) {
      if (file) { img.src = fileUrl(file); img.style.display = "block"; } else img.style.display = "none";
    }
    refs.style.display = review.front || review.side ? "flex" : "none";
    const key = JSON.stringify([review.head, review.body]);
    if (key !== state.loaded) {
      status.textContent = "Loading head and body…";
      for (const part of [state.body, state.head]) if (part) scene.remove(part);
      const [body, head] = await Promise.all([loader.loadAsync(fileUrl(review.body)), loader.loadAsync(fileUrl(review.head))]);
      state.body = body.scene; state.head = head.scene; unlit(state.body); unlit(state.head);
      scene.add(state.body, state.head); state.loaded = key;
    }
    applyHead(); frame();
  }

  return { el, load, applyHead, renderer, state, frame, setView: (v, close) => { state.view = v; state.close = !!close; frame(); } };
}

app.registerExtension({
  name: "CharacterStudio.HeadBodyAlign",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = created?.apply(this, arguments);
      const panel = createPanel(this);
      this.csAlign = panel;
      const review = this.addDOMWidget("cs_align_review", "div", panel.el, { serialize: false, getMinHeight: () => 520 });
      review.serialize = false;
      const node = this;
      const remember = () => {
        node.properties = node.properties || {};
        node.properties.cs_values = Object.fromEntries(["height_m", ...FIELDS].map((n) => [n, +node.widgets?.find((x) => x.name === n)?.value]));
      };
      for (const name of ["height_m", ...FIELDS]) {
        const w = this.widgets?.find((x) => x.name === name);
        if (!w) continue;
        const original = w.callback;
        w.callback = function () { const r = original?.apply(this, arguments); remember(); panel.applyHead(); return r; };
      }
      const serialize = this.onSerialize;
      this.onSerialize = function (o) {
        serialize?.apply(this, arguments); remember();
        o.properties = { ...JSON.parse(JSON.stringify(o.properties || {})), cs_values: JSON.parse(JSON.stringify(node.properties.cs_values)) };
      };
      this.setSize([Math.max(this.size[0], 640), Math.max(this.size[1], 760)]);
      return result;
    };
    // Values are also kept by name in the node properties: the review panel is not a value, and ComfyUI can shift
    // positional widget values on load. Restored after ComfyUI has applied its own values.
    const configure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const result = configure?.apply(this, arguments);
      const named = info?.properties?.cs_values;
      const restore = () => {
        if (!named) return;
        for (const name of ["height_m", ...FIELDS]) {
          const w = this.widgets?.find((x) => x.name === name);
          if (w && Number.isFinite(+named[name])) w.value = +named[name];
        }
        this.csAlign?.applyHead(); this.setDirtyCanvas?.(true, true);
      };
      restore(); setTimeout(restore, 0); setTimeout(restore, 300);
      return result;
    };
    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      executed?.apply(this, arguments);
      const review = message?.cs_align?.[0];
      if (review) this.csAlign?.load(review).catch((e) => { console.error(e); });
    };
  },
});
