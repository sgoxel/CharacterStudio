import * as THREE from "/web/vendor/three/three.module.js";
import { DRACOLoader } from "/web/vendor/three/DRACOLoader.js";
import { GLTFLoader } from "/web/vendor/three/GLTFLoader.js";
import { OrbitControls } from "/web/vendor/three/OrbitControls.js";
import { createAnimationController } from "/web/animpack.js";
import { createAnimationBar } from "/web/animateui.js";

/*
 * Reusable 3D viewer for Character Studio (ported from the ComfyUI head/body node review).
 * Models keep their unlit display by default; opt-in mesh inspections can use a shaded clay override.
 * The view is re-rendered only when something changes (no animation loop), which suits phones and tablets.
 *
 *   const viewer = createViewer3D({ toolbar: true, closeUp: true });
 *   container.append(viewer.el);
 *   await viewer.setModels({ head: url, body: url });   // keys name the parts; missing keys are hidden
 *   viewer.part("head").position.set(0, 1, 0);           // transform a part, then viewer.fit() or viewer.render()
 *   viewer.setOrtho({ view: "side", sign: -1, scale: 900, h: 0, y: 0.8 });  // fixed orthographic camera (compare)
 *   viewer.clearOrtho();                                 // back to the orbit camera
 *   viewer.dispose();                                    // frees GPU memory and the WebGL context
 *
 * With `animations: true` the viewer adds a Mixamo animation and pose toolbar (animpack.js/animateui.js)
 * whenever exactly one visible model carries a humanoid skin (the Rig Humanoid output): clips from the
 * v1 packs play on it, poses hold a frame. Off by default; alignment and compare viewers leave it off.
 *
 * Orthographic mode (API4): `scale` is screen pixels per world unit, `h` and `y` the world point at the centre of
 * the canvas, `view` "front" (camera on +z, screen-right = +x) or "side" (sign +1: camera on -x, screen-right = +z;
 * sign -1: camera on +x, screen-right = -z). Up is +y.
 */

export const VIEWS = [["Front", 0], ["3/4", 45], ["Left", 90], ["Right", -90], ["Back", 180]];
const DEFAULT_VIEW = "Front";
const BACKGROUND = 0x0d1016;
const GRID_MAJOR = 0x3a4150;
const GRID_MINOR = 0x242a35;
const dracoLoader = new DRACOLoader().setDecoderPath("/web/vendor/three/draco/");
const ORTHO_DISTANCE = 100; // the camera stands this far from the centre (orthographic: only the frustum matters)

/** Unlit material with the model's own texture, or its vertex colours, as the node viewer does. */
function unlit(root) {
  root.traverse((object) => {
    if (!object.isMesh) return;
    const convert = (source) => {
      const hasColours = Boolean(object.geometry.attributes.color);
      const material = new THREE.MeshBasicMaterial({
        map: source.map || null,
        color: source.map ? 0xffffff : (source.color || 0xffffff),
        vertexColors: !source.map && hasColours,
        side: THREE.DoubleSide,
      });
      return material;
    };
    const source = object.material;
    object.userData.sourceMaterials = [].concat(source);
    object.material = Array.isArray(source) ? source.map(convert) : convert(source);
  });
}

function disposeMaterial(material) {
  if (!material) return;
  for (const value of Object.values(material)) {
    if (value && value.isTexture) value.dispose();
  }
  material.dispose();
}

function disposeTree(root) {
  root.traverse((object) => {
    if (!object.isMesh) return;
    object.geometry?.dispose();
    for (const material of [].concat(object.material || [])) disposeMaterial(material);
    for (const material of object.userData.sourceMaterials || []) disposeMaterial(material);
  });
}

function segmentButton(label, title) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  if (title) button.title = title;
  button.setAttribute("aria-pressed", "false");
  return button;
}

export function createViewer3D({ toolbar = true, closeUp: closeUpButton = true, animations = false, frameMargin = 0, transparent = false, inspectLighting = false } = {}) {
  const root = document.createElement("div");
  root.className = "v3d";

  const canvasHolder = document.createElement("div");
  canvasHolder.className = "v3d-canvas";
  const status = document.createElement("div");
  status.className = "v3d-status";
  status.hidden = true;
  status.setAttribute("role", "status");
  canvasHolder.append(status);

  const viewButtons = new Map();
  let closeUpToggle = null;
  let toolbarEl = null;
  if (toolbar) {
    const bar = document.createElement("div");
    bar.className = "v3d-toolbar";
    toolbarEl = bar;
    bar.setAttribute("role", "toolbar");
    bar.setAttribute("aria-label", "3D camera");
    const views = document.createElement("div");
    views.className = "segmented";
    for (const [name] of VIEWS) {
      const button = segmentButton(name, `${name} view`);
      button.addEventListener("click", () => setView(name));
      viewButtons.set(name, button);
      views.append(button);
    }
    bar.append(views);
    if (closeUpButton) {
      closeUpToggle = segmentButton("Neck close-up", "Frame the head and neck");
      closeUpToggle.className = "v3d-toggle";
      closeUpToggle.addEventListener("click", () => setCloseUp(!state.closeUp));
      bar.append(closeUpToggle);
    }
    root.append(bar);
  }
  root.append(canvasHolder);

  let renderer = null;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: transparent });
  } catch (err) {
    renderer = null;
  }

  const scene = new THREE.Scene();
  scene.background = transparent ? null : new THREE.Color(BACKGROUND);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.001, 100);
  // This scene-only material shows surface form, never rewriting the saved GLB or its textures.
  const clay = inspectLighting ? new THREE.MeshLambertMaterial({
    color: 0xa9b5c8, side: THREE.DoubleSide,
  }) : null;
  if (clay) {
    scene.add(camera);
    scene.add(new THREE.HemisphereLight(0xf4f8ff, 0x77849d, 0.76));
    for (const [color, strength, x, y, z] of [
      [0xfff2e5, 2.0, -3, 4, 4],
      [0xc9dcff, 0.62, 3, 1, 1.8],
    ]) {
      const light = new THREE.DirectionalLight(color, strength);
      light.position.set(x, y, z);
      light.target.position.set(0, 0, -1);
      camera.add(light, light.target);
    }
  }
  const grid = new THREE.GridHelper(2, 20, GRID_MAJOR, GRID_MINOR);
  scene.add(grid);
  const loader = new GLTFLoader().setDRACOLoader(dracoLoader);
  const models = new Map(); // key -> { key, url, group }
  const progress = new Map(); // key -> 0..1, or -1 when the size is unknown
  const state = { view: DEFAULT_VIEW, closeUp: false, span: 1, fitted: false, disposed: false, token: 0, ortho: null };
  let controls = null;
  let shaded = false;

  function useInspectionMaterial(group, on) {
    if (!clay) return;
    group.traverse(object => {
      if (!object.isMesh) return;
      const original = object.userData.csPreviewMaterial;
      if (on && !original) {
        object.userData.csPreviewMaterial = object.material;
        object.material = Array.isArray(object.material) ? object.material.map(() => clay) : clay;
      } else if (!on && original) {
        object.material = original;
        delete object.userData.csPreviewMaterial;
      }
    });
  }

  function setShaded(on) {
    if (!clay || shaded === Boolean(on)) return;
    shaded = Boolean(on);
    root.dataset.meshLighting = shaded ? "studio" : "flat";
    for (const { group } of models.values()) useInspectionMaterial(group, shaded);
    render();
  }

  if (renderer) {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.domElement.className = "v3d-gl";
    canvasHolder.insertBefore(renderer.domElement, status);
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enablePan = true;
    controls.minZoom = 0.2;
    controls.maxZoom = 20;
    controls.addEventListener("change", () => render());
  } else {
    showError("WebGL is not available in this browser, so the 3D view cannot be shown.");
  }

  function showError(text) {
    status.hidden = false;
    status.dataset.tone = "error";
    status.textContent = text;
  }

  function showProgress() {
    if (!progress.size) {
      status.hidden = true;
      delete status.dataset.tone;
      return;
    }
    const values = [...progress.values()];
    const known = values.every((v) => v >= 0);
    const percent = known ? Math.round((values.reduce((a, b) => a + b, 0) / values.length) * 100) : null;
    status.hidden = false;
    delete status.dataset.tone;
    status.textContent = percent === null ? "Loading 3D model…" : `Loading 3D model… ${percent}%`;
  }

  function visibleSignature() {
    return [...models.values()].filter((m) => m.group.visible).map((m) => m.key).sort().join(",");
  }

  function render() {
    if (!renderer || state.disposed || canvasHolder.clientWidth < 2) return;
    renderer.render(scene, camera);
  }

  /** Orthographic camera of state.ortho for a canvas of width x height CSS pixels (API4 mapping). */
  function placeOrthoCamera(width, height) {
    const o = state.ortho;
    const halfW = width / 2 / o.scale;
    const halfH = height / 2 / o.scale;
    camera.left = -halfW;
    camera.right = halfW;
    camera.top = halfH;
    camera.bottom = -halfH;
    const target = o.view === "side" ? new THREE.Vector3(0, o.y, o.h) : new THREE.Vector3(o.h, o.y, 0);
    const direction = o.view === "side" ? new THREE.Vector3(o.sign, 0, 0) :
      new THREE.Vector3(0, 0, o.view === "back" ? 1 : -1);
    camera.position.copy(target).addScaledVector(direction, -ORTHO_DISTANCE);
    camera.up.set(0, 1, 0);
    camera.near = 0.01;
    camera.far = ORTHO_DISTANCE * 4;
    camera.zoom = 1;
    camera.lookAt(target);
    camera.updateProjectionMatrix();
  }

  function resize() {
    if (!renderer || state.disposed) return;
    const width = canvasHolder.clientWidth;
    const height = canvasHolder.clientHeight;
    if (width < 2 || height < 2) return;
    renderer.setSize(width, height, false);
    if (state.ortho) {
      placeOrthoCamera(width, height);
      render();
      return;
    }
    const half = state.span;
    const aspect = width / height;
    camera.left = -half * aspect;
    camera.right = half * aspect;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
    render();
  }

  const observer = new ResizeObserver(() => resize());
  observer.observe(canvasHolder);

  function headKeyBox() {
    const head = models.get("head");
    return head && head.group.visible ? new THREE.Box3().expandByObject(head.group) : null;
  }

  /** Frames every visible model. Neck close-up frames the head when there is one, else the top of the model. */
  function fit() {
    if (state.disposed) return;
    if (state.ortho) {
      // The orthographic view is placed by its owner (setOrtho); a refit only redraws it.
      const width = canvasHolder.clientWidth;
      const height = canvasHolder.clientHeight;
      if (width >= 2 && height >= 2) placeOrthoCamera(width, height);
      render();
      return;
    }
    // Boxes (and a skinned mesh's cached bounding box) are only right with fresh world matrices.
    for (const m of models.values()) if (m.group.visible) m.group.updateMatrixWorld(true);
    const box = new THREE.Box3();
    for (const m of models.values()) if (m.group.visible) box.expandByObject(m.group);
    if (box.isEmpty()) {
      state.fitted = false;
      return;
    }
    const size = box.getSize(new THREE.Vector3());
    const centre = box.getCenter(new THREE.Vector3());
    let target = centre.clone();
    let span = Math.max(size.y, size.x * 0.6) * (0.55 + frameMargin);
    if (state.closeUp) {
      const head = headKeyBox();
      if (head) {
        const hs = head.getSize(new THREE.Vector3());
        target = head.getCenter(new THREE.Vector3());
        target.y -= hs.y * 0.25;
        span = hs.y * 0.9;
      } else {
        target.y = box.max.y - size.y * 0.2;
        span = size.y * 0.3;
      }
    }
    const angle = THREE.MathUtils.degToRad(VIEWS.find(([name]) => name === state.view)[1]);
    const distance = Math.max(size.x, size.y, size.z) * 3 + 0.001;
    camera.position.set(target.x + Math.sin(angle) * distance, target.y, target.z + Math.cos(angle) * distance);
    camera.up.set(0, 1, 0);
    camera.near = 0.001;
    camera.far = distance * 4;
    camera.zoom = 1;
    camera.lookAt(target);
    controls?.target.copy(target);
    grid.position.set(centre.x, box.min.y, centre.z);
    grid.scale.setScalar((Math.max(size.x, size.z) * 1.5) / 2);
    state.span = span;
    state.fitted = true;
    controls?.update();
    resize();
  }

  /** Full view: keeps the user's camera, and refits only when the named part has moved out of the frame. */
  function keepInView(key) {
    if (state.ortho) {
      render();
      return;
    }
    const part = models.get(key)?.group;
    const width = canvasHolder.clientWidth;
    const height = canvasHolder.clientHeight;
    if (!part || !part.visible || state.disposed || width < 2 || height < 2 || !state.fitted) {
      render();
      return;
    }
    camera.updateMatrixWorld();
    const halfH = state.span / camera.zoom;
    const halfW = halfH * (width / height);
    const box = new THREE.Box3().expandByObject(part);
    const corner = new THREE.Vector3();
    let inside = true;
    for (const x of [box.min.x, box.max.x]) {
      for (const y of [box.min.y, box.max.y]) {
        for (const z of [box.min.z, box.max.z]) {
          corner.set(x, y, z).applyMatrix4(camera.matrixWorldInverse);
          if (Math.abs(corner.x) > halfW || Math.abs(corner.y) > halfH) inside = false;
        }
      }
    }
    if (inside) render();
    else fit();
  }

  /** Switches to the orthographic camera of API4 (see the header). The orbit controls are paused meanwhile. */
  function setOrtho(spec) {
    if (state.disposed || !spec) return;
    state.ortho = {
      view: ["side", "back"].includes(spec.view) ? spec.view : "front",
      sign: spec.sign === -1 ? -1 : 1,
      scale: Number.isFinite(spec.scale) && spec.scale > 0 ? spec.scale : 1,
      h: Number.isFinite(spec.h) ? spec.h : 0,
      y: Number.isFinite(spec.y) ? spec.y : 0,
    };
    if (controls) controls.enabled = false;
    grid.visible = false;
    const width = canvasHolder.clientWidth;
    const height = canvasHolder.clientHeight;
    if (renderer && width >= 2 && height >= 2) placeOrthoCamera(width, height);
    render();
  }

  /** Back to the orbit camera (framed on the models). */
  function clearOrtho() {
    if (!state.ortho) return;
    state.ortho = null;
    if (controls) controls.enabled = true;
    grid.visible = true;
    fit();
  }

  /** Box of one part (key) or of every visible model, in world units. Empty when nothing is shown. */
  function boundsOf(key) {
    const box = new THREE.Box3();
    for (const entry of models.values()) {
      if (!entry.group.visible) continue;
      if (key !== undefined && entry.key !== key) continue;
      box.expandByObject(entry.group);
    }
    return box;
  }

  function setToolbarVisible(on) {
    if (toolbarEl) toolbarEl.hidden = !on;
  }

  /* ----- animation (only when created with animations: true) ----- */
  let anim = null; // { group, controller, bar }
  let animToken = 0;

  function findSkinned(group) {
    let found = false;
    group.traverse((object) => {
      if (object.isSkinnedMesh && object.skeleton && object.skeleton.bones.length) found = true;
    });
    return found;
  }

  function destroyAnimation() {
    if (!anim) return;
    anim.bar.destroy();
    anim.controller.destroy();
    anim.bar.el.remove();
    anim = null;
  }

  /** Attaches the animation bar when exactly one visible model carries a (humanoid) skin. */
  async function refreshAnimations() {
    if (!animations || !renderer || state.disposed) return;
    animToken += 1;
    const token = animToken;
    const visible = [...models.values()].filter((m) => m.group.visible);
    const group = visible.length === 1 && findSkinned(visible[0].group) ? visible[0].group : null;
    if (anim && anim.group === group) {
      anim.bar.sync();
      return;
    }
    destroyAnimation();
    if (!group) return;
    let controller = null;
    try {
      controller = await createAnimationController(group);
    } catch (error) {
      console.warn("[Character Studio] animation rig inspection failed:", error);
      return;
    }
    if (state.disposed || token !== animToken) {
      controller?.destroy();
      return;
    }
    if (!controller) return; // skinned, but not a humanoid mixamorig rig
    group.traverse((object) => {
      if (object.isSkinnedMesh) object.frustumCulled = false; // posed vertices leave the bind box
    });
    const bar = createAnimationBar({ controller, render: () => render() });
    root.insertBefore(bar.el, canvasHolder);
    anim = { group, controller, bar };
  }

  function setActiveButtons() {
    for (const [name, button] of viewButtons) button.setAttribute("aria-pressed", String(name === state.view));
    closeUpToggle?.setAttribute("aria-pressed", String(state.closeUp));
  }

  function setView(name) {
    if (!VIEWS.some(([view]) => view === name)) return;
    state.view = name;
    setActiveButtons();
    fit();
    root.dispatchEvent(new CustomEvent("viewchange", {detail: {view: name, closeUp: state.closeUp}}));
  }

  function setCloseUp(on) {
    state.closeUp = Boolean(on);
    setActiveButtons();
    fit();
    root.dispatchEvent(new CustomEvent("viewchange", {detail: {view: state.view, closeUp: state.closeUp}}));
  }

  function disposeModel(key) {
    const entry = models.get(key);
    if (!entry) return;
    scene.remove(entry.group);
    useInspectionMaterial(entry.group, false);
    disposeTree(entry.group);
    models.delete(key);
  }

  function loadModel(key, url, token) {
    progress.set(key, 0);
    showProgress();
    return new Promise((resolve, reject) => {
      loader.load(
        url,
        (gltf) => resolve(gltf),
        (event) => {
          if (token !== state.token || state.disposed) return;
          if (event.lengthComputable && event.total > 0) progress.set(key, event.loaded / event.total);
          else progress.set(key, -1);
          showProgress();
        },
        (err) => reject(err),
      );
    }).then((gltf) => {
      if (token !== state.token || state.disposed) {
        disposeTree(gltf.scene);
        return null;
      }
      progress.delete(key);
      showProgress();
      unlit(gltf.scene);
      useInspectionMaterial(gltf.scene, shaded);
      const group = new THREE.Group();
      group.name = key;
      group.add(gltf.scene);
      scene.add(group);
      const entry = { key, url, group };
      models.set(key, entry);
      return entry;
    }, (err) => {
      if (token !== state.token || state.disposed) return null;
      progress.delete(key);
      showProgress();
      throw err;
    });
  }

  /**
   * Shows the models named by `wanted` ({ key: url }). A key whose url changed is reloaded, a key already loaded
   * with the same url is only shown again, and keys not in `wanted` are hidden (kept for quick switching).
   * `options.beforeFit` runs once the models are shown and before the camera is framed (use it to place parts).
   * Resolves when they are loaded. Rejects (after showing the error) when a file cannot be loaded.
   */
  async function setModels(wanted, options = {}) {
    if (state.disposed) return;
    const token = ++state.token;
    progress.clear();
    if (renderer) showProgress();
    const before = visibleSignature();
    const urls = {};
    for (const [key, url] of Object.entries(wanted || {})) if (url) urls[key] = url;
    for (const key of [...models.keys()]) {
      if (urls[key] && models.get(key).url !== urls[key]) disposeModel(key);
    }
    for (const entry of models.values()) entry.group.visible = urls[entry.key] === entry.url;
    const missing = Object.entries(urls).filter(([key]) => !models.has(key));
    if (missing.length) render(); // do not keep stale pixels visible while a revision loads
    try {
      await Promise.all(missing.map(([key, url]) => loadModel(key, url, token)));
    } catch (err) {
      if (token !== state.token || state.disposed) return;
      showError(`Could not load the 3D file: ${err?.message || "unknown error"}`);
      throw err;
    }
    if (token !== state.token || state.disposed) return;
    for (const entry of models.values()) entry.group.visible = urls[entry.key] === entry.url;
    options.beforeFit?.();
    if (missing.length || visibleSignature() !== before || !state.fitted) fit();
    else render();
    refreshAnimations().catch(() => {});
  }

  /** Drops every loaded model (their GPU memory too). The next setModels loads them again. */
  function reset() {
    state.token++;
    destroyAnimation();
    for (const key of [...models.keys()]) disposeModel(key);
    state.fitted = false;
    progress.clear();
    if (renderer) showProgress();
    render();
  }

  function part(key) {
    return models.get(key)?.group || null;
  }

  function dispose() {
    if (state.disposed) return;
    state.disposed = true;
    state.token++;
    observer.disconnect();
    destroyAnimation();
    for (const key of [...models.keys()]) disposeModel(key);
    progress.clear();
    controls?.dispose();
    clay?.dispose();
    grid.geometry.dispose();
    grid.material.dispose();
    scene.remove(grid);
    if (renderer) {
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    }
  }

  setActiveButtons();
  return {
    el: root,
    setModels,
    reset,
    part,
    fit,
    keepInView,
    render,
    setView,
    setCloseUp,
    isCloseUp: () => state.closeUp,
    setOrtho,
    clearOrtho,
    isOrtho: () => Boolean(state.ortho),
    boundsOf,
    setToolbarVisible,
    setShaded,
    currentView: () => state.view,
    hasModels: () => visibleSignature() !== "",
    dispose,
    get disposed() {
      return state.disposed;
    },
  };
}
