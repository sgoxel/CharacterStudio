import * as THREE from "/web/vendor/three/three.module.js";

/*
 * Animation engine for Character Studio v2: plays the v1 Mixamo clip packs on a rigged model.
 *
 * This is the playback algorithm of the game's PlayCanvas engine (public/animations/action-adventure/
 * player.js) ported to three.js. The clip JSONs and the manifests are used exactly as they are:
 * `rotations` holds one delta quaternion per bone per frame (delta against the source rest pose),
 * `hip` the root position track, `sourceHipHeight` the source skeleton's hip height. Per frame:
 *
 *   world = delta(source, frame) x reference        (reference = the bone's bind rotation)
 *   local = parentWorld^-1 x world                  (with a hemisphere flip against the last frame)
 *   hips  = (hip[frame] - hip[0]) x (ourHipHeight / sourceHipHeight), in the parent's frame
 *
 * Packs: the action-adventure pack stands alone; a locomotion profile (female, male) merges its clips
 * over it, exactly like the game's loadPack. The clip file of a manifest entry is the manifest's own
 * folder plus `<id>.json` (the ids and file names match; the manifest `url` field points at the game's
 * own root and is not used here).
 *
 * Poses are one-frame clips: a pose gives a delta quaternion per bone (axis and degrees in the rest
 * frame, which for the Studio rigs is the world frame) and an optional hips offset in metres, and is
 * compiled and applied through the same code path as an animation clip.
 */

/** The game's legacy (pre-mixamorig) bone name map, kept so older exported meshes also play. */
const LEGACY = {
  Hips: "Hips",
  Spine: "Spine1",
  Head: "Head",
  "Arm.L": "LeftArm",
  "Forearm.L": "LeftForeArm",
  "Arm.R": "RightArm",
  "Forearm.R": "RightForeArm",
  "Thigh.L": "LeftUpLeg",
  "Shin.L": "LeftLeg",
  "Thigh.R": "RightUpLeg",
  "Shin.R": "RightLeg",
};

// three.js GLTFLoader strips punctuation from node names ("mixamorig:Hips" loads as "mixamorigHips",
// "Arm.L" as "ArmL"), so clip bones are matched with all separators removed.
function flatten(name) {
  return name.replace(/[:\s._-]/g, "");
}

const LEGACY_FLAT = Object.fromEntries(Object.entries(LEGACY).map(([key, value]) => [flatten(key), value]));

/** The clip bone name a loaded bone stands for, or null. */
function sourceName(name) {
  if (name.startsWith("mixamorig:")) return name.slice("mixamorig:".length);
  const flat = flatten(name);
  if (/^mixamorig/i.test(flat)) return flat.slice("mixamorig".length);
  return LEGACY[name] || LEGACY_FLAT[flat] || null;
}

export const PROFILES = [
  { id: "action-adventure", name: "Action Adventure", manifest: "animations/action-adventure/manifest.json" },
  { id: "female", name: "Female locomotion", manifest: "animations/basic-locomotion/female/manifest.json" },
  { id: "male", name: "Male locomotion", manifest: "animations/basic-locomotion/male/manifest.json" },
];

const PACK_ROOT = new URL(".", import.meta.url); // the folder that holds the "animations/" tree
const manifestCache = new Map(); // manifest url -> promise of the (merged) pack

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url.pathname.split("/").pop()}`);
  return response.json();
}

/** Loads one profile's clip list; locomotion profiles merge their clips over action-adventure (player.js rule). */
export function loadPack(profileId) {
  const profile = PROFILES.find((entry) => entry.id === profileId);
  if (!profile) return Promise.reject(new Error(`Unknown animation profile: ${profileId}`));
  const url = new URL(profile.manifest, PACK_ROOT).href;
  if (!manifestCache.has(url)) {
    const load = async () => {
      const base = new URL(".", url).href; // "animations/<profile>/" resolves the manifest's own urls
      const primary = await getJson(url);
      const clips = new Map();
      if (profileId !== "action-adventure") {
        const action = await loadPack("action-adventure");
        for (const entry of action.clips) clips.set(entry.id, { ...entry, pack: "action-adventure" });
      }
      for (const entry of primary.clips) {
        clips.set(entry.id, { ...entry, url: new URL(`${entry.id}.json`, base).href, pack: profileId });
      }
      const merged = { ...primary, profile: profileId, name: primary.name || profile.name, clips: [...clips.values()] };
      for (const id of Object.values(merged.defaults || {})) {
        if (!clips.has(id)) throw new Error(`Missing default animation ${id} in ${profileId}`);
      }
      return merged;
    };
    manifestCache.set(url, load().catch((error) => {
      manifestCache.delete(url);
      throw error;
    }));
  }
  return manifestCache.get(url);
}

/**
 * Collects the humanoid joints of a loaded model in its bind state (call before anything is posed).
 * Returns [{bone, source, rest position/rotation, reference, parentRotation, parentInverse, height}]
 * or null when the mesh carries no usable humanoid skin.
 */
export function inspectRig(root) {
  root.updateWorldMatrix(true, true);
  const meshes = [];
  root.traverse((object) => {
    if (object.isSkinnedMesh && object.skeleton) meshes.push(object);
  });
  if (!meshes.length) return null;
  const bones = [...new Set(meshes.flatMap((mesh) => mesh.skeleton.bones))];
  const rootWorldInverse = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const rootQuatInverse = new THREE.Quaternion().setFromRotationMatrix(root.matrixWorld).invert();

  const joints = [];
  const byBone = new Map();
  for (const bone of bones) {
    const source = sourceName(bone.name);
    if (!source) continue;
    // Rigify exports hierarchical rest rotations; clip deltas are defined in model space.
    const rotation = new THREE.Quaternion().copy(rootQuatInverse).multiply(bone.getWorldQuaternion(new THREE.Quaternion()));
    const reference = rotation.clone();
    // Older Studio meshes bind their arms down; use a horizontal reference frame so a source T-pose
    // does not rotate an already lowered arm down a second time (player.js inspectRig).
    if (!/^mixamorig/i.test(flatten(bone.name)) && /^(Left|Right)(Arm|ForeArm)$/.test(source)) {
      const axis = new THREE.Vector3(0, 1, 0).applyQuaternion(rotation).normalize();
      const desired = new THREE.Vector3(source.startsWith("Left") ? 1 : -1, 0, 0);
      reference.copy(new THREE.Quaternion().setFromUnitVectors(axis, desired).multiply(rotation));
    }
    const parentWorld = new THREE.Matrix4();
    if (bone.parent) parentWorld.multiplyMatrices(rootWorldInverse, bone.parent.matrixWorld);
    const height = new THREE.Vector3().setFromMatrixPosition(bone.matrixWorld).applyMatrix4(rootWorldInverse).y;
    const joint = {
      bone,
      source,
      restPosition: bone.position.clone(),
      restRotation: bone.quaternion.clone(),
      reference,
      parentRotation: new THREE.Quaternion().setFromRotationMatrix(parentWorld),
      parentInverse: parentWorld.clone().invert(),
      parent: null,
      height,
    };
    byBone.set(bone, joint);
    joints.push(joint);
  }
  for (const joint of joints) {
    if (joint.bone.parent) joint.parent = byBone.get(joint.bone.parent) || null;
  }
  if (!joints.some((joint) => joint.source === "Hips") || !joints.some((joint) => joint.source === "LeftArm")) {
    return null;
  }
  return joints;
}

/** One frame of a clip: the delta quaternion of `source` (identity when the clip does not carry it). */
function deltaAt(clip, sourceIndex, source, frame) {
  const index = sourceIndex.get(source);
  if (index === undefined) return null;
  const offset = (frame * clip.bones.length + index) * 4;
  return new THREE.Quaternion(
    clip.rotations[offset],
    clip.rotations[offset + 1],
    clip.rotations[offset + 2],
    clip.rotations[offset + 3],
  );
}

/**
 * Bakes every frame of a clip into per-bone local quaternion tracks (the player.js compile step).
 * Returns {frames: [{bone, quats}], hips: {bone, positions} | null, count, duration, loop}.
 */
export function compileClip(joints, clip, inPlace) {
  const sourceIndex = new Map(clip.bones.map((name, index) => [name, index]));
  const count = clip.frameCount;
  const frames = [];
  const scratchWorld = new THREE.Quaternion();
  const scratchParent = new THREE.Quaternion();

  for (const joint of joints) {
    if (!sourceIndex.has(joint.source)) continue;
    const quats = new Float32Array(count * 4);
    let previous = null;
    for (let frame = 0; frame < count; frame += 1) {
      const delta = deltaAt(clip, sourceIndex, joint.source, frame);
      scratchWorld.copy(delta ? delta.multiply(joint.reference) : joint.reference);
      const parent = joint.parent;
      if (parent) {
        const parentDelta = deltaAt(clip, sourceIndex, parent.source, frame);
        scratchParent.copy(parentDelta ? parentDelta.multiply(parent.reference) : parent.reference);
      } else {
        scratchParent.copy(joint.parentRotation);
      }
      const local = scratchParent.invert().multiply(scratchWorld).normalize();
      if (previous && previous.dot(local) < 0) local.set(-local.x, -local.y, -local.z, -local.w);
      quats.set([local.x, local.y, local.z, local.w], frame * 4);
      previous = local.clone();
    }
    frames.push({ bone: joint.bone, quats });
  }

  let hips = null;
  const hipsJoint = joints.find((joint) => joint.source === "Hips");
  if (hipsJoint && clip.hip && clip.hip.length >= count * 3) {
    if (!(clip.sourceHipHeight > 0)) throw new Error("Invalid source skeleton height");
    const ratio = hipsJoint.height / clip.sourceHipHeight;
    const positions = new Float32Array(count * 3);
    const point = new THREE.Vector3();
    for (let frame = 0; frame < count; frame += 1) {
      point.set(
        inPlace ? 0 : clip.hip[frame * 3] - clip.hip[0],
        clip.hip[frame * 3 + 1],
        inPlace ? 0 : clip.hip[frame * 3 + 2] - clip.hip[2],
      );
      point.multiplyScalar(ratio).applyMatrix4(hipsJoint.parentInverse).add(hipsJoint.restPosition);
      positions.set([point.x, point.y, point.z], frame * 3);
    }
    hips = { bone: hipsJoint.bone, positions };
  }
  return { frames, hips, count, duration: clip.duration, loop: Boolean(clip.loop) };
}

/**
 * Bakes a pose (one-frame clip): `rotations` maps source bone name -> {axis:[x,y,z], degrees},
 * `hips` an optional [x, y, z] offset in metres. Bones the pose does not mention return to rest.
 */
export function compilePose(joints, pose) {
  const frames = [];
  for (const joint of joints) {
    const bend = (pose.rotations || {})[joint.source];
    const local = joint.restRotation.clone();
    if (bend) {
      const delta = new THREE.Quaternion().setFromAxisAngle(
        new THREE.Vector3(...bend.axis).normalize(),
        THREE.MathUtils.degToRad(bend.degrees),
      );
      // The delta lives in the rest frame; chain it against the parent's delta like a clip would.
      const world = delta.multiply(joint.reference);
      const parent = joint.parent;
      const parentBend = parent && (pose.rotations || {})[parent.source];
      const parentWorld = parent
        ? (parentBend
            ? new THREE.Quaternion()
                .setFromAxisAngle(new THREE.Vector3(...parentBend.axis).normalize(), THREE.MathUtils.degToRad(parentBend.degrees))
                .multiply(parent.reference)
            : parent.reference.clone()
        )
        : joint.parentRotation.clone();
      local.copy(parentWorld.invert().multiply(world).normalize());
    }
    frames.push({ bone: joint.bone, quats: new Float32Array([local.x, local.y, local.z, local.w]) });
  }
  let hips = null;
  const hipsJoint = joints.find((joint) => joint.source === "Hips");
  if (hipsJoint) {
    const point = new THREE.Vector3(...(pose.hips || [0, 0, 0])).applyMatrix4(hipsJoint.parentInverse).add(hipsJoint.restPosition);
    hips = { bone: hipsJoint.bone, positions: new Float32Array([point.x, point.y, point.z]) };
  }
  return { frames, hips, count: 1, duration: 0, loop: false };
}

/** Writes a compiled frame (fractional `frame`, slerped) onto the bones. */
const slerpA = new THREE.Quaternion();
const slerpB = new THREE.Quaternion();

export function applyCompilation(compilation, frame) {
  const last = compilation.count - 1;
  const index = Math.max(0, Math.min(last, Math.floor(frame)));
  const next = Math.min(last, index + 1);
  const blend = frame - index;
  for (const track of compilation.frames) {
    // Quaternion.slerpFlat only addresses plain number arrays, so slerp through scratch quaternions.
    track.bone.quaternion.slerpQuaternions(
      slerpA.fromArray(track.quats, index * 4),
      slerpB.fromArray(track.quats, next * 4),
      blend,
    );
  }
  if (compilation.hips) {
    const hips = compilation.hips;
    hips.bone.position.set(
      THREE.MathUtils.lerp(hips.positions[index * 3], hips.positions[next * 3], blend),
      THREE.MathUtils.lerp(hips.positions[index * 3 + 1], hips.positions[next * 3 + 1], blend),
      THREE.MathUtils.lerp(hips.positions[index * 3 + 2], hips.positions[next * 3 + 2], blend),
    );
  }
}

/** Review poses (rest frame: +x = the character's left, +y up, +z the face direction). */
export const POSES = [
  { id: "rest", name: "T-pose (rest)", rotations: {} },
  {
    id: "arms-down",
    name: "Arms down (A-pose)",
    rotations: {
      LeftArm: { axis: [0, 0, 1], degrees: -72 },
      RightArm: { axis: [0, 0, 1], degrees: 72 },
      LeftForeArm: { axis: [0, 1, 0], degrees: -25 },
      RightForeArm: { axis: [0, 1, 0], degrees: 25 },
    },
  },
  {
    id: "elbows",
    name: "Elbows bent",
    rotations: {
      LeftForeArm: { axis: [0, 1, 0], degrees: -45 },
      RightForeArm: { axis: [0, 1, 0], degrees: 45 },
    },
  },
  {
    id: "knees",
    name: "Knees bent",
    rotations: {
      LeftLeg: { axis: [1, 0, 0], degrees: 60 },
      RightLeg: { axis: [1, 0, 0], degrees: 60 },
    },
    hips: [0, -0.1, 0],
  },
  {
    id: "bend",
    name: "Bend (weight check)",
    rotations: {
      LeftForeArm: { axis: [0, 1, 0], degrees: -50 },
      RightForeArm: { axis: [0, 1, 0], degrees: 50 },
      LeftLeg: { axis: [1, 0, 0], degrees: 55 },
      RightLeg: { axis: [1, 0, 0], degrees: 55 },
      Spine1: { axis: [1, 0, 0], degrees: 8 },
    },
    hips: [0, -0.09, 0],
  },
  {
    id: "sit",
    name: "Sit",
    rotations: {
      LeftUpLeg: { axis: [1, 0, 0], degrees: -85 },
      RightUpLeg: { axis: [1, 0, 0], degrees: -85 },
      LeftLeg: { axis: [1, 0, 0], degrees: 75 },
      RightLeg: { axis: [1, 0, 0], degrees: 75 },
      Spine1: { axis: [1, 0, 0], degrees: 10 },
    },
    hips: [0, -0.28, 0],
  },
  {
    id: "wave",
    name: "Wave",
    rotations: {
      RightArm: { axis: [0, 0, 1], degrees: -55 },
      RightForeArm: { axis: [0, 1, 0], degrees: 70 },
      Head: { axis: [0, 1, 0], degrees: -8 },
    },
  },
];

/**
 * One model's animation player: pack and clip loading with caches, compile-per-clip, a clock with
 * pause / rate / loop handling and the pose presets. `update(dt)` advances the clock and poses the
 * bones; the caller redraws when it returns true.
 */
export async function createAnimationController(root, { profile = "action-adventure", onStatus = () => {} } = {}) {
  const joints = inspectRig(root);
  if (!joints) return null;
  const clipCache = new Map(); // clip url -> promise of its json
  const trackCache = new Map(); // `${profile}|${id}|${inPlace}` -> compilation
  const state = {
    profile,
    clips: [],
    entry: null, // manifest entry of the current clip (null for a pose or rest)
    pose: null, // pose object of the current pose
    mode: "rest",
    compilation: null,
    time: 0,
    playing: false,
    rate: 1,
    inPlace: true,
    alive: true,
    generation: 0,
  };

  async function loadClip(entry) {
    if (!clipCache.has(entry.url)) {
      clipCache.set(entry.url, getJson(entry.url).catch((error) => {
        clipCache.delete(entry.url);
        throw error;
      }));
    }
    const clip = await clipCache.get(entry.url);
    return { ...clip, loop: entry.loop, duration: entry.duration || clip.duration };
  }

  async function setProfile(id) {
    const pack = await loadPack(id);
    if (!state.alive) return null;
    state.profile = id;
    state.clips = pack.clips;
    return pack;
  }

  async function showCompilation(compilation, { mode, entry = null, pose = null, play }) {
    state.compilation = compilation;
    state.mode = mode;
    state.entry = entry;
    state.pose = pose;
    state.time = 0;
    state.playing = Boolean(play) && compilation.duration > 0;
    applyCompilation(compilation, 0);
    if (play && entry) onStatus(`Mixamo · ${entry.name}`);
  }

  const controller = {
    joints: joints.length,
    get profile() {
      return state.profile;
    },
    get clips() {
      return state.clips;
    },
    get mode() {
      return state.mode;
    },
    get poseId() {
      return state.pose ? state.pose.id : "";
    },
    get playing() {
      return state.playing;
    },
    get rate() {
      return state.rate;
    },
    get inPlace() {
      return state.inPlace;
    },
    get duration() {
      return state.compilation ? state.compilation.duration : 0;
    },
    get time() {
      return state.time;
    },
    get frame() {
      const compilation = state.compilation;
      if (!compilation) return 0;
      return compilation.duration > 0 ? (state.time / compilation.duration) * (compilation.count - 1) : 0;
    },
    poses: POSES,
    async init() {
      return setProfile(state.profile);
    },
    async selectProfile(id) {
      const pack = await setProfile(id);
      if (!pack) return null;
      const keep = state.entry && state.clips.some((entry) => entry.id === state.entry.id);
      if (keep) return controller.selectClip(state.entry.id);
      return controller.reset();
    },
    async selectClip(id) {
      const ticket = ++state.generation;
      const entry = state.clips.find((clip) => clip.id === id);
      if (!entry) throw new Error(`Animation absent from this pack: ${id}`);
      onStatus(`Loading ${entry.name}…`);
      const cacheKey = `${state.profile}|${id}|${state.inPlace}`;
      try {
        let compilation = trackCache.get(cacheKey);
        if (!compilation) {
          const clip = await loadClip(entry);
          compilation = compileClip(joints, clip, state.inPlace);
          trackCache.set(cacheKey, compilation);
        }
        if (!state.alive || ticket !== state.generation) return;
        await showCompilation(compilation, { mode: id, entry, play: true });
      } catch (error) {
        if (state.alive && ticket === state.generation) onStatus(error.message, true);
        throw error;
      }
    },
    selectPose(poseId) {
      const pose = POSES.find((entry) => entry.id === poseId) || POSES[0];
      const compilation = compilePose(joints, pose);
      state.generation += 1;
      if (pose.id === "rest") {
        controller.reset();
        onStatus("T-pose (rest)");
        return;
      }
      showCompilation(compilation, { mode: `pose:${pose.id}`, pose, play: false });
      onStatus(`Pose · ${pose.name}`);
    },
    play() {
      if (!state.compilation || state.compilation.duration <= 0) return;
      state.playing = true;
    },
    pause() {
      state.playing = false;
    },
    setRate(value) {
      state.rate = Math.max(0.25, Math.min(2, Number(value) || 1));
    },
    setTime(ratio) {
      const compilation = state.compilation;
      if (!compilation || compilation.duration <= 0) return;
      state.time = Math.max(0, Math.min(1, Number(ratio) || 0)) * compilation.duration;
      applyCompilation(compilation, controller.frame);
    },
    setInPlace(value) {
      const next = Boolean(value);
      if (state.inPlace === next || !state.entry) return Promise.resolve();
      const ticket = ++state.generation;
      const entry = state.entry;
      state.inPlace = next;
      const cacheKey = `${state.profile}|${entry.id}|${next}`;
      if (trackCache.has(cacheKey)) {
        return showCompilation(trackCache.get(cacheKey), { mode: entry.id, entry, play: state.playing });
      }
      return loadClip(entry).then((clip) => {
        if (!state.alive || ticket !== state.generation) return;
        const compilation = compileClip(joints, clip, next);
        trackCache.set(cacheKey, compilation);
        return showCompilation(compilation, { mode: entry.id, entry, play: state.playing });
      });
    },
    /** Advances the clock and poses the bones; true when a redraw is needed. */
    update(dt) {
      const compilation = state.compilation;
      if (!state.playing || !compilation || compilation.duration <= 0) return false;
      state.time += dt * state.rate;
      if (state.time >= compilation.duration) {
        if (compilation.loop) state.time %= compilation.duration;
        else {
          state.time = compilation.duration;
          state.playing = false;
          onStatus(`Mixamo · ${state.entry ? state.entry.name : ""} (end)`);
        }
      }
      applyCompilation(compilation, controller.frame);
      return true;
    },
    reset() {
      state.generation += 1;
      state.compilation = null;
      state.entry = null;
      state.pose = null;
      state.mode = "rest";
      state.time = 0;
      state.playing = false;
      for (const joint of joints) {
        joint.bone.position.copy(joint.restPosition);
        joint.bone.quaternion.copy(joint.restRotation);
      }
    },
    destroy() {
      state.alive = false;
      state.generation += 1;
      controller.reset();
    },
    setOnStatus(handler) {
      if (typeof handler === "function") onStatus = handler;
    },
  };
  return controller;
}
