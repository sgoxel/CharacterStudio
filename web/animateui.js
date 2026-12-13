import { PROFILES } from "/web/animpack.js";

/*
 * Animation and pose toolbar for the shared 3D viewer (shown when a rigged model is loaded).
 * One row: pack / clip / pose pickers, play, frame scrubber, speed, in-place, status. The playback
 * itself lives in animpack.js; this row only drives it and redraws the viewer while playing.
 *
 *   const bar = createAnimationBar({ controller, render });
 *   viewerRoot.append(bar.el);   // the bar stops its own animation loop on destroy()
 */

const SPEEDS = [0.25, 0.5, 0.75, 1, 1.5, 2];

function option(select, value, label) {
  const element = document.createElement("option");
  element.value = value;
  element.textContent = label;
  select.append(element);
}

function label(text, control) {
  const wrap = document.createElement("label");
  const caption = document.createElement("span");
  caption.textContent = text;
  wrap.append(caption, control);
  return wrap;
}

export function createAnimationBar({ controller, render }) {
  const root = document.createElement("div");
  root.className = "v3d-anim";
  root.setAttribute("role", "toolbar");
  root.setAttribute("aria-label", "Animation and pose");

  const packSelect = document.createElement("select");
  packSelect.className = "anim-pack";
  packSelect.setAttribute("aria-label", "Animation pack");
  const clipSelect = document.createElement("select");
  clipSelect.className = "anim-clip";
  clipSelect.setAttribute("aria-label", "Animation clip");
  const poseSelect = document.createElement("select");
  poseSelect.className = "anim-pose";
  poseSelect.setAttribute("aria-label", "Pose");
  const playButton = document.createElement("button");
  playButton.type = "button";
  playButton.className = "v3d-toggle anim-play";
  const scrub = document.createElement("input");
  scrub.type = "range";
  scrub.className = "anim-scrub";
  scrub.min = "0";
  scrub.max = "1000";
  scrub.value = "0";
  scrub.setAttribute("aria-label", "Frame");
  const timeText = document.createElement("span");
  timeText.className = "anim-time";
  timeText.textContent = "0.00 s";
  const speedSelect = document.createElement("select");
  speedSelect.className = "anim-speed";
  speedSelect.setAttribute("aria-label", "Speed");
  for (const speed of SPEEDS) option(speedSelect, String(speed), `${speed}×`);
  speedSelect.value = "1";
  const inPlaceBox = document.createElement("input");
  inPlaceBox.type = "checkbox";
  inPlaceBox.checked = controller.inPlace;
  const inPlaceLabel = document.createElement("label");
  inPlaceLabel.className = "anim-inplace";
  inPlaceLabel.append(inPlaceBox, document.createTextNode(" In place"));
  const status = document.createElement("span");
  status.className = "anim-status";
  status.setAttribute("role", "status");

  root.append(
    label("Pack", packSelect),
    label("Clip", clipSelect),
    label("Pose", poseSelect),
    playButton,
    scrub,
    timeText,
    label("Speed", speedSelect),
    inPlaceLabel,
    status,
  );

  let disposed = false;
  let raf = 0;
  let running = false;
  let lastTime = 0;

  controller.setOnStatus(setStatus);

  for (const profile of PROFILES) option(packSelect, profile.id, profile.name);
  packSelect.value = controller.profile;
  option(clipSelect, "", "— none —");
  for (const pose of controller.poses) option(poseSelect, pose.id, pose.name);
  poseSelect.value = "rest";

  function setStatus(text, isError) {
    status.textContent = text;
    if (isError) status.dataset.tone = "error";
    else delete status.dataset.tone;
  }

  function fillClips() {
    clipSelect.replaceChildren();
    option(clipSelect, "", "— none —");
    const current = controller.mode;
    for (const clip of controller.clips) option(clipSelect, clip.id, clip.name);
    if (controller.clips.some((clip) => clip.id === current)) clipSelect.value = current;
  }

  function sync() {
    if (disposed) return;
    const duration = controller.duration;
    playButton.textContent = controller.playing ? "Pause" : "Play";
    playButton.setAttribute("aria-pressed", String(controller.playing));
    playButton.disabled = duration <= 0;
    scrub.disabled = duration <= 0;
    scrub.value = String(Math.round((duration > 0 ? controller.time / duration : 0) * 1000));
    timeText.textContent = `${controller.time.toFixed(2)} / ${duration.toFixed(2)} s`;
    const mode = controller.mode;
    const shown = mode === "rest" || mode.startsWith("pose:") ? "" : mode;
    if (clipSelect.value !== shown) clipSelect.value = shown;
    const poseId = controller.poseId || "rest";
    if (poseSelect.value !== poseId) {
      poseSelect.value = poseId;
    }
  }

  /* ----- animation loop (runs only while playing; no timer when paused) ----- */
  function startLoop() {
    if (running || disposed) return;
    running = true;
    lastTime = performance.now();
    const step = (now) => {
      raf = 0;
      if (disposed) {
        running = false;
        return;
      }
      const dt = Math.min(0.1, Math.max(0, (now - lastTime) / 1000));
      lastTime = now;
      if (controller.update(dt)) render();
      sync();
      if (controller.playing) raf = requestAnimationFrame(step);
      else {
        running = false;
        render();
      }
    };
    raf = requestAnimationFrame(step);
  }

  /* ----- controls ----- */
  packSelect.addEventListener("change", () => {
    setStatus(`Loading ${packSelect.selectedOptions[0].textContent}…`);
    controller
      .selectProfile(packSelect.value)
      .then(() => {
        fillClips();
        setStatus(controller.mode === "rest" ? "" : `Pack · ${packSelect.selectedOptions[0].textContent}`);
        sync();
        startLoop();
      })
      .catch(() => setStatus("Animation pack unavailable.", true));
  });

  clipSelect.addEventListener("change", () => {
    if (!clipSelect.value) {
      controller.selectPose("rest");
      sync();
      return;
    }
    controller.selectClip(clipSelect.value).then(() => {
      sync();
      startLoop();
    }, () => {});
  });

  poseSelect.addEventListener("change", () => {
    controller.selectPose(poseSelect.value);
    if (clipSelect.value && poseSelect.value !== "rest") clipSelect.value = "";
    sync();
    render();
  });

  playButton.addEventListener("click", () => {
    if (controller.playing) controller.pause();
    else {
      if (controller.duration > 0 && controller.time >= controller.duration) controller.setTime(0);
      controller.play();
      startLoop();
    }
    sync();
    render();
  });

  scrub.addEventListener("input", () => {
    controller.pause();
    controller.setTime(Number(scrub.value) / 1000);
    sync();
    render();
  });

  speedSelect.addEventListener("change", () => controller.setRate(Number(speedSelect.value)));

  inPlaceBox.addEventListener("change", () => {
    Promise.resolve(controller.setInPlace(inPlaceBox.checked)).then(() => {
      sync();
      startLoop();
    }, () => {});
  });

  /* ----- start ----- */
  setStatus("Loading animations…");
  Promise.resolve(controller.init())
    .then((pack) => {
      if (disposed || !pack) return;
      setStatus(`${pack.clips.length} clips · ${controller.joints} bones`);
      fillClips();
      sync();
    })
    .catch(() => setStatus("Animation pack unavailable.", true));

  return {
    el: root,
    sync,
    destroy() {
      disposed = true;
      running = false;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
    },
  };
}
