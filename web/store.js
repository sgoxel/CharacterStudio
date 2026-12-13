/* Shared client state for the Character Studio page. Plain object plus subscribers. */

const state = {
  comfyOnline: null, // true | false | null (not known yet)
  comfyStarting: false,
  advisorActive: false,
  comfyMessage: "",
  viewedCharacter: null, // Browsing only; never changes what the runner owns.
  character: null, // {folder, name} | null
  run: null, // last GET /api/run body
  runKey: "", // changes when the run or the active stage's status changes
};

const listeners = new Set();

export function getState() {
  return state;
}

export function setState(patch) {
  let changed = false;
  for (const [key, value] of Object.entries(patch)) {
    if (state[key] !== value) {
      state[key] = value;
      changed = true;
    }
  }
  if (!changed) return;
  for (const fn of [...listeners]) {
    try {
      fn(state);
    } catch (err) {
      console.error(err);
    }
  }
}

/** The route index is presentation only. APIs, runs and files keep the workflow ID. */
export function stageCaption(id, route = state.route) {
  if (id == null) return "";
  const position = route?.displayStages?.[id];
  return position != null ? `Stage ${position}` : `ID ${id}`;
}

export function showStageReferences(text, route = state.route) {
  if (!text || !route?.displayStages) return text;
  return text.replace(/\bStage\s+(\d+)\b/gi, (_, id) => stageCaption(id, route));
}

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** Why runs cannot start right now, or null when they can. */
export function runGate(s = state) {
  if (s.advisorActive) return "Pause or stop the Advisor batch to run stages manually.";
  if (s.comfyOnline !== true) {
    if (s.comfyOnline === false) {
      return s.comfyStarting
        ? "ComfyUI is starting. Runs can start once it is online."
        : "ComfyUI is offline. Start it from the header first.";
    }
    return s.comfyMessage || "Checking ComfyUI…";
  }
  if (s.viewedCharacter) return "Viewing only. Click Open once the runner is free to edit or run this character.";
  if (!s.character) return "Create or open a character first.";
  if (s.run && s.run.stopping) return "The queue is stopping. Wait before adding stages.";
  return null;
}
