import { initCreation } from "/web/creation.js";
import { initSettings } from "/web/settings.js";
import { initCharacters } from "/web/characters.js";
import { initRun } from "/web/run.js";
import { getState, setState, subscribe } from "/web/store.js";

import { initAdvisor } from "/web/advisor.js";

const TABS = Array.from(document.querySelectorAll(".tabs [data-tab]"), b => b.dataset.tab);
const TAB_KEY = "characterStudio.tab";
const STATE_POLL_MS = 3000;

const pill = document.getElementById("comfy-pill");
const detail = document.getElementById("comfy-detail");
const startBtn = document.getElementById("comfy-start");
const restartBtn = document.getElementById("comfy-restart");
const restartAsk = document.getElementById("comfy-restart-ask");
const restartYes = document.getElementById("comfy-restart-yes");
const restartNo = document.getElementById("comfy-restart-no");

/**
 * Shared JSON request helper. Resolves with { ok, status, data }.
 * Network failures (server not reachable) reject with an Error that has unreachable = true.
 */
async function api(path, { method = "GET", body } = {}) {
  const init = { method, cache: "no-store", headers: {} };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch (err) {
    const error = new Error("Server not reachable.");
    error.unreachable = true;
    throw error;
  }
  let data = null;
  try {
    data = await res.json();
  } catch (err) {
    data = null;
  }
  return { ok: res.ok, status: res.status, data };
}

const characterList = initCharacters({ api });
const roster = initAdvisor({ api, refreshCharacters: characterList.refresh, openRosterCharacter: characterList.openRoster });
const run = initRun({ api });
const creation = initCreation({ api, actions: { startRun: run.start, pauseRun: run.pause, stopStage: run.stopStage } });
initSettings({ api, onSaved: () => creation.refresh() });

/* ---------- ComfyUI status (header) ---------- */

/* Restart ComfyUI: offered when ComfyUI is online and no run is active; asked inline (no browser dialog). */
function renderRestart() {
  const s = getState();
  const offered = s.comfyOnline === true && !s.comfyStarting && !(s.run && s.run.active) && !s.advisorActive;
  restartBtn.hidden = !offered;
  if (!offered) restartAsk.hidden = true;
  restartYes.disabled = false;
}

function renderComfy(comfy) {
  const state = comfy.online ? "online" : comfy.starting ? "starting" : "offline";
  const label = comfy.online ? "Online" : comfy.starting ? "Starting…" : "Offline";
  pill.className = `pill pill--${state}`;
  pill.textContent = label;
  pill.title = comfy.message || "";
  detail.textContent = comfy.online ? comfy.url || "" : comfy.message || "";
  detail.title = comfy.message || "";
  startBtn.hidden = Boolean(comfy.online || comfy.starting);
  setState({
    comfyOnline: Boolean(comfy.online),
    comfyStarting: Boolean(comfy.starting),
    comfyMessage: comfy.message || "",
  });
  renderRestart();
}

function renderServerUnreachable() {
  pill.className = "pill pill--error";
  pill.textContent = "Server not reachable";
  pill.title = "Check that the Character Studio server is running.";
  detail.textContent = "Check that the Character Studio server is running.";
  detail.title = "";
  startBtn.hidden = true;
  setState({ comfyOnline: null, comfyStarting: false, comfyMessage: "Server not reachable." });
  renderRestart();
}

let polling = false;
async function pollState() {
  if (polling) return;
  polling = true;
  const rosterRevision = roster.revision();
  try {
    const { ok, status, data } = await api("/api/state");
    if (!ok || !data || !data.comfy) {
      throw new Error((data && data.error) || `Status request failed (HTTP ${status}).`);
    }
    renderComfy(data.comfy);
    if (roster.revision() === rosterRevision) roster.update(data.advisor);
  } catch (err) {
    renderServerUnreachable();
    roster.render();
  } finally {
    polling = false;
  }
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    const { ok, data, status } = await api("/api/comfy/start", { method: "POST" });
    if (!ok || !data || !data.comfy) {
      throw new Error((data && data.error) || `Start request failed (HTTP ${status}).`);
    }
    renderComfy(data.comfy);
  } catch (err) {
    detail.textContent = err.unreachable ? err.message : `Could not start ComfyUI: ${err.message}`;
    detail.title = "";
  } finally {
    startBtn.disabled = false;
  }
});

restartBtn.addEventListener("click", () => {
  restartBtn.hidden = true;
  restartAsk.hidden = false;
  restartYes.focus();
});
restartNo.addEventListener("click", () => {
  restartAsk.hidden = true;
  renderRestart();
});
restartYes.addEventListener("click", async () => {
  restartYes.disabled = true;
  try {
    const { ok, data, status } = await api("/api/comfy/restart", { method: "POST" });
    if (!ok || !data || !data.comfy) {
      throw new Error((data && data.error) || `Restart request failed (HTTP ${status}).`);
    }
    renderComfy(data.comfy);
  } catch (err) {
    detail.textContent = err.unreachable ? err.message : `Could not restart ComfyUI: ${err.message}`;
    detail.title = "";
  } finally {
    restartAsk.hidden = true;
    restartYes.disabled = false;
    renderRestart();
  }
});
subscribe(renderRestart);
renderRestart();

pollState();
setInterval(pollState, STATE_POLL_MS);

/* ---------- Tabs ---------- */

const tabButtons = Object.fromEntries(TABS.map((t) => [t, document.getElementById(`tab-${t}`)]));
const workspace = document.getElementById("panel-creation");

function readSavedTab() {
  try {
    const saved = localStorage.getItem(TAB_KEY);
    return TABS.includes(saved) ? saved : "creation";
  } catch (err) {
    return "creation";
  }
}

function saveTab(name) {
  try {
    localStorage.setItem(TAB_KEY, name);
  } catch (err) {
    /* storage unavailable: the tab just will not be remembered */
  }
}

function showTab(name, { remember = true } = {}) {
  for (const t of TABS) {
    const on = t === name;
    tabButtons[t].setAttribute("aria-selected", String(on));
    tabButtons[t].tabIndex = on ? 0 : -1;

  }
  workspace.hidden = name === "settings";
  document.getElementById("panel-settings").hidden = !workspace.hidden;
  if (!workspace.hidden) workspace.setAttribute("aria-labelledby", "tab-" + name);
  creation.setActive(!workspace.hidden, name);
  if (remember) saveTab(name);
}

for (const t of TABS) {
  tabButtons[t].addEventListener("click", () => showTab(t));
}

document.querySelector(".tabs").addEventListener("keydown", (event) => {
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  const current = TABS.findIndex((t) => tabButtons[t] === document.activeElement);
  if (current < 0) return;
  const step = event.key === "ArrowRight" ? 1 : -1;
  const next = TABS[(current + step + TABS.length) % TABS.length];
  showTab(next);
  tabButtons[next].focus();
  event.preventDefault();
});

showTab(readSavedTab(), { remember: false });
