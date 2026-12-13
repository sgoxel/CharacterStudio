import { getState, setState, subscribe, runGate, stageCaption, showStageReferences } from "/web/store.js";

/* Run toolbar (Run all, Stop, run message) and the /api/run poll loop. */

const ACTIVE_POLL_MS = 2000;
const IDLE_POLL_MS = 10000;

export function initRun({ api }) {
  const runAllBtn = document.getElementById("run-all");
  const stopBtn = document.getElementById("run-stop");
  const pauseBtn = document.getElementById("run-pause");
  const messageEl = document.getElementById("run-message");

  const progressEl = document.getElementById("run-progress");
  const nodeEl = document.getElementById("run-node");
  const nodeCountEl = document.getElementById("run-node-count");
  const barEl = document.getElementById("run-progress-bar");
  const fillEl = document.getElementById("run-progress-fill");
  const percentEl = document.getElementById("run-progress-percent");
  const detailEl = document.getElementById("run-progress-detail");
  const stepsEl = document.getElementById("run-steps");
  const stepGroups = new Map();
  const historyEl = document.getElementById("run-history");
  const detailsToggle = document.getElementById("run-details-toggle");
  detailsToggle.addEventListener("click", () => historyEl.showModal());
  let lastPollAt = 0;

  let timer = null;
  let polling = false;
  let stopping = false;
  let lastRun = null;
  let clientError = "";
  let wasActive = false;
  let finishedMessage = ""; // the message of a run this page saw finish (the server keeps only the last one)

  function runKey(run) {
    const current = run.current || {};
    return [
      Boolean(run.active),
      current.stage ?? "",
      current.status ?? "",
      (run.stages || []).join(","),
      (run.pending || []).join(","), Boolean(run.paused), Boolean(run.stopping), run.executing ?? "",
    ].join("|");
  }

  function duration(seconds) {
    seconds = Math.max(0, Math.floor(seconds));
    return seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
  }

  function renderSteps(run) {
    const groups = run.steps || [];
    const keys = new Set();
    detailsToggle.hidden = groups.length === 0;
    for (const group of groups) {
      const key = `${group.stage}:${group.attempt}`;
      keys.add(key);
      const active = run.active && run.current?.stage === group.stage
        && (group.status === "queued" || group.nodes.some(node => node.status === "running"));
      let view = stepGroups.get(key);
      if (!view) {
        const element = document.createElement("details");
        element.className = "run-step-group";
        element.open = active;
        const summary = document.createElement("summary");
        const rows = document.createElement("div");
        rows.className = "run-step-rows";
        element.append(summary, rows);
        stepsEl.append(element);
        view = { element, summary, rows, nodes: new Map() };
        stepGroups.set(key, view);
      }
      if (!historyEl.open) view.element.open = active;
      const completed = group.nodes.filter(node => ["finished", "cached"].includes(node.status)).length;
      view.summary.textContent = `${stageCaption(group.stage)}${group.attempt > 1 ? ` · Attempt ${group.attempt}` : ""} · ${completed}/${group.nodes.length} steps completed · ${group.status}`;
      const nodeIds = new Set(group.nodes.map(node => node.id));
      for (const [id, row] of view.nodes) {
        if (!nodeIds.has(id)) { row.element.remove(); view.nodes.delete(id); }
      }
      for (const node of group.nodes) {
        let row = view.nodes.get(node.id);
        if (!row) {
          const element = document.createElement("div");
          element.className = "run-step";
          element.dataset.nodeId = node.id;
          const title = document.createElement("div");
          title.className = "run-node";
          const bar = document.createElement("div");
          bar.className = "run-progress-bar";
          bar.setAttribute("role", "progressbar");
          bar.setAttribute("aria-valuemin", "0");
          bar.setAttribute("aria-valuemax", "100");
          const fill = document.createElement("div"); fill.className = "run-progress-fill";
          const percent = document.createElement("span"); percent.className = "run-progress-percent";
          bar.append(fill, percent);
          const detail = document.createElement("div"); detail.className = "small muted";
          element.append(title, bar, detail);
          view.rows.append(element);
          row = { element, title, bar, fill, percent, detail };
          view.nodes.set(node.id, row);
        }
        row.title.textContent = `#${node.id} — ${node.name}`;
        row.bar.setAttribute("aria-label", `${stageCaption(group.stage)}, ${node.name} progress`);
        row.element.dataset.status = node.status;
        const known = Number.isFinite(node.percent);
        const pending = node.status === "pending";
        row.bar.dataset.indeterminate = String(!known && !pending);
        row.fill.style.width = known ? `${node.percent}%` : pending ? "0%" : "100%";
        if (known) row.bar.setAttribute("aria-valuenow", String(node.percent));
        else row.bar.removeAttribute("aria-valuenow");
        row.percent.textContent = known ? `${node.percent}%${node.status === "cached" ? " · Cached" : ""}`
          : pending ? "Waiting" : node.status === "running" ? "Progress not reported" : node.status;
        const now = Date.now() / 1000;
        const parts = [node.status];
        if (node.started) parts.push(`Elapsed: ${duration((node.finished || now) - node.started)}`);
        if (node.max > 1) parts.push(`${node.value} / ${node.max} steps`);
        if (node.status === "running" && node.lastProgressAt) parts.push(`Last progress change: ${duration(now - node.lastProgressAt)} ago`);
        row.detail.textContent = parts.join(" · ");
      }
    }
    for (const [key, view] of stepGroups) {
      if (!keys.has(key)) { view.element.remove(); stepGroups.delete(key); }
    }
  }

  function renderStageNodeCount(run, current) {
    const groups = run.steps || [];
    const group = (current.promptId && groups.findLast(step => step.stage === current.stage
      && step.promptId === current.promptId))
      || groups.findLast(step => step.stage === current.stage && !step.promptId && step.status === "queued");
    const nodes = group?.nodes || [];
    nodeCountEl.hidden = nodes.length === 0;
    if (nodeCountEl.hidden) return;

    const complete = node => node.status === "finished" || node.status === "cached";
    const completed = nodes.filter(complete).length;
    const active = current.status !== "queued" && nodes.find(node => node.id === current.progress?.nodeId);
    const position = active && !complete(active) ? completed + 1 : completed;
    nodeCountEl.textContent = active
      ? `Node ${position} / ${nodes.length}`
      : `${completed} / ${nodes.length} nodes complete`;
  }

  function renderProgress(run) {
    const current = run.current;
    renderSteps(run);
    progressEl.hidden = !run.active || !current;
    if (progressEl.hidden) return;
    renderStageNodeCount(run, current);
    if (!current.progress) {
      nodeEl.textContent = `${stageCaption(current.stage)} · ${current.status}`;
      barEl.dataset.indeterminate = "true";
      barEl.removeAttribute("aria-valuenow");
      fillEl.style.width = "100%";
      percentEl.textContent = "Live progress not loaded";
      detailEl.textContent = "Let this run finish, then restart Character Studio to load live node progress.";
      progressEl.dataset.tone = "warn";
      return;
    }
    const progress = current.progress || {};
    const now = Date.now() / 1000;
    const queued = current.status === "queued";
    const percent = queued ? null : progress.nodePercent;
    const known = Number.isFinite(percent);
    nodeEl.textContent = queued ? `${stageCaption(current.stage)} · Waiting in ComfyUI queue`
      : progress.nodeId ? `${stageCaption(current.stage)} · #${progress.nodeId} — ${progress.nodeName}`
      : `${stageCaption(current.stage)} · Waiting for ComfyUI node information`;
    barEl.dataset.indeterminate = String(!known);
    fillEl.style.width = known ? `${percent}%` : "100%";
    if (known) barEl.setAttribute("aria-valuenow", String(percent));
    else barEl.removeAttribute("aria-valuenow");
    percentEl.textContent = known ? `${percent}%` : queued ? "Queued" : "Progress not reported";
    const details = [];
    if (progress.nodeStarted && !queued) details.push(`On this node: ${duration(now - progress.nodeStarted)}`);
    else if (current.started) details.push(`Elapsed: ${duration(now - Date.parse(current.started) / 1000)}`);
    if (known && progress.max > 1) details.push(`${progress.value} / ${progress.max} steps`);
    const stale = progress.lastProgressAt ? now - progress.lastProgressAt : 0;
    if (!queued && progress.lastProgressAt) details.push(`Last progress change: ${duration(stale)} ago`);
    const pollStale = Date.now() - lastPollAt > 10000;
    if (pollStale) details.push("Studio status connection lost; displayed progress may be stale");
    else if (now - current.comfyCheckedAt > 10) details.push("Waiting for ComfyUI status response");
    else details.push("ComfyUI reachable");
    if (!progress.connected) details.push("Live progress disconnected; reconnecting");
    else if (!known && !queued) details.push("This node has not reported step progress");
    if (!queued && stale >= 60 && !pollStale) details.push("No progress change; the node may still be working");
    progressEl.dataset.tone = pollStale || !progress.connected || stale >= 60 ? "warn" : "";
    detailEl.textContent = details.join(" · ");
  }

  function render() {
    const run = lastRun || { active: false, message: "" };
    const gate = runGate(getState());
    const route = getState().route;
    runAllBtn.hidden = Boolean(route?.manual);
    runAllBtn.disabled = Boolean(gate || route?.blocked || route?.assetBlocked) || !route?.ids.length;
    runAllBtn.title = gate || route?.blocked || route?.assetBlocked || (route ? "Stages " + route.ids.join(", ") : "Loading stages");
    runAllBtn.textContent = (run.active ? "Queue " : "Run ") + (route?.testing ? "all tests" : "selection") + " (" + (route?.ids.length || 0) + ")";
    runAllBtn.classList.toggle("btn-primary", !run.active);

    stopBtn.hidden = !run.active;
    stopBtn.disabled = stopping;
    stopBtn.textContent = stopping ? "Stopping…" : "Stop all";
    pauseBtn.hidden = !run.active;
    pauseBtn.disabled = stopping || Boolean(run.stopping);
    pauseBtn.textContent = run.paused ? "Resume" : "Pause";
    pauseBtn.title = "Pause holds the queue after the current stage finishes.";

    let text;
    let tone = "";
    if (clientError) {
      text = clientError;
      tone = "error";
    } else if (run.active) {
      text = run.message || "Running…";
      const pending = run.pending || [];
      if (pending.length) text += ` ${run.paused ? "Paused queue" : "Queued"}: ${pending.join(", ")}.`;
    } else if (gate) {
      text = gate;
      tone = "warn";
    } else {
      text = finishedMessage || (route?.manual ? "Run one stage at a time after checking its saved inputs." :
        route?.testing ? "Testing includes all active stages and experiments." : "Run the selected stages or choose a single stage below.");
      tone = finishedMessage ? "" : "muted";
    }
    messageEl.textContent = text;
    messageEl.dataset.tone = tone;
    renderProgress(run);
  }

  function schedule(ms) {
    clearTimeout(timer);
    timer = setTimeout(poll, ms);
  }

  async function poll() {
    if (polling) return;
    polling = true;
    let active = Boolean(lastRun?.active);
    try {
      const { ok, status, data } = await api("/api/run");
      if (!ok || !data) {
        throw new Error((data && data.error) || `Could not read the run status (HTTP ${status}).`);
      }
      lastPollAt = Date.now();
      clientError = "";
      active = Boolean(data.active);
      if (!active) stopping = false;
      if (wasActive && !active) finishedMessage = data.message || "";
      wasActive = active;
      lastRun = data;
      setState({ run: data, runKey: runKey(data) });
      render();
    } catch (err) {
      clientError = err.unreachable ? "Server not reachable." : err.message;
      render();
    } finally {
      polling = false;
      schedule(active ? ACTIVE_POLL_MS : IDLE_POLL_MS);
    }
  }

  /** Start a run: mode "all" (ignores stage), "one" or "from". */
  async function start(stage, mode) {
    const gate = runGate(getState());
    if (gate) {
      clientError = gate;
      render();
      return false;
    }
    const route = getState().route;
    if (!route || route.blocked || route.assetBlocked || route.guards?.[stage] || route.manual && mode !== "one") return false;
    const offset = mode === "all" ? 0 : route.ids.indexOf(stage);
    if (offset < 0 || !route.ids.length) return false;
    const stages = mode === "one" ? [stage] : route.ids.slice(offset);
    const body = {mode:"selection", tab:route.tab, stages, master:route.master, character:route.folder};
    if (route.assetKey) {
      body.assetName = route.assetName;
      body.assetProduct = route.assetProduct;
    }
    if (route.wardrobe && stages.some(id => id === 23 || id === 31)) body.wardrobe = route.wardrobe;
    try {
      const { ok, status, data } = await api("/api/run", { method: "POST", body });
      if (!ok || !data || !data.ok) {
        throw new Error((data && data.error) || `Could not start the run (HTTP ${status}).`);
      }
      clientError = "";
      if (data.run) {
        lastRun = data.run;
        setState({ run: data.run, runKey: runKey(data.run) });
      }
      render();
      schedule(0);
      return true;
    } catch (err) {
      clientError = err.unreachable ? "Server not reachable." : err.message;
      render();
      return false;
    }
  }

  async function stop() {
    if (stopping) return;
    stopping = true;
    render();
    try {
      const { ok, status, data } = await api("/api/run/stop", { method: "POST" });
      if (!ok || !data || !data.ok) {
        throw new Error((data && data.error) || `Could not stop the run (HTTP ${status}).`);
      }
      clientError = "";
      schedule(0);
    } catch (err) {
      stopping = false;
      clientError = err.unreachable ? "Server not reachable." : err.message;
    }
    render();
  }

  async function control(path, body) {
    try {
      const { ok, status, data } = await api(path, { method: "POST", body });
      if (!ok || !data?.ok) throw new Error(data?.error || `Could not update queue (HTTP ${status}).`);
      clientError = "";
      if (data.run) {
        lastRun = data.run;
        setState({ run: data.run, runKey: runKey(data.run) });
      }
      schedule(0);
    } catch (err) {
      clientError = err.unreachable ? "Server not reachable." : err.message;
    }
    render();
  }

  const pause = (paused) => control("/api/run/pause", { paused });
  const stopStage = (stage) => control("/api/run/stage-stop", { stage });

  runAllBtn.addEventListener("click", () => start(null, "all"));
  stopBtn.addEventListener("click", () => stop());
  pauseBtn.addEventListener("click", () => pause(!getState().run?.paused));

  setInterval(() => renderProgress(lastRun || { active: false }), 1000);
  subscribe(() => render());
  render();
  poll();

  return { start, stop, pause, stopStage, refresh: poll };
}
