import { getState, setState, subscribe } from "/web/store.js";

export function initAdvisor({ api, refreshCharacters, openRosterCharacter }) {
  const byId = name => document.getElementById("advisor-" + name);
  const [panel, mode, start, pause, stop, status, rows, listNote] =
    ["queue", "mode", "start", "pause", "stop", "status", "rows", "list-note"].map(byId);
  const labels = {
    "not-started": "Not started", queued: "Queued", building: "Building", paused: "Paused",
    stopping: "Stopping", stopped: "Stopped", finished: "Finished", updated: "Updated", failed: "Failed",
  };
  const clock = new Intl.DateTimeFormat("en-GB", {
    day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit",
    second: "2-digit", timeZoneName: "short",
  });
  const [editor, prompt, promptLabel, savePrompt, resetPrompt, promptMessage] =
    ["editor", "prompt", "prompt-label", "save-prompt", "reset-prompt", "prompt-message"].map(byId);
  let selected = null, original = "", promptSaving = false, promptConflict = false;
  let rosterKey = "";
  let queue, sending = false, error = "", revision = 0, previous = "";

  function render() {
    const state = getState();
    const phase = queue?.status;
    const selectedResume = queue?.canResume && queue.mode === mode.value;
    mode.disabled = sending || Boolean(queue?.active);
    start.disabled = sending || state.comfyOnline !== true || !queue || phase === "unavailable"
      || state.run?.active || ["running", "pausing", "stopping"].includes(phase);
    pause.disabled = sending || phase !== "running";
    stop.disabled = sending || !["running", "pausing", "paused"].includes(phase);
    start.textContent = phase === "paused" || selectedResume ? "Resume" : "Start";
    const counts = queue?.total
      ? ` ${queue.done} built, ${queue.skipped} kept, ${queue.failures.length} failed / ${queue.total}.`
      : "";
    const message = (error || queue?.message || "Start creates missing rigged characters from the local Advisor roster.") + counts;
    if (status.textContent !== message) status.textContent = message;
    status.dataset.tone = error || phase === "unavailable" ? "error" : "";
    const roster = queue?.roster || [];
    listNote.textContent = queue?.rosterError || (roster.length ? roster.length + " characters · Times shown in your local time zone." : "");
    const key = JSON.stringify(roster.map(({ prompt, ...row }) => row));
    if (key !== rosterKey) {
      rosterKey = key;
      rows.replaceChildren(...roster.map(characterRow));
    }
    renderEditor();
  }

  function renderEditor() {
    const row = queue?.roster?.find(row => row.key === selected);
    if (!row) {
      editor.hidden = true;
      return;
    }
    editor.hidden = false;
    if (prompt.value === original && !promptSaving) {
      original = row.prompt;
      prompt.value = original;
    }
    promptLabel.textContent = "Character prompt · " + row.name;
    prompt.readOnly = promptSaving;
    savePrompt.disabled = promptSaving || !prompt.value.trim() || prompt.value.trim() === original;
    resetPrompt.hidden = !promptConflict;
    for (const pick of rows.querySelectorAll("button[data-key]")) {
      pick.setAttribute("aria-pressed", String(pick.dataset.key === selected));
    }
  }

  function choose(key) {
    const row = queue?.roster?.find(row => row.key === key);
    if (!row || promptSaving) return;
    if (selected === key) {
      prompt.focus();
      return;
    }
    if (selected && prompt.value !== original
        && !window.confirm("Discard your unsaved changes and select another character?")) return;
    selected = key;
    original = row.prompt;
    prompt.value = original;
    promptConflict = false;
    promptMessage.textContent = "";
    renderEditor();
    prompt.focus();
  }

  prompt.addEventListener("input", () => {
    promptMessage.textContent = "";
    renderEditor();
  });

  resetPrompt.addEventListener("click", () => {
    const row = queue?.roster?.find(row => row.key === selected);
    if (!row) return;
    original = row.prompt;
    prompt.value = original;
    promptConflict = false;
    promptMessage.textContent = "Loaded the latest saved prompt.";
    renderEditor();
    prompt.focus();
  });

  editor.addEventListener("submit", async event => {
    event.preventDefault();
    const value = prompt.value.trim();
    if (promptSaving || sending || !selected || !value || value === original) return;
    promptSaving = true;
    revision++;
    promptConflict = false;
    promptMessage.textContent = "";
    renderEditor();
    try {
      const { ok, data, status: code } = await api("/api/advisor", {
        method: "POST", body: { action: "prompt", key: selected, prompt: value, original },
      });
      if (!ok || !data) {
        promptConflict = code === 409;
        throw new Error(data?.error || ("Could not save (HTTP " + code + ")."));
      }
      update(data, true);
      const saved = data.roster.find(row => row.key === selected);
      original = saved.prompt;
      prompt.value = original;
      promptMessage.textContent = "Saved for new batches.";
    } catch (err) {
      promptMessage.textContent = err.message;
    } finally {
      promptSaving = false;
      revision++;
      renderEditor();
    }
  });

  function stamp(value) {
    const date = new Date(value || "");
    return Number.isNaN(date.getTime()) ? "" : clock.format(date);
  }


  function characterRow(row) {
    const tr = document.createElement("tr");
    const name = document.createElement("th");
    name.scope = "row";
    const pick = document.createElement("button");
    pick.type = "button";
    pick.className = "advisor-prompt-pick";
    pick.dataset.processKey = row.key;
    pick.setAttribute("aria-controls", "stages");
    pick.setAttribute("aria-label", "Open process for " + row.name);
    pick.textContent = row.name;
    pick.addEventListener("click", () => openRosterCharacter(row));
    const edit = document.createElement("button");
    edit.type = "button";
    edit.className = "advisor-edit-prompt small";
    edit.dataset.key = row.key;
    edit.textContent = "Edit prompt";
    edit.setAttribute("aria-label", "Edit prompt for " + row.name);
    edit.addEventListener("click", () => choose(row.key));
    tr.classList.add("advisor-process-row");
    tr.addEventListener("click", event => {
      if (!event.target.closest("button, a")) openRosterCharacter(row);
    });
    name.append(pick, edit);
    const state = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "advisor-badge";
    badge.dataset.phase = row.status;
    badge.textContent = labels[row.status] || row.status;
    state.append(badge);
    if (row.stage) state.append(" · Stage " + row.stage);
    if (row.error) {
      const note = document.createElement("div");
      note.className = "small muted advisor-row-note";
      note.textContent = row.error;
      state.append(note);
    }
    const cell = document.createElement("td");
    const display = stamp(row.at);
    if (display) {
      const time = document.createElement("time");
      time.dateTime = row.at;
      time.textContent = display;
      cell.append(time);
    } else {
      cell.textContent = "—";
    }
    const previous = stamp(row.lastSuccess?.at);
    if (previous) {
      const note = document.createElement("div");
      note.className = "small muted advisor-row-note";
      note.textContent = "Last good: " + previous;
      cell.append(note);
    }
    tr.append(name, state, cell);
    return tr;
  }

  function update(next, force = false) {
    if (!next || (sending && !force)) return;
    if ((!queue && next.canResume) || (!queue?.active && next.active)) {
      mode.value = next.mode || "missing";
      if (next.active) panel.open = true;
    }
    const finished = `${next.status}:${next.done}:${next.failures?.length}`;
    if (previous && previous !== finished && (next.done !== queue?.done || !next.active)) refreshCharacters();
    previous = finished;
    queue = next;
    setState({ advisorActive: Boolean(queue.ownsRunner ?? queue.active) });
    render();
  }

  async function control(action, newBatch = false) {
    if (sending || promptSaving) return;
    sending = true;
    revision++;
    error = "";
    render();
    let retry = false;
    try {
      const { ok, data, status: code } = await api("/api/advisor", {
        method: "POST", body: { action, mode: mode.value, newBatch },
      });
      if (!ok || !data) {
        if (action === "start" && code === 409 && queue?.status === "stopped"
            && /Workflow or ComfyUI settings changed/.test(data?.error || "")) {
          retry = window.confirm("The workflow changed. Start a new batch with the current workflow? Existing files are kept.");
        }
        if (!retry) throw new Error(data?.error || `Queue request failed (HTTP ${code}).`);
      } else {
        update(data, true);
      }
    } catch (err) {
      error = err.message;
    } finally {
      sending = false;
      revision++;
      render();
    }
    if (retry) await control("start", true);
  }

  start.addEventListener("click", () => control("start"));
  pause.addEventListener("click", () => control("pause"));
  stop.addEventListener("click", () => control("stop"));
  mode.addEventListener("change", () => { error = ""; render(); });
  subscribe(render);
  return { update, render, revision: () => revision };
}
