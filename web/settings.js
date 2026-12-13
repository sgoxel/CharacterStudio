const FIELD_NAMES = ["comfy_path", "comfy_url", "workflows_folder", "master_workflow", "port"];

export function initSettings({ api, onSaved }) {
  const form = document.getElementById("settings-form");
  const statusEl = document.getElementById("settings-status");
  const noteEl = document.getElementById("settings-note");
  const saveBtn = document.getElementById("settings-save");

  function fill(settings) {
    for (const name of FIELD_NAMES) {
      const input = form.elements.namedItem(name);
      if (input && settings[name] !== undefined && settings[name] !== null) {
        input.value = String(settings[name]);
      }
    }
  }

  function setStatus(text, tone = "") {
    statusEl.textContent = text;
    if (tone) statusEl.dataset.tone = tone;
    else delete statusEl.dataset.tone;
  }

  function setNote(text) {
    noteEl.textContent = text || "";
    noteEl.hidden = !text;
  }

  async function load() {
    setStatus("Loading…");
    try {
      const { ok, status, data } = await api("/api/settings");
      if (!ok || !data) {
        throw new Error((data && data.error) || `Could not load settings (HTTP ${status}).`);
      }
      fill(data);
      setStatus("");
    } catch (err) {
      setStatus(err.message, "error");
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const body = {};
    for (const name of FIELD_NAMES) {
      body[name] = form.elements.namedItem(name).value.trim();
    }
    if (/^\d+$/.test(body.port)) body.port = Number(body.port);

    saveBtn.disabled = true;
    setNote("");
    setStatus("Saving…");
    try {
      const { ok, status, data } = await api("/api/settings", { method: "POST", body });
      if (ok && data && data.ok) {
        if (data.settings) fill(data.settings);
        setStatus("Saved", "ok");
        setNote(data.note || "");
        if (onSaved) onSaved(data.settings);
      } else {
        setStatus((data && data.error) || `Save failed (HTTP ${status}).`, "error");
      }
    } catch (err) {
      setStatus(err.message, "error");
    } finally {
      saveBtn.disabled = false;
    }
  });

  load();
  const depthForm = document.getElementById("stage1-depth-form");
  const depthSave = document.getElementById("stage1-depth-save");
  const depthStatus = document.getElementById("stage1-depth-status");
  const depthFields = ["strength", "start_percent", "end_percent"];
  const zModel = document.getElementById("stage1-zimage-model");
  let depthBusy = false;
  function showDepth(text, tone = "") {
    depthStatus.textContent = text;
    depthStatus.dataset.tone = tone;
  }
  function fillDepth(values) {
    for (const key of depthFields) depthForm.elements.namedItem(key).value = values[key];
  }
  async function loadDepth() {
    if (depthBusy) return;
    depthSave.disabled = true;
    showDepth("Loading.");
    try {
      const {ok, data} = await api("/api/settings/stage1-depth");
      if (!ok || !data?.ok) throw new Error(data?.error || "Could not load Depth ControlNet settings.");
      fillDepth(data.values);
      const names = [...new Set([...(data.models || []), data.model].filter(Boolean))];
      zModel.replaceChildren(...names.map(name => new Option(name.split(/[\\/]/).pop(), name)));
      zModel.value = data.model;
      zModel.disabled = !data.models?.length;
      showDepth("");
      depthSave.disabled = false;
    } catch (err) {
      showDepth(err.message, "error");
    }
  }
  depthForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!depthForm.reportValidity()) return;
    const body = Object.fromEntries(depthFields.map(key => [key, depthForm.elements.namedItem(key).valueAsNumber]));
    if (zModel.value) body.model = zModel.value;
    if (body.start_percent > body.end_percent) {
      showDepth("Start must be less than or equal to End.", "error");
      return;
    }
    depthBusy = true;
    depthSave.disabled = true;
    showDepth("Saving to the workflow.");
    try {
      const {ok, data} = await api("/api/settings/stage1-depth", {method:"POST", body});
      if (!ok || !data?.ok) throw new Error(data?.error || "The workflow could not be saved.");
      fillDepth(data.values);
      zModel.value = data.model;
      showDepth(data.applied ? "Saved to the workflow for all characters." :
        "Saved to the workflow. Stage 1 is waiting for ComfyUI to refresh.", "ok");
      if (onSaved) onSaved();
    } catch (err) {
      showDepth(err.message, "error");
    } finally {
      depthBusy = false;
      depthSave.disabled = false;
    }
  });
  document.getElementById("tab-settings").addEventListener("click", loadDepth);
  loadDepth();
  return { reload: load };
}
