import { getState, setState, subscribe } from "/web/store.js";

/* Character bar under the header: current character, open an existing one, create a new one. */

function toCurrent(character) {
  if (!character || !character.folder) return null;
  return { folder: character.folder, name: character.name || character.folder };
}

function shortDate(iso) {
  const date = new Date(iso);
  if (!iso || Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function initCharacters({ api }) {
  const nameEl = document.getElementById("char-name");
  const folderEl = document.getElementById("char-folder");
  const select = document.getElementById("char-select");
  const openBtn = document.getElementById("char-open");
  const form = document.getElementById("char-new");
  const nameInput = document.getElementById("char-new-name");
  const createBtn = document.getElementById("char-create");
  const errorEl = document.getElementById("char-error");

  let list = [];
  let listKey = null;
  let busy = false;
  let syncedFolder = undefined; // the current character the dropdown last followed
  let errorFolder = undefined; // character the shown error belongs to

  function showError(message) {
    errorEl.textContent = message || "";
    errorEl.hidden = !message;
  }

  function renderBar() {
    const ch = getState().viewedCharacter || getState().character;
    nameEl.textContent = ch ? ch.name : "No character";
    nameEl.classList.toggle("is-empty", !ch);
    folderEl.textContent = ch ? ch.folder : "";
    folderEl.title = ch ? ch.folder : "";
    // Follow the current character only when it changes; the user's own choice stays put.
    const folder = ch ? ch.folder : null;
    if (folder !== syncedFolder) {
      syncedFolder = folder;
      if (folder && list.some((c) => c.folder === folder)) select.value = folder;
    }
    const state = getState();
    const locked = busy || state.advisorActive || state.run?.active;
    select.disabled = busy || list.length === 0;
    openBtn.disabled = busy || !select.value || Boolean(ch?.folder === select.value
      && !(state.viewedCharacter && !locked));
    createBtn.disabled = locked;
    nameInput.disabled = locked;
  }

  function renderList() {
    const key = JSON.stringify(list);
    if (key === listKey) return;
    listKey = key;
    const ch = getState().viewedCharacter || getState().character;
    if (!list.length) {
      const empty = document.createElement("option");
      empty.value = "";
      empty.textContent = "No characters yet";
      select.replaceChildren(empty);
      return;
    }
    const keep = select.value;
    select.replaceChildren(...list.map((c) => {
      const option = document.createElement("option");
      option.value = c.folder;
      const date = shortDate(c.created);
      option.textContent = date ? `${c.name} (${date})` : c.name;
      return option;
    }));
    // Prefer the current character (after create or open), else keep what the user had picked.
    const wanted = ch && list.some((c) => c.folder === ch.folder) ? ch.folder : keep;
    if (wanted && list.some((c) => c.folder === wanted)) select.value = wanted;
  }

  async function loadList() {
    const { ok, status, data } = await api("/api/characters");
    if (!ok || !data) {
      throw new Error((data && data.error) || `Could not read the characters (HTTP ${status}).`);
    }
    list = Array.isArray(data.characters) ? data.characters : [];
    renderList();
    const currentFolder = data.current || null;
    const current = currentFolder
      ? toCurrent(list.find((c) => c.folder === currentFolder) || { folder: currentFolder, name: currentFolder })
      : null;
    const ch = getState().character;
    if ((current && current.folder) !== (ch && ch.folder)) setState({ character: current });
    renderBar();
  }

  async function run(request) {
    busy = true;
    renderBar();
    try {
      return await request();
    } finally {
      busy = false;
      renderBar();
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const name = nameInput.value.trim();
    if (!name) {
      showError("Type a name for the new character.");
      nameInput.focus();
      return;
    }
    showError("");
    try {
      await run(async () => {
        const { ok, status, data } = await api("/api/characters", { method: "POST", body: { name } });
        if (!ok || !data || !data.ok) {
          throw new Error((data && data.error) || `Could not create the character (HTTP ${status}).`);
        }
        nameInput.value = "";
        setState({ character: toCurrent(data.character), viewedCharacter: null });
      });
      await loadList();
    } catch (err) {
      showError(err.unreachable ? "Server not reachable." : err.message);
    }
  });

  async function openCharacter(character) {
    const state = getState();
    if (state.advisorActive || state.run?.active) {
      setState({ viewedCharacter: character.folder === state.character?.folder ? null : character });
      return;
    }
    try {
      const { ok, status, data } = await api("/api/characters/open", {
        method: "POST", body: { folder: character.folder },
      });
      if (status === 409) {
        setState({ viewedCharacter: character });
        return;
      }
      if (!ok || !data?.ok) throw new Error(data?.error || "Could not open the character.");
      setState({ character: toCurrent(data.character), viewedCharacter: null });
    } catch (err) { showError(err.message); }
  }

  openBtn.addEventListener("click", async () => {
    const found = list.find(c => c.folder === select.value);
    if (!found || busy) return;
    showError("");
    await run(() => openCharacter(toCurrent(found)));
  });

  async function openRoster(row) {
    if (busy) return;
    showError("");
    try {
      await run(async () => {
        await loadList();
        const prefix = new RegExp("^[0-9]{8}_Advisor_" + row.key + "_[a-f0-9]+$", "i");
        const found = list.find(c => prefix.test(c.folder));
        if (!found) {
          showError(row.name + " has no saved character to open yet.");
          errorEl.scrollIntoView({ block: "nearest" });
          return;
        }
        await openCharacter(toCurrent(found));
        const first = document.getElementById("stage-" + (row.stage || 1));
        (first || document.getElementById("stages")).scrollIntoView({ block: "start" });
      });
    } catch (err) { showError(err.message); }
  }

  select.addEventListener("change", renderBar);
  nameInput.addEventListener("input", () => showError(""));
  subscribe(() => {
    // A new current character makes an old create/open error stale.
    const folder = getState().character ? getState().character.folder : null;
    if (folder !== errorFolder) {
      errorFolder = folder;
      showError("");
    }
    renderBar();
  });

  loadList().catch((err) => {
    showError(err.unreachable ? "Server not reachable." : err.message);
  });

  return { openRoster, refresh: () => loadList().catch((err) => showError(err.message)) };
}
