import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const suffixes = {
    CharacterStudioLoadNativeMesh: ".csmesh.pt",
    CharacterStudioLoadVoxelColors: ".csvox.pt",
};
const cacheRoot = "CharacterStudioCache";
const latestDrop = new WeakMap();

function notify(severity, detail) {
    app.extensionManager.toast.add({ severity, summary: "Character Studio Cache", detail, life: 6000 });
}

function hasFiles(event) {
    const transfer = event.dataTransfer;
    return transfer?.types.includes("Files") || Boolean(transfer?.files.length);
}

function filenameWidget(node) {
    if (node.inputs?.some(input => input.name === "filename" && input.link != null)) return null;
    return node.widgets?.find(widget => widget.name === "filename");
}

app.registerExtension({
    name: "CharacterStudio.CacheFileDrop",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const suffix = suffixes[nodeData.name];
        if (!suffix || nodeData.input?.required?.filename?.[0] !== "STRING") return;

        const onDragOver = nodeType.prototype.onDragOver;
        const onDragDrop = nodeType.prototype.onDragDrop;
        nodeType.prototype.onDragOver = function (event) {
            return hasFiles(event) || onDragOver?.call(this, event);
        };

        nodeType.prototype.onDragDrop = async function (event) {
            if (!hasFiles(event)) return onDragDrop?.call(this, event);

            const files = event.dataTransfer.files;
            const file = files[0];
            if (files.length !== 1 || !file.name.endsWith(suffix)) {
                notify("warn", `Drop one ${suffix} cache file onto this node.`);
                return true;
            }
            if (!filenameWidget(this)) {
                notify("warn", "Disconnect the filename input to select a file by dropping it.");
                return true;
            }

            // Browsers hide the original Windows path. Import the selected file into the
            // cache directory with its original name and a unique enclosing folder.
            const id = Array.from(crypto.getRandomValues(new Uint32Array(4)), value =>
                value.toString(16).padStart(8, "0")).join("");
            const subfolder = `${cacheRoot}/Imported/${id}`;
            latestDrop.set(this, id);
            const form = new FormData();
            form.append("image", file);
            form.append("type", "output");
            form.append("subfolder", subfolder);

            try {
                const response = await api.fetchApi("/upload/image", { method: "POST", body: form });
                if (!response.ok) {
                    throw new Error(response.status === 413 ? "File exceeds the ComfyUI upload limit." :
                        `ComfyUI returned HTTP ${response.status}.`);
                }
                const upload = await response.json();
                if (upload.type !== "output" || upload.subfolder !== subfolder || upload.name !== file.name) {
                    throw new Error("ComfyUI returned an unexpected cache path.");
                }

                if (latestDrop.get(this) !== id) return true;
                const widget = filenameWidget(this);
                if (widget) {
                    widget.value = `${subfolder.slice(cacheRoot.length + 1)}/${upload.name}`;
                    widget.callback?.(widget.value);
                    this.graph?.change();
                    this.setDirtyCanvas?.(true, true);
                }
            } catch (error) {
                if (latestDrop.get(this) === id) notify("error", `Cache import failed. ${error.message}`);
            }
            return true;
        };
    },
});
