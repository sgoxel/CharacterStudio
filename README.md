# CharacterStudio
From prompt to game ready character creation with Comfyui based system

## Source mirror

This is the current Character Studio v2 source: local web UI, orchestration server,
Windows launcher, active ComfyUI master workflow definitions, stable stage IDs,
and Studio-specific custom node source. The app is a local interface, not a
hosted generation service. Use the repository in Codex web for code review and PRs.

The active basic-character route is `Character_Base_v12.json`. Its current final
paint/preview is Stage 9 (ID 28); albedo extraction is Stage 4 (ID 65).
The Stage 9 Harmonizer is a controlled trial; Projection Blender is not connected.
The remaining master graphs cover the separate creation and asset workflows.

Stage 9 on the active A-pose route now excludes the neutral shoulder artifact from
the final albedo and smooths the leg paint handoff using nearby, same-limb skin
colour. On the matched 00027 comparison the local review scored 8.2/10. Mesh
geometry, UVs, normals, metallic/roughness, and both eye charts are unchanged.
This is not a chest-paint or web-size fix.

## Stage 5 body fitting (ID 26)

The browser preview includes fit markers and manual Chest lift, Upper chest depth and Ribcage lift. The active graph fits Cup size and Breast firmness jointly before local alignment and rejects candidates that worsen the upper slope. A clothed image is not a precise anatomical calibration. Slider previews are drafts; Apply writes the mesh through ComfyUI.

## Local runtime

The working installation keeps its own Blender + MPFB, ComfyUI, GPU models,
third-party nodes, source templates, asset libraries and local settings.
Those inputs must be provisioned separately; cloning this repository does not
recreate the EVPC runtime. Restoring path placeholders is a local deployment
step, not something to commit back to this public repository.

- `__STUDIO_ROOT__`: local Character Studio application folder.
- `__COMFYUI_ROOT__`, `__COMFYUI_PORTABLE__`, `__COMFYUI_MODELS__`: local ComfyUI
  folder, portable parent, and models folder.
- `__BLENDER_EXE__`: local Blender executable. Several nodes also accept
  `CHARACTER_STUDIO_BLENDER`.
- `__ADVISOR_ROOT__`: optional legacy reference project, if needed by older nodes.
- Use forward slashes or JSON-escape native Windows paths in workflow values;
  JSON embedded inside a widget value has its own encoding layer.
- Install the custom nodes into ComfyUI, make local config files from examples
  as needed, and let the Stage Workflows node regenerate the isolated stages.
  Edit masters, not generated stage files. Apply GitHub changes to the EVPC
  installation deliberately and verify there before running production work.

Output files, old test artifacts, private settings, caches, local dependency
environments and unpublished asset libraries are intentionally omitted.
The latest test preview is shared separately, not committed to Git.
## Latest generated output and workflow

Open the [rolling latest release](https://github.com/sgoxel/CharacterStudio/releases/tag/latest-output).
The ZIP is the canonical matched model/preview/workflow set. The standalone JSON
can be opened directly in ComfyUI. It is the generated editor graph before local
file handoffs and per-character private overrides, not a raw execution receipt.

After the final successful stage of a Studio run, the app atomically replaces the
local bundle under output/latest. An EVPC-only opt-in configuration enables
replacement uploads through the already authenticated GitHub CLI. A failed or stopped stage does not publish. Successful runs also create latest-review.json (allowlisted measurements, timings and status) and include matching review images in the ZIP. Exported images omit hidden metadata; raw logs, prompts, local paths and credentials are not published. No outputs or credential files enter Git history.
