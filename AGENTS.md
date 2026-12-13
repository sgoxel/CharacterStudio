# Instructions for AI agents — Character Studio v2

Read this file completely before you change anything here. It explains what this folder is, the rules the
owner has set, and how to work.

## ABSOLUTE RULE - ComfyUI owns the character pipeline
Every character-creation change **must live in the active ComfyUI master workflow**. Put settings and
connections in the graph. Implement any new behavior in ComfyUI custom nodes and explicitly wire or
configure those nodes in the graph. A custom node change that is not enabled in the active workflow
does not count as an implemented workflow change.

**Never implement or hide a generation change in the Character Studio app.** The app must not alter
the workflow's processing settings, replace nodes or links, apply an alternate algorithm, or perform
generation or texture post-processing outside the graph. It may only orchestrate execution, supply
the workflow's declared inputs, manage workflows, scheduling and caches, and display previews and outputs. Direct ComfyUI and
Character Studio must run the same active graph and processing settings for the same inputs.
Studio and its scheduler must never fall back to or require an older workflow.

## ABSOLUTE RULE - One active workflow location

The latest workflow being developed, fixed, studied or tested must ALWAYS be the workflow openable
from Character Studio at http://127.0.0.1:8191/. Its master and all generated stage JSONs must live in
__STUDIO_ROOT__\comfyui_workflows. This is the only active workflow location.
There must be no separate test directory. Never work on a hidden or alternate workflow copy. Keep only the
current version in this folder, including while testing. Do not run the batch against an unverified
update. Previous workflow versions must be moved to __STUDIO_ROOT__\backups,
not left in the active folder or placed in another live workflow folder. Do not delete saved
character results or caches just to archive a workflow.

Regenerate stage files with the ComfyUI stage generator; never edit generated JSON by hand.
The master is owner-controlled: edit it only when the owner explicitly authorizes that update.
Before declaring a change complete, verify the current graph and its real outputs in both ComfyUI
and Character Studio. A file timestamp or a test on a different workflow is not proof.

## What this is
Character Studio v2 turns a text prompt into a 3D game character (for The Advisor Game) with ComfyUI.
- The **master workflow** `comfyui_workflows/Character_Creation_v1.json` holds the whole pipeline as stage
  groups (`Stage 1 : …`, `Stage 2 : …`, …).
- The **stage workflows** `Character_Creation_v1_Stage001.json` … are generated from the master. Each one holds
  one stage, isolated: no links to other stages. Values from another stage arrive through `INPUT : …` loader nodes.
- The **v2 app** (server + web page) starts ComfyUI and shows every stage's INPUT and OUTPUT values.

## Fixed rules (from the owner — never break them)
1. **Think first, control second, act only if everything is OK.** If something is not OK, think again, control
   again; repeat until verified. Check the exact input and result (look at the image or mesh) before the next step.
2. **Never change the master without the owner's explicit authorization for that update.**
3. **Never edit the stage workflows by hand.** They are regenerated automatically (within seconds) whenever the
   master is saved, by the ComfyUI extension `custom_nodes/ComfyUI-CharacterStudio-StageWorkflows`.
4. **Do not create new tools, scripts or nodes unless the owner explicitly authorizes it.** Adjust what exists.
   Prefer standard ComfyUI nodes and existing, proven tools.
5. **Rules are global for all characters/NPCs**, never fixes for one character.
6. **Character Studio v1 is reference only**: `__ADVISOR_ROOT__\tools\character-studio`
   (its old outputs: ComfyUI `output/3d/CharacterStudio-v1`). Read it; never write to it.
7. **Main folder holds only** `CLICK_HERE_TO_START.bat`, `changelog.txt`, `Roadmap.html` and this `AGENTS.md`.
   Everything else goes into subfolders.
8. **No git commits** unless the owner asks. **Never enter credentials.**
9. Work **step by step with the owner's directions**; answer only what was asked, briefly; be honest about what
   you could not verify.
10. Performance or speed changes must never lower output quality.

## Pipeline rules
- Stage boundaries: nodes titled with the word **INPUT** are where a stage starts; nodes titled **OUTPUT** are where
  it ends. A stage's OUTPUT feeds the next stage's INPUT through **files**, never through links.
- Images pass via `Load Image (from Outputs)`; meshes are copied from `output/3d` into `input/3d` and loaded with
  `Load 3D`; text (e.g. `split_info`) goes into a `Text (Multiline)` node.
- The workflow `PixelArtistry/Advisor_Game_Character_Flow_Approved_003.json` (ComfyUI workflows folder) is the
  **absolute reference** for all TRELLIS head/body mesh settings.
- Upscale only until the shorter side is at least 1024 px: none if already ≥ 1024, otherwise the smallest of
  NMKD 2x (2x_NMKD-DeGIF) / 4x (4x_NMKD-Siax) / 8x (8x_NMKD-Superscale) that reaches it.
- Head/body split: one cut exactly where the neck ends — the shoulder top line; no chest or clothing in the head.
- Custom nodes for this pipeline are branded **"Character Studio"** (name, category, folder), never "Advisor":
  Head / Body Split, Head / Body Align (merges head + body GLB; watertight repair is another node's job),
  Reference Paint (paints the merged GLB from the Stage 2 sheet, front first),
  Stage Workflows (sync extension). They live in `ComfyUI/custom_nodes/ComfyUI-CharacterStudio-*`.

## Where things are
| What | Where |
|---|---|
| ComfyUI | `__COMFYUI_ROOT__`, http://127.0.0.1:8188 (portable Python in `..\python_embeded`) |
| ComfyUI models | `__COMFYUI_MODELS__` |
| v2 project | `__STUDIO_ROOT__` (this folder): `launcher/`, `server/` (port 8191), `comfyui/`, `web/`, `settings/`, `logs/`, `docs/` |
| Workflows | `comfyui_workflows/` (master + generated stages) |
| Characters | `output/<YYYYMMDD>_<Name>/` here: `character.json` + `StageNNN/` result files (the source of truth) |
| Stage outputs in ComfyUI | ComfyUI `output/` (prefixes set in the master's Save nodes); copied into the character folder after each run |
| v1 (read only) | port 8190, `__ADVISOR_ROOT__\tools\character-studio` |

- Start everything: `CLICK_HERE_TO_START.bat` (starts the v2 server, starts ComfyUI in a visible window if it is not
  running, opens the page). ComfyUI must keep its visible terminal and default dynamic VRAM (local AI models run
  alongside it).
- Running: the v2 server converts a stage workflow to ComfyUI's job format (`server/workflow_api.py`, verified
  identical to the editor's own conversion — re-verify after changing it), fills INPUT nodes from the character's
  earlier results and copies new results into the character folder (`server/runner.py`).
- Restart ComfyUI after changing a custom node: close the ComfyUI window, then press **Start ComfyUI** in the v2 page
  (or run CLICK_HERE_TO_START.bat). Do NOT use ComfyUI-Manager's reboot (`/manager/reboot`): under the v2 launcher's
  console window ComfyUI does not come back.
- The master lives outside ComfyUI's workflow list: open it by drag and drop, save it back with **Export**.

## Visual verification standard (owner requirement)

Use this for every Character Creation output check, including intermediate images, masks, geometry, texture, alignment and the final assembly. Keep the raw output unchanged; place evidence in a separate annotated proof view.

- Show horizontal and vertical rulers with origin, units, ticks and labels. Use pixels for image-only evidence and measured model units (cm only when scale has been established) for geometry. Do not convert pixels to centimeters without calibration.
- Draw horizontal and vertical guide lines through labeled, relevant reference points. State the camera/view, image or mesh revision, and what each line checks. Use visible or measured landmarks; mark uncertain or missing evidence as such, never invent it.
- For before/after comparisons, keep orthographic orientation, origin, framing and scale identical. Align the same anatomical landmarks; do not stretch either output to make them match. In side-depth proof show separate left and right views, chest/waist/hip levels and actual front-to-back distances before and after, including unchanged or rejected values.
- Use the matching raw output and its stage ID, not a previous workflow or unrelated character. Label what passed, failed or was not measurable. For a stage with nonvisual files, show the visible result or measured geometry with rulers and guides and retain the underlying files.

### Repeatable comparisons

1. Start with the existing Studio front/side comparison, ComfyUI/MPFB alignment previews and rulers, and native geometry measurements. Reuse the same tool and saved camera settings for each comparable check. Use a separate annotation only for labels the existing view cannot show; it is evidence, not a change to the original output.
2. Record the workflow revision and stage ID, input/output identity, tool and version, orthographic camera/view and orientation, framing, scale, axis origin, ruler units and tick intervals, named landmark definitions, and applicable tolerance alongside every proof. Keep the exact originals and their paths or hashes. Record actual readings and pass/fail/not measurable. Use the same set of fields for subsequent runs.
3. Compare with the last accepted result for the same stage and protocol. Reuse the stored camera, origin, scale, landmarks, tick interval, and tolerance and report the actual deltas. Never normalize away a geometry change. If a historic result lacks a comparable reference, say so and establish a new baseline; if the method has to change, version it and use both methods on the same sample if feasible.

## When you finish a change
- Add a dated entry (Istanbul time, UTC+03:00) at the top of `changelog.txt`: what changed and how it was verified.
- Update `Roadmap.html` (Done / In progress / Next).
- Update `docs/README.md` if usage or layout changed.
- Leave no test files, caches or `__pycache__` behind.
