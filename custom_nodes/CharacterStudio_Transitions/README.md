# Character Studio Transitions 1.0

Place CharacterStudio_Transitions directly inside ComfyUI/custom_nodes and restart.
Find both nodes under Character Studio / Textures. Keep AlbedoExtractor installed.
Uses NumPy, SciPy and PyTorch in the ComfyUI environment. Run python test_nodes.py
inside this directory for synthetic tests. No model weights. CPU float32 processing.

## First trial on ID 28
Keep camera settings, mesh, original projection and UV unwrap fixed. Branch the
albedo IMAGE before projection. Use the Harmonizer alone first. Compare cheeks,
temples and neck with the existing Stage 9 fixed camera. For the next trial
add Blender with match=0 to isolate blending. Increase match only if needed.
Check uncovered_skin around straps and scalp before approving output.

## Color Harmonizer (source space)
image = one 6144 x 1024 strip, views_per_row=6, front_index=0 if front is first.
Alternatively use views_per_row=1 for one character's batch of separate views.
skin = matching white-on-black skin MASK, one per image. Convert an RGB mask
with ImageToMask on red. Exclude fabric, eyes, eyebrows, lips and background.
Use soft edges. Do not use transparency as a skin mask. Each view needs 32+
pixels above 0.5. For views with little comparable skin, use only the Blender.
calibrated feeds your existing projector. comparison shows original then result.
Each view uses a capped per-channel linear RGB gain from median skin color.
Different skin regions can have different pigmentation. Lower strength if ears
or palms shift too far. No geometric correspondence is assumed here.

## Projection Blender (atlas space, before padding and mipmaps)
Requires intermediate per-camera layers. If the projector only returns a GLB
or flattened texture, it must expose these arrays before you can connect this node.
All inputs must share identical UV coordinates, orientation and resolution.
Use one character per call. Batch order must match, front first.
- projected IMAGE [N,H,W,3] contains sRGB colors sampled into UV per camera.
- visibility MASK [N,H,W] is zero for occluded, out-of-frame and invalid samples.
  Feather inside valid edges. Hard cutoffs may still create visible boundaries.
- source_skin MASK [N,H,W] is each camera's skin segmentation projected to UV.
  Use exact black for clothing and background. Reject uncertain edges upstream.
- target_skin MASK [1,H,W] is the intended skin area based on mesh/material IDs
  or an independently painted UV mask. Protect straps and all non-skin features.
- original IMAGE [1,H,W,3] is the current composite used outside skin and in holes.
- facing optional MASK [N,H,W] = max(0, dot(normal, direction toward camera)).
  Exponent affects only this input. Avoid applying the angle weight twice.

texture goes to the material base color. Preview uncovered_skin and overlap via
MaskToImage. White holes retain original pixels, including any existing flaws.
Supply another valid view to repair them. Match estimates bounded channel gains
from shared valid regions, anchored to view 0 where connected. Three spatial
bands use different weights. Radius is in UV pixels. Start at 12 for 1K, 24 for
2K. Reduce near narrow islands. Process separated islands individually if colors
bleed across gaps. This filter has no mesh adjacency, automatic segmentation,
depth rendering or UV seam stitching. It cannot realign displaced features.
