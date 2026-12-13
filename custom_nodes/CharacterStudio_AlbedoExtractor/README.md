# Character Studio • Albedo Extractor 1.0

Extract the folder under ComfyUI/custom_nodes so the path ends in
custom_nodes/CharacterStudio_AlbedoExtractor/__init__.py. Restart ComfyUI
and refresh the UI. Uses ComfyUI's PyTorch, SciPy and NumPy. If SciPy is
missing, run python -m pip install scipy with ComfyUI's own interpreter.
No checkpoint or model download. Run python test_node.py for standalone tests.

## Connection
Branch your existing decoded IMAGE into Character Studio → Textures →
Character Studio • Albedo Extractor. Send comparison to Preview Image.
Send albedo to Save Image or the texture projector. Preserve the original
branch for comparison. The node writes no files. Use before UV projection,
on sRGB RGB images, not normal maps, masks or packed UV atlases.

## Controls
- Default settings target a bald character on a flat backdrop in neutral clothing.
- Mask overrides background detection. White processes, black protects.
  Use a foreground mask matching the image dimensions. Invert a transparency
  mask from Load Image first. Leave mask disconnected for opaque PNGs.
- Background auto protects similar colors connected to the borders if all
  corners agree. For textured backgrounds use a mask. Process_all disables detection.
- Auto estimates warm and neutral brightness separately. This is a color
  heuristic. For mixed costumes, isolate one material with a mask and choose
  single_material. Run separate passes for different materials.
- Shadows and highlights scale brightening and darkening independently.
  Reduce both if pigmentation fades. Both zero gives exact passthrough.
- Radius in pixels at 1024 short side controls smoothing of log luminance.
  Increase to retain more local contrast. Decrease to flatten smaller shadows.
- Limit caps correction in exposure stops. Try 1.0 for subtle changes.
- Use views_per_row 6 for a 6144 × 1024 horizontal strip. Keep 1 for a
  normal image or a batch of separate views. Each view is processed independently.
  Check overlaps for color differences before baking.
- Comparison shows original left and corrected right. Correction_amount
  is absolute exposure change divided by limit, not a segmentation mask.

## Limitations
The CPU filter estimates broad illumination in linear RGB with mask-normalized
Gaussian smoothing of log luminance. It applies scalar gain without warping
or resampling. It cannot separate all pigment from illumination, undo colored
lights, recover clipped highlights or reliably remove deep occlusion. Watch
for halos near edges and flattening of real color variations. Output is an
approximate base color. No generative inference or cross-view registration.
