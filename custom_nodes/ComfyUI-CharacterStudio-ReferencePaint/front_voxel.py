"""Node shell for the front voxel paint node.

The painting logic lives in front_voxel_core.py and is reloaded on every call,
so logic changes can be tested without restarting ComfyUI."""
import importlib
import hashlib
import json

import comfy.utils
import folder_paths
from comfy_extras.nodes_upscale_model import UpscaleModelLoader, ImageUpscaleWithModel
from pathlib import Path

FRONT = {"+Z": (0., 0., -1.), "-Z": (0., 0., 1.),
         "+X": (-1., 0., 0.), "-X": (1., 0., 0.)}


NO_UPSCALE = 'None (resize only)'


def prepare_references(images, front_mask, upscale_model_name, input_resolution):
    prepared, report = {}, {}
    model = None
    for name, image in images.items():
        if image is None:
            prepared[name] = None
            continue
        height, width = image.shape[1:3]
        processed = image
        model_size = None
        if input_resolution > 0:
            if max(height, width) < input_resolution and upscale_model_name != NO_UPSCALE:
                if model is None:
                    model = UpscaleModelLoader.execute(upscale_model_name)[0]
                processed = ImageUpscaleWithModel.execute(model, image)[0]
                model_size = list(processed.shape[1:3])
            ratio = input_resolution / max(height, width)
            target_h, target_w = max(1, round(height * ratio)), max(1, round(width * ratio))
            if processed.shape[1:3] != (target_h, target_w):
                processed = comfy.utils.common_upscale(processed.movedim(-1, 1), target_w, target_h,
                                                       'lanczos', 'disabled').movedim(1, -1).clamp(0., 1.)
        prepared[name] = processed
        report[name] = {'source_hw': [height, width], 'model_hw': model_size,
                        'prepared_hw': list(processed.shape[1:3])}
    if front_mask is not None and front_mask.shape[-2:] != prepared['front'].shape[1:3]:
        height, width = prepared['front'].shape[1:3]
        front_mask = comfy.utils.common_upscale(front_mask[:, None], width, height,
                                               'bilinear', 'disabled')[:, 0].clamp(0., 1.)
    return prepared, front_mask, {'model': upscale_model_name, 'target_long_edge': input_resolution, 'views': report}


class CharacterStudioFrontVoxelPaint:
    CORE_MODULE = 'front_voxel_core'
    DESCRIPTION = ('Projects the front reference onto visible TRELLIS voxels after texture VAE decode. '
                   'Optional left, back and right views paint the sides; the front view has priority where it faces the camera. '
                   'Changes RGB only; keeps geometry, rear colours and material channels. '
                   'Use a normalized Y-up visibility mesh in the voxel frame; a cleaned mesh is preferred. '
                   'Optional eye fix smooths the mesh eye sockets (Character Studio v1 method) before painting and outputs the corrected mesh. '
                   'Optional face mode paints the face from the front image only, aligned by face landmarks, with a smooth border; side images stay out of the face and ear area. '
                   'The cyan preview outline shows alignment; the mask shows front projection strength.')
    CATEGORY = 'Character Studio/Texture'
    RETURN_TYPES = ('VOXEL', 'IMAGE', 'MASK', 'STRING', 'IMAGE', 'MESH')
    RETURN_NAMES = ('voxel_colors', 'alignment_preview', 'front_projection_mask', 'report', 'base_color', 'mesh')
    FUNCTION = 'paint'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'voxel_colors': ('VOXEL',), 'mesh': ('MESH',), 'front_image': ('IMAGE',),
            'strength': ('FLOAT', {'default': 1., 'min': 0., 'max': 1., 'step': .05}),
            'front_axis': (list(FRONT), {'default': '+Z'}),
            'alignment': (['fit foreground', 'normalized frame'],),
            'scale_percent': ('FLOAT', {'default': 100., 'min': 1., 'max': 400., 'step': .5}),
            'offset_x': ('FLOAT', {'default': 0., 'min': -4096., 'max': 4096., 'step': 1., 'tooltip': 'Pixels in the prepared front image after input resizing.'}),
            'offset_y': ('FLOAT', {'default': 0., 'min': -4096., 'max': 4096., 'step': 1., 'tooltip': 'Pixels in the prepared front image after input resizing; positive moves the projection down.'}),
            'feather_pixels': ('FLOAT', {'default': 4., 'min': 0., 'max': 128., 'step': 1.}),
            'depth_tolerance_voxels': ('FLOAT', {'default': 6., 'min': .1, 'max': 16., 'step': .25}),
            'projection_resolution': ('INT', {'default': 4096, 'min': 128, 'max': 4096, 'step': 128}),
            'mask_meaning': (['background (LoadImage)', 'foreground'],),
        }, 'optional': {'front_mask': ('MASK',), 'base_color': ('IMAGE',),
            'left_image': ('IMAGE', {'tooltip': "Character's left side view (from +X when front is +Z); face points to the image's left edge."}),
            'back_image': ('IMAGE', {'tooltip': 'Back view.'}),
            'right_image': ('IMAGE', {'tooltip': "Character's right side view; face points to the image's right edge."}),
            'top_image': ('IMAGE', {'tooltip': 'Orthographic top, crown visible and toes point down in the image.'}),
            'bottom_image': ('IMAGE', {'tooltip': 'Orthographic underside, soles visible and toes point up in the image.'}),
            'facing_start': ('FLOAT', {'default': .45, 'min': 0., 'max': 1., 'step': .01, 'tooltip': '|n.d| where a view starts to paint (0.45 ~ 63 deg).'}),
            'facing_full': ('FLOAT', {'default': .75, 'min': 0., 'max': 1., 'step': .01, 'tooltip': '|n.d| where a view paints at full strength (0.75 ~ 41 deg).'}),
            'edge_guard_pixels': ('FLOAT', {'default': 2., 'min': 0., 'max': 16., 'step': .5, 'tooltip': 'Do not paint within this many raster pixels of a depth discontinuity (occlusion edge).'}),
            'eye_fix': ('BOOLEAN', {'default': True, 'tooltip': 'Depth-only socket smoothing with triangle orientation and shared-position checks. Connect the mesh output. Needs models/detection/mediapipe_face_fp32.safetensors.'}),
            'face_mode': ('BOOLEAN', {'default': True, 'tooltip': 'Face mode: paints the face from the front image only, aligned by face landmarks, with a smooth border; side images stay out of the face and ear area. Needs models/detection/mediapipe_face_fp32.safetensors.'}),
            'eye_skin_cleanup': ('BOOLEAN', {'default': True, 'tooltip': 'With eye fix enabled, replace near-black skin voxels around the eyelids with aligned reference skin colour before baking. Eye rings, lashes and brows are protected.'}),
            'upscale_model_name': ([NO_UPSCALE] + folder_paths.get_filename_list('upscale_models'), {'default': '4x_NMKD-Siax_200k.pth' if '4x_NMKD-Siax_200k.pth' in folder_paths.get_filename_list('upscale_models') else NO_UPSCALE, 'tooltip': 'Learned upscale model applied once to references smaller than input_resolution, then Lanczos resized to the target. An 8x model can oversample above the target before downscaling.'}),
            'input_resolution': ('INT', {'default': 4096, 'min': 0, 'max': 16384, 'step': 128, 'tooltip': 'Prepared reference longest edge. Preserves aspect ratio and framing. Larger inputs downscale directly; 0 keeps the original references. Applies to all connected views; base_color is not resized.'}),
            'face_material_mask': ('BOOLEAN', {'default': False, 'tooltip': 'Create a semantic visible-face material mask on the mesh output for face-only unlit export. Hair, neck, clothing and body stay lit.'}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hashlib.sha256(Path(__file__).read_bytes() + Path(__file__).with_name(cls.CORE_MODULE + '.py').read_bytes()).hexdigest()

    def paint(self, voxel_colors, mesh, front_image, strength=1., front_axis='+Z',
              alignment='fit foreground', scale_percent=100., offset_x=0., offset_y=0.,
              feather_pixels=4., depth_tolerance_voxels=6., projection_resolution=4096,
              mask_meaning='background (LoadImage)', front_mask=None, base_color=None,
              left_image=None, back_image=None, right_image=None,
              facing_start=.45, facing_full=.75, edge_guard_pixels=2., eye_fix=True, face_mode=True, eye_skin_cleanup=True,
              upscale_model_name=NO_UPSCALE, input_resolution=4096, face_material_mask=False, top_image=None, bottom_image=None):
        references, front_mask, preparation = prepare_references(
            {'front': front_image, 'left': left_image, 'back': back_image, 'right': right_image, 'top': top_image, 'bottom': bottom_image},
            front_mask, upscale_model_name, input_resolution)
        core = importlib.reload(importlib.import_module('.' + self.CORE_MODULE, __package__))
        result = core.paint(
            voxel_colors=voxel_colors, mesh=mesh, front_image=references['front'], strength=strength,
            front_axis=front_axis, alignment=alignment, scale_percent=scale_percent,
            offset_x=offset_x, offset_y=offset_y, feather_pixels=feather_pixels,
            depth_tolerance_voxels=depth_tolerance_voxels, projection_resolution=projection_resolution,
            mask_meaning=mask_meaning, front_mask=front_mask, base_color=base_color,
            left_image=references['left'], back_image=references['back'], right_image=references['right'],
            facing_start=facing_start, facing_full=facing_full, edge_guard_pixels=edge_guard_pixels,
            eye_fix=eye_fix, face_mode=face_mode, eye_skin_cleanup=eye_skin_cleanup,
            face_material_mask=face_material_mask, **(
                dict(top_image=references["top"], bottom_image=references["bottom"])
                if self.CORE_MODULE == "front_voxel_core" else {}))
        reports = json.loads(result[3])
        for report in reports:
            report['reference_preparation'] = preparation
        return result[:3] + (json.dumps(reports, indent=2),) + result[4:]


class CharacterStudioFrontVoxelPaintV99(CharacterStudioFrontVoxelPaint):
    CORE_MODULE = 'front_voxel_core_v99'
    DESCRIPTION = ('v9.9: reference-led facial alignment for front and profile views. '
                   'Aligned post-bake face, hair and neck detail with local semantic skin protection. '
                   'Optional eye edits preserve orientation and shared UV positions. '
                   'Use the mesh output after eye correction. Existing v9.8 workflows remain available.')

    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        schema['optional']['face_mode'][1]['tooltip'] = ('Align reference eyelid/lip colours without using iris positions as eye-opening centres. '
            'With base_color connected, apply aligned face/hair/neck detail to the existing UV atlas, protected by local semantic masks.')
        schema['optional']['eye_fix'][1]['tooltip'] = ('Optional depth-only socket smoothing. Preserves triangle orientation and coincident UV-position seams. '
            'Use the mesh output. Repeat the same original mesh and eye setting in a post-bake detail pass.')
        schema['optional']['base_color'] = ('IMAGE', {'tooltip': 'Existing baked atlas for the optional face/hair/neck detail pass. v3.6 wires this after texture baking.'})
        return schema
