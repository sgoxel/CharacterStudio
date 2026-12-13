"""ComfyUI node: Character Studio GLB to KTX2."""
from io import BytesIO

from . import ktx_core

FILE_TYPES = 'FILE_3D_GLB,FILE_3D'


def _file_bytes(model):
    if (getattr(model, 'format', None) or 'glb') != 'glb':
        raise ValueError(f"A GLB model is needed, got {getattr(model, 'format', None)!r}")
    return model.get_bytes()


class CharacterStudioGLBToKTX2:
    DESCRIPTION = ('Encodes the material textures of a GLB (the 2048 px painted model) to KTX2 / Basis Universal with '
                   'KTX-Software ktx create, and rewrites the GLB to KHR_texture_basisu for PlayCanvas (WebGL2 and '
                   'WebGPU). Colour textures use color_codec (sRGB); metallicRoughness, normal and occlusion use '
                   'data_codec (linear, UASTC by default). Mesh data is copied byte for byte. Set keep_png_fallback '
                   'to keep the PNG images next to the KTX2 ones. Needs KTX-Software 4.4.x: set ktx_path or CS_KTX, or '
                   'install it to the default location.')
    CATEGORY = 'Character Studio'
    RETURN_TYPES = ('FILE_3D_GLB',)
    RETURN_NAMES = ('model_3d',)
    FUNCTION = 'convert'
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'model_3d': (FILE_TYPES, {'tooltip': 'Painted GLB (Character Studio Reference Paint or Stage 8 output).'}),
            'color_codec': (['etc1s', 'uastc'], {'default': 'etc1s',
                                                 'tooltip': 'Codec for baseColor (and emissive) textures.'}),
            'data_codec': (['uastc', 'etc1s'], {'default': 'uastc',
                                                'tooltip': 'Codec for metallicRoughness, normal and occlusion. '
                                                           'ETC1S damages packed channels and normals.'}),
            'quality': (['balanced', 'high'], {'default': 'balanced'}),
            'mipmaps': ('BOOLEAN', {'default': True, 'tooltip': 'Generate the mip chain.'}),
            'keep_png_fallback': ('BOOLEAN', {'default': False,
                                              'tooltip': 'Keep the PNG images as the core texture source '
                                                         '(KHR_texture_basisu is then not required).'}),
        }, 'optional': {
            'ktx_path': ('STRING', {'default': '', 'multiline': False,
                                    'tooltip': 'Full path to ktx.exe (KTX-Software 4.4.x). Empty: CS_KTX, the '
                                               'package bin folder, PATH, then the default install folder.'}),
        }}

    def convert(self, model_3d, color_codec, data_codec, quality, mipmaps, keep_png_fallback, ktx_path=''):
        import folder_paths
        from comfy_api.latest import Types

        raw = _file_bytes(model_3d)
        result = ktx_core.convert_glb(raw, work_root=folder_paths.get_temp_directory(), color_codec=color_codec,
                                      data_codec=data_codec, quality=quality, mipmaps=mipmaps,
                                      keep_png_fallback=keep_png_fallback, ktx_path=ktx_path or '')
        report = result['report']
        print(report['summary'], flush=True)
        for text in report['warnings']:
            print(f'[Character Studio GLB to KTX2] WARNING: {text}', flush=True)
        return {'ui': {'cs_ktx2': [report]},
                'result': (Types.File3D(BytesIO(result['glb']), file_format='glb'),)}


NODE_CLASS_MAPPINGS = {'CharacterStudioGLBToKTX2': CharacterStudioGLBToKTX2}
NODE_DISPLAY_NAME_MAPPINGS = {'CharacterStudioGLBToKTX2': 'Character Studio GLB to KTX2'}
