from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

from .four_view import NODE_CLASS_MAPPINGS as FOUR_VIEW_NODES, NODE_DISPLAY_NAME_MAPPINGS as FOUR_VIEW_NAMES

from .turnaround import CharacterStudioSplitTurnaroundSheet

NODE_CLASS_MAPPINGS.update(FOUR_VIEW_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(FOUR_VIEW_NAMES)

NODE_CLASS_MAPPINGS["CharacterStudioSplitTurnaroundSheet"] = CharacterStudioSplitTurnaroundSheet
NODE_DISPLAY_NAME_MAPPINGS["CharacterStudioSplitTurnaroundSheet"] = "Character Studio - Split Turnaround Sheet"

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
