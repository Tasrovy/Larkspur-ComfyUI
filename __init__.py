from typing_extensions import override

from comfy_api.latest import ComfyExtension

from . import bridge, core, minimax_h3
from .bridge import BRIDGE_NODES
from .minimax_h3 import H3_NODES


WEB_DIRECTORY = "./web"


class LarkspurComfyExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return [*BRIDGE_NODES, *H3_NODES]


async def comfy_entrypoint():
    return LarkspurComfyExtension()


__all__ = ["bridge", "comfy_entrypoint", "core", "minimax_h3", "WEB_DIRECTORY"]
