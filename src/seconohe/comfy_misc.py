# Copyright (c) 2025 Salvador E. Tropea
# Copyright (c) 2025 Instituto Nacional de Tecnología Industrial
# License: GPLv3
# Project: SeCoNoHe
#
# ComfyUI Misc. types and definitions all of them with defaults

try:
    from server import PromptServer
except Exception:
    PromptServer = None

try:
    from nodes import MAX_RESOLUTION
except Exception:
    MAX_RESOLUTION = 16384

try:
    from nodes import ImageScale
    upscale_methods = ImageScale.upscale_methods
except Exception:
    upscale_methods = ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]

try:
    from comfy.comfy_types.node_typing import IO, ComfyNodeABC
except ModuleNotFoundError:
    class IO:
        BOOLEAN = "BOOLEAN"
        INT = "INT"
        FLOAT = "FLOAT"
        STRING = "STRING"
        NUMBER = "FLOAT,INT"
        IMAGE = "IMAGE"
        MASK = "MASK"
        ANY = "*"
    ComfyNodeABC = object

try:
    from comfy_execution.graph import ExecutionBlocker
except Exception:
    def ExecutionBlocker(msg):
        return None

try:
    from folder_paths import get_input_directory, get_output_directory, get_annotated_filepath
except ModuleNotFoundError:
    # No ComfyUI, this is a test environment
    def get_input_directory():
        return "./"
    get_output_directory = get_input_directory

    def get_annotated_filepath(name):
        return name


try:
    from comfy.utils import ProgressBar
except Exception:
    class ProgressBar():
        def __init__(self, items):
            pass

        def update(self, inc):
            pass
