import importlib.util
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _ensure_comfy_on_path():
    candidates = []
    if os.environ.get("COMFYUI_ROOT"):
        candidates.append(Path(os.environ["COMFYUI_ROOT"]))
    if len(PROJECT_ROOT.parents) >= 2 and (PROJECT_ROOT.parents[1] / "comfy_api").is_dir():
        candidates.append(PROJECT_ROOT.parents[1])
    for candidate in candidates:
        resolved = str(candidate.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


_ensure_comfy_on_path()

_CACHED_MODULE = None


def load_extension_module():
    global _CACHED_MODULE
    if _CACHED_MODULE is not None:
        return _CACHED_MODULE
    spec = importlib.util.spec_from_file_location(
        "larkspur_comfyui_pkg",
        PROJECT_ROOT / "__init__.py",
        submodule_search_locations=[str(PROJECT_ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["larkspur_comfyui_pkg"] = module
    spec.loader.exec_module(module)
    _CACHED_MODULE = module
    return module


def make_sample_bundle(target_id="minimax-h3", image_path="assets/lin.png"):
    return {
        "format": "larkspur-compiled-job",
        "version": 1,
        "exportedAt": "2026-11-26T15:00:00.000Z",
        "projectId": "proj_test",
        "projectName": "Rain Overpass Test",
        "targetId": target_id,
        "targetName": "MiniMax H3" if target_id == "minimax-h3" else "Generic Cinematic",
        "sourceHash": "a" * 64,
        "settings": {
            "promptFormat": "Ref",
            "megapixels": 0.98,
            "continuitySeconds": 0.8,
            "seed": 42,
            "scheduler": "simple",
            "steps": 25,
            "denoise": 1.0,
            "refImageSize": "match",
            "emptySections": "自动补全",
        },
        "video": {
            "mode": "Ref2VA" if target_id == "minimax-h3" else "Narrative",
            "fps": 24,
            "width": 1344,
            "height": 768,
            "aspectRatio": "16:9",
            "totalDurationSeconds": 8.0,
            "totalVisibleFrames": 192,
        },
        "assets": [
            {"id": "asset_lin", "name": "lin.png", "kind": "image", "path": image_path},
        ],
        "segments": [
            {
                "segmentIndex": 0,
                "startSeconds": 0.0,
                "endSeconds": 4.0,
                "startFrame": 0,
                "endFrame": 96,
                "visibleFrames": 96,
                "lockedFrames": 0,
                "generationFrames": 107,
                "trailingFrames": 11,
                "contextMode": "off",
                "prompt": "subject_definitions:\n<Subject 1> is Lin from <Picture 1>.\n\nsummary:\nTest seg 1.\n\nretention_analysis:\n<Subject 1>: fully_preserved\n\ndetailed_description:\n[Shot 1] Lin turns slowly.\n\noverall_soundscape:\nRain.\n\nnon_diegetic_music:\nN/A",
                "nativePrompt": "native seg 1",
                "hasOverride": False,
                "references": [
                    {
                        "slotType": "image",
                        "slotIndex": 1,
                        "label": "<Picture 1>",
                        "assetId": "asset_lin",
                        "assetPath": image_path,
                        "role": "character:Lin",
                        "usage": "Preserve identity",
                    }
                ],
                "cachedResult": None,
            },
            {
                "segmentIndex": 1,
                "startSeconds": 4.0,
                "endSeconds": 8.0,
                "startFrame": 96,
                "endFrame": 192,
                "visibleFrames": 96,
                "lockedFrames": 5,
                "generationFrames": 107,
                "trailingFrames": 6,
                "contextMode": "full",
                "prompt": "subject_definitions:\n<Subject 1> is Lin from <Picture 1>.\n\nsummary:\nTest seg 2.\n\nretention_analysis:\n<Subject 1>: fully_preserved\n\ndetailed_description:\n[Shot 1] Lin steps forward.\n\noverall_soundscape:\nRain.\n\nnon_diegetic_music:\nN/A",
                "nativePrompt": "native seg 2",
                "hasOverride": True,
                "references": [
                    {
                        "slotType": "image",
                        "slotIndex": 1,
                        "label": "<Picture 1>",
                        "assetId": "asset_lin",
                        "assetPath": image_path,
                        "role": "character:Lin",
                        "usage": "Preserve identity",
                    }
                ],
                "cachedResult": None,
            },
        ],
        "runnerHints": {
            "comfyui": {
                "compatibleExtension": "ComfyUI-Minimax-H3-Prompt-Builder",
                "megapixels": 0.98,
                "aspect_ratio": "16:9",
                "seed": 42,
                "scheduler": "simple",
                "steps": 25,
                "denoise": 1.0,
                "ref_image_size": "match",
                "continuity_seconds": 0.8,
                "empty_sections": "自动补全",
                "prompt_format": "Ref",
                "source_hash": "a" * 64,
            }
        },
    }
