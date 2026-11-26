import math

import torch
import comfy.utils

from .schema import ASPECT_RATIOS, FPS


def _frame_index(seconds, fps=FPS):
    return int(float(seconds) * fps + 0.5)


def _frame_time(frame, fps=FPS):
    return frame / fps


def _time(seconds):
    rounded = round(float(seconds), 2)
    return f"{int(rounded)}" if rounded.is_integer() else f"{rounded:g}"


def _video_size(megapixels, aspect_ratio):
    ratio_width, ratio_height = ASPECT_RATIOS.get(aspect_ratio, (16, 9))
    scale = math.sqrt(megapixels * 1024 * 1024 / (ratio_width * ratio_height))
    return max(32, round(ratio_width * scale / 32) * 32), max(32, round(ratio_height * scale / 32) * 32)


def _video_length(duration, fps=FPS):
    frames = max(5, math.ceil(float(duration) * fps))
    remainder = (frames - 5) % 17
    return frames if remainder == 0 else frames + (17 - remainder)


def _match_reference_video(frames, width, height):
    frames = frames[..., :3]
    if frames.shape[1] == height and frames.shape[2] == width:
        return frames
    return comfy.utils.common_upscale(frames.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
