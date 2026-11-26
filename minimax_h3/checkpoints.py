import hashlib
import json
import os
import re
from pathlib import Path

import folder_paths
import torch
import comfy.nested_tensor
import comfy.utils
from comfy_api.latest import InputImpl, Types, io, ui

from ..core.schema import INTERNAL_CATEGORY
from ..core.utils import _video_size


CACHE_SUBFOLDER = "video/Larkspur H3 Segments"
SECOND_PASS_CACHE_SUBFOLDER = "video/Larkspur H3 Second Pass"
_CACHE_NAME = re.compile(r"(?:segment|second_segment)_\d{3}_[0-9a-f]{24}\.mp4")


def _cache_path(filename):
    if not _CACHE_NAME.fullmatch(filename):
        raise ValueError("无效的 Larkspur H3 分段缓存文件名")
    root = Path(folder_paths.get_output_directory()).resolve()
    subfolder = SECOND_PASS_CACHE_SUBFOLDER if filename.startswith("second_segment_") else CACHE_SUBFOLDER
    folder = (root / subfolder).resolve()
    if folder != root and root not in folder.parents:
        raise ValueError("Larkspur H3 分段缓存目录超出输出目录")
    return folder / filename


def _latent_path(filename):
    return _cache_path(filename).with_suffix(".safetensors")


def _save_latent(path, latent):
    streams = list(latent["samples"].unbind())
    if len(streams) != 2:
        raise ValueError("分段缓存需要 MiniMax H3 配对的视频和音频 Latent")
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.safetensors")
    try:
        comfy.utils.save_torch_file(
            {
                "video": streams[0].detach().to(device="cpu").contiguous(),
                "audio": streams[1].detach().to(device="cpu").contiguous(),
            },
            temporary,
            metadata={"format": "larkspur-h3-av-latent-v1"},
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_latent(path):
    if not path.is_file():
        return None
    tensors = comfy.utils.load_torch_file(str(path), safe_load=True)
    if "video" not in tensors or "audio" not in tensors:
        raise ValueError(f"Larkspur H3 分段 Latent 缓存内容不完整：{path.name}")
    return {"samples": comfy.nested_tensor.NestedTensor((tensors["video"], tensors["audio"]))}


def _saved_results(filenames):
    return [
        ui.SavedResult(
            name,
            SECOND_PASS_CACHE_SUBFOLDER if name.startswith("second_segment_") else CACHE_SUBFOLDER,
            io.FolderType.output,
        )
        for name in filenames
    ]


def _tensor_digest(tensor, memo):
    if tensor is None:
        return "none"
    key = id(tensor)
    if key in memo:
        return memo[key]
    value = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode())
    digest.update(str(value.dtype).encode())
    raw = value.view(torch.uint8).numpy()
    digest.update(memoryview(raw).cast("B"))
    memo[key] = digest.hexdigest()
    return memo[key]


def _audio_digest(audio, memo):
    if not isinstance(audio, dict) or audio.get("waveform") is None:
        return "none"
    return f"{audio.get('sample_rate')}:{_tensor_digest(audio['waveform'], memo)}"


def segment_cache_files(h3_job, model, sampler, cache_version):
    memo = {}
    previous = ""
    files = []
    width, height = _video_size(h3_job.megapixels, h3_job.aspect_ratio)
    model_signature = {
        "class": f"{type(model.model).__module__}.{type(model.model).__qualname__}",
        "size": model.model_size(),
        "patch_keys": sorted(map(str, model.patches)),
        "sampler": f"{type(sampler).__module__}.{type(sampler).__qualname__}",
        "cache_version": int(cache_version),
    }

    for index, seg in enumerate(h3_job.segments):
        if seg.cached_video is not None:
            payload = {
                "pipeline": "larkspur-rendered-result-v1",
                "index": index,
                "range": [seg.start_seconds, seg.end_seconds],
                "width": width,
                "height": height,
                "version": seg.cached_video_version,
            }
            previous = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            files.append(f"segment_{index + 1:03d}_{previous[:24]}.mp4")
            continue

        payload = {
            "pipeline": "larkspur-h3-v1",
            "index": index,
            "range": [seg.start_seconds, seg.end_seconds],
            "prompt": seg.prompt,
            "width": width,
            "height": height,
            "length": seg.generation_frames,
            "seed": (h3_job.seed + index) & 0xffffffffffffffff,
            "scheduler": h3_job.scheduler,
            "steps": h3_job.steps,
            "denoise": h3_job.denoise,
            "ref_image_size": h3_job.ref_image_size,
            "visible_frames": seg.visible_frames,
            "locked_frames": seg.locked_frames,
            "trailing_frames": seg.trailing_frames,
            "context_mode": seg.context_mode,
            "model": model_signature,
            "previous": previous,
            "images": [
                _tensor_digest(r.image, memo)
                for r in seg.references
                if r.slot_type in ("image", "first_frame", "last_frame")
            ],
            "videos": [
                {
                    "role": r.role,
                    "resize_to_target": r.resize_to_target,
                    "frames": _tensor_digest(r.video.frames if r.video else None, memo),
                    "audio": _audio_digest(r.video.audio if r.video else None, memo),
                }
                for r in seg.references
                if r.slot_type == "video"
            ],
            "audios": [_audio_digest(r.audio, memo) for r in seg.references if r.slot_type == "audio"],
        }
        previous = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        files.append(f"segment_{index + 1:03d}_{previous[:24]}.mp4")
    return tuple(files)


def second_pass_cache_files(batch, model, sampler, settings, cache_version):
    model_signature = {
        "class": f"{type(model.model).__module__}.{type(model.model).__qualname__}",
        "size": model.model_size(),
        "patch_keys": sorted(map(str, model.patches)),
        "sampler": f"{type(sampler).__module__}.{type(sampler).__qualname__}",
        "cache_version": int(cache_version),
    }
    previous = ""
    files = []
    for entry in batch.entries:
        payload = {
            "pipeline": "larkspur-second-pass-v1",
            "segment": entry.segment_index,
            "source": entry.cache_file,
            "start_time": entry.start_time,
            "end_time": entry.end_time,
            "context_frames": entry.context_frames,
            "context_mode": entry.context_mode,
            "generation_frames": entry.generation_frames,
            "visible_frames": entry.visible_frames,
            "visible_duration": entry.visible_duration,
            "settings": settings,
            "model": model_signature,
            "previous": previous,
        }
        previous = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        files.append(f"second_segment_{entry.segment_index + 1:03d}_{previous[:24]}.mp4")
    return tuple(files)


class LarkspurH3SegmentCheckpoint(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SegmentCheckpoint",
            display_name="Larkspur H3 保存分段（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                io.Video.Input("video"),
                io.String.Input("cache_file"),
                io.String.Input("preview_files"),
                io.Latent.Input("latent", optional=True),
            ],
            outputs=[io.Video.Output(display_name="video"), io.Latent.Output(display_name="latent")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, video, cache_file, preview_files, latent=None):
        path = _cache_path(cache_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        if latent is not None:
            _save_latent(_latent_path(cache_file), latent)
        temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.mp4")
        try:
            video.save_to(temporary, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        files = json.loads(preview_files)
        saved_video = InputImpl.VideoFromFile(str(path))
        return io.NodeOutput(saved_video, latent, ui=ui.PreviewVideo(_saved_results(files)))


class LarkspurH3SegmentCheckpointLoad(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SegmentCheckpointLoad",
            display_name="Larkspur H3 读取分段（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[io.String.Input("cache_file"), io.String.Input("preview_files")],
            outputs=[io.Video.Output(display_name="video"), io.Latent.Output(display_name="latent")],
        )

    @classmethod
    def execute(cls, cache_file, preview_files):
        path = _cache_path(cache_file)
        if not path.is_file():
            raise FileNotFoundError(f"Larkspur H3 分段缓存不存在：{path.name}")
        files = json.loads(preview_files)
        video = InputImpl.VideoFromFile(str(path))
        return io.NodeOutput(video, _load_latent(_latent_path(cache_file)), ui=ui.PreviewVideo(_saved_results(files)))
