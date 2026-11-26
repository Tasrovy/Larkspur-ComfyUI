import json
from pathlib import Path

import folder_paths
import numpy as np
from PIL import Image, ImageOps
import torch
import torchaudio
from comfy_api.latest import InputImpl

from ..core.schema import (
    FPS,
    LARKSPUR_BUNDLE_FORMAT,
    LARKSPUR_BUNDLE_VERSION,
    LarkspurAssetData,
    LarkspurJobData,
    LarkspurMediaReferenceData,
    LarkspurSegmentData,
    LoadedVideoData,
)


def _resolve_existing_file(raw_path, search_roots):
    raw_text = str(raw_path or "").strip()
    if not raw_text:
        return None
    candidate = Path(raw_text)
    if candidate.is_absolute():
        return candidate.resolve() if candidate.is_file() else None
    rel = Path(raw_text.replace("\\", "/"))
    if any(part == ".." for part in rel.parts):
        raise ValueError(f"不安全的相对资源路径（禁止目录穿越）：{raw_text}")
    for root in search_roots:
        if not root:
            continue
        root_path = Path(root).resolve()
        resolved = (root_path / rel).resolve()
        if resolved != root_path and root_path not in resolved.parents:
            continue
        if resolved.is_file():
            return resolved
    return None


def _load_image_tensor(path):
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _load_audio_dict(path, trim_start=None, trim_end=None):
    waveform, sample_rate = torchaudio.load(str(path))
    sample_rate = int(sample_rate)
    start_sample = max(0, round(float(trim_start) * sample_rate)) if trim_start is not None else 0
    end_sample = (
        min(waveform.shape[-1], round(float(trim_end) * sample_rate))
        if trim_end is not None and trim_end > 0
        else waveform.shape[-1]
    )
    if end_sample > start_sample:
        waveform = waveform[..., start_sample:end_sample]
    return {"waveform": waveform.unsqueeze(0).to(dtype=torch.float32), "sample_rate": sample_rate}


def _load_video_data(path, trim_start=None, trim_end=None):
    video_obj = InputImpl.VideoFromFile(str(path))
    components = video_obj.get_components()
    frames = components.images[..., :3]
    source_fps = float(components.frame_rate or FPS)
    audio = components.audio

    total_frames = int(frames.shape[0])
    start_idx = max(0, round(float(trim_start) * source_fps)) if trim_start is not None else 0
    end_idx = (
        min(total_frames, round(float(trim_end) * source_fps))
        if trim_end is not None and trim_end > 0
        else total_frames
    )
    if end_idx > start_idx:
        frames = frames[start_idx:end_idx]
        if audio is not None and audio.get("waveform") is not None:
            sr = int(audio["sample_rate"])
            a_start = max(0, round((start_idx / source_fps) * sr))
            a_end = min(audio["waveform"].shape[-1], round((end_idx / source_fps) * sr))
            if a_end > a_start:
                audio = {**audio, "waveform": audio["waveform"][..., a_start:a_end]}

    duration = frames.shape[0] / source_fps if source_fps > 0 else 0.0
    return LoadedVideoData(
        frames=frames,
        audio=audio,
        fps=source_fps,
        duration=duration,
        source_path=str(path),
        video_object=video_obj,
    )


def _search_roots(source_file=None, asset_base_dir=""):
    roots = []
    if asset_base_dir and str(asset_base_dir).strip():
        roots.append(Path(str(asset_base_dir).strip()))
    if source_file:
        src = Path(source_file).resolve()
        roots.append(src.parent)
        sibling_assets = src.parent / f"{src.stem}_assets"
        if sibling_assets.is_dir():
            roots.append(sibling_assets)
    try:
        roots.append(Path(folder_paths.get_input_directory()))
    except Exception:
        pass
    return roots


def load_larkspur_job_from_dict(raw, source_file="", asset_base_dir="", strict_assets=True):
    if not isinstance(raw, dict):
        raise ValueError("Larkspur 编译任务必须是 JSON 对象")
    if raw.get("format") != LARKSPUR_BUNDLE_FORMAT:
        raise ValueError(
            f"不是有效的 Larkspur 编译交付包：期望 format={LARKSPUR_BUNDLE_FORMAT!r}，实际为 {raw.get('format')!r}"
        )
    if int(raw.get("version", 0)) != LARKSPUR_BUNDLE_VERSION:
        raise ValueError(f"不支持的 Larkspur 交付包版本：{raw.get('version')}")

    video_meta = raw.get("video") or {}
    raw_segments = raw.get("segments") or []
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("Larkspur 编译交付包不包含任何生成片段")

    roots = _search_roots(source_file=source_file, asset_base_dir=asset_base_dir)
    image_cache = {}
    video_cache = {}
    audio_cache = {}

    assets = []
    for item in raw.get("assets") or []:
        if not isinstance(item, dict):
            continue
        declared = str(item.get("path") or "")
        resolved = _resolve_existing_file(declared, roots)
        assets.append(
            LarkspurAssetData(
                asset_id=str(item.get("id") or ""),
                name=str(item.get("name") or Path(declared).name or ""),
                kind=str(item.get("kind") or "image"),
                declared_path=declared,
                resolved_path=str(resolved) if resolved else None,
            )
        )

    segments = []
    for pos, seg in enumerate(raw_segments):
        if not isinstance(seg, dict):
            raise ValueError(f"片段 {pos + 1} 数据结构无效")
        refs = []
        for ref in seg.get("references") or []:
            if not isinstance(ref, dict):
                continue
            slot_type = str(ref.get("slotType") or "image")
            declared = str(ref.get("assetPath") or "")
            resolved = _resolve_existing_file(declared, roots)
            trim_start = ref.get("trimStart")
            trim_end = ref.get("trimEnd")
            img_tensor = None
            vid_data = None
            aud_data = None

            if resolved is None:
                if strict_assets and declared:
                    raise FileNotFoundError(
                        f"片段 {pos + 1} 引用的媒体文件未找到：{declared}（可在 LarkspurJobLoader 中指定 asset_base_dir 或关闭 strict_assets 进行纯文本预览）"
                    )
            else:
                key = str(resolved)
                if slot_type in ("image", "first_frame", "last_frame"):
                    if key not in image_cache:
                        image_cache[key] = _load_image_tensor(resolved)
                    img_tensor = image_cache[key]
                elif slot_type == "video":
                    vkey = (key, trim_start, trim_end)
                    if vkey not in video_cache:
                        video_cache[vkey] = _load_video_data(resolved, trim_start, trim_end)
                    vid_data = video_cache[vkey]
                elif slot_type == "audio":
                    akey = (key, trim_start, trim_end)
                    if akey not in audio_cache:
                        audio_cache[akey] = _load_audio_dict(resolved, trim_start, trim_end)
                    aud_data = audio_cache[akey]

            refs.append(
                LarkspurMediaReferenceData(
                    slot_type=slot_type,
                    slot_index=int(ref.get("slotIndex") or (len(refs) + 1)),
                    label=str(ref.get("label") or ""),
                    asset_id=str(ref.get("assetId") or ""),
                    declared_path=declared,
                    resolved_path=str(resolved) if resolved else None,
                    role=str(ref.get("role") or ""),
                    usage=str(ref.get("usage") or ""),
                    trim_start=float(trim_start) if trim_start is not None else None,
                    trim_end=float(trim_end) if trim_end is not None else None,
                    resize_to_target=bool(ref.get("resizeToTarget", True)),
                    person_id=str(ref.get("personId") or ""),
                    person_description=str(ref.get("personDescription") or ""),
                    image=img_tensor,
                    video=vid_data,
                    audio=aud_data,
                )
            )

        cached_video = None
        cached_version = 0
        cached_raw = seg.get("cachedResult")
        if isinstance(cached_raw, dict) and cached_raw.get("assetPath"):
            cached_resolved = _resolve_existing_file(cached_raw.get("assetPath"), roots)
            if cached_resolved is not None:
                cached_video = InputImpl.VideoFromFile(str(cached_resolved))
                cached_version = int(cached_raw.get("version") or 1)
            elif strict_assets:
                raise FileNotFoundError(f"片段 {pos + 1} 绑定的已生成结果视频未找到：{cached_raw.get('assetPath')}")

        segments.append(
            LarkspurSegmentData(
                segment_index=int(seg.get("segmentIndex", pos)),
                start_seconds=float(seg.get("startSeconds", 0.0)),
                end_seconds=float(seg.get("endSeconds", 0.0)),
                start_frame=int(seg.get("startFrame", 0)),
                end_frame=int(seg.get("endFrame", 0)),
                visible_frames=max(1, int(seg.get("visibleFrames", 1))),
                locked_frames=max(0, int(seg.get("lockedFrames", 0))),
                generation_frames=max(1, int(seg.get("generationFrames", seg.get("visibleFrames", 1)))),
                trailing_frames=max(0, int(seg.get("trailingFrames", 0))),
                context_mode=str(seg.get("contextMode") or "off"),
                prompt=str(seg.get("prompt") or ""),
                native_prompt=str(seg.get("nativePrompt") or seg.get("prompt") or ""),
                has_override=bool(seg.get("hasOverride", False)),
                references=tuple(refs),
                cached_video=cached_video,
                cached_video_version=cached_version,
            )
        )

    return LarkspurJobData(
        project_id=str(raw.get("projectId") or ""),
        project_name=str(raw.get("projectName") or "Untitled Larkspur Job"),
        target_id=str(raw.get("targetId") or ""),
        target_name=str(raw.get("targetName") or raw.get("targetId") or ""),
        source_hash=str(raw.get("sourceHash") or ""),
        mode=str(video_meta.get("mode") or ""),
        fps=max(1, int(video_meta.get("fps") or FPS)),
        width=max(16, int(video_meta.get("width") or 1280)),
        height=max(16, int(video_meta.get("height") or 720)),
        aspect_ratio=str(video_meta.get("aspectRatio") or "16:9"),
        total_duration_seconds=float(video_meta.get("totalDurationSeconds") or 0.0),
        total_visible_frames=max(1, int(video_meta.get("totalVisibleFrames") or sum(s.visible_frames for s in segments))),
        settings=dict(raw.get("settings") or {}),
        runner_hints=dict(raw.get("runnerHints") or {}),
        assets=tuple(assets),
        segments=tuple(segments),
        source_file=str(source_file or ""),
    )


def parse_larkspur_job_json(text, asset_base_dir="", strict_assets=True):
    parsed = json.loads(text)
    return load_larkspur_job_from_dict(parsed, source_file="", asset_base_dir=asset_base_dir, strict_assets=strict_assets)


def load_larkspur_job_from_file(job_file_path, asset_base_dir="", strict_assets=True):
    roots = _search_roots(asset_base_dir=asset_base_dir)
    resolved = _resolve_existing_file(job_file_path, roots)
    if resolved is None:
        raise FileNotFoundError(f"找不到 Larkspur 编译交付包：{job_file_path}")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    return load_larkspur_job_from_dict(
        raw,
        source_file=str(resolved),
        asset_base_dir=asset_base_dir,
        strict_assets=strict_assets,
    )
