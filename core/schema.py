from dataclasses import dataclass

from comfy_api.latest import io


BRIDGE_CATEGORY = "Larkspur"
H3_CATEGORY = "Larkspur/MiniMax H3"
INTERNAL_CATEGORY = "Larkspur/内部"

LARKSPUR_BUNDLE_FORMAT = "larkspur-compiled-job"
LARKSPUR_BUNDLE_VERSION = 1

FPS = 24
ASPECT_RATIOS = {
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
    "3:2": (3, 2),
    "2:3": (2, 3),
    "21:9": (21, 9),
}

LARKSPUR_JOB = io.Custom("LARKSPUR_JOB")
LARKSPUR_H3_JOB = io.Custom("LARKSPUR_H3_JOB")
LARKSPUR_H3_SECOND_PASS_ENTRY = io.Custom("LARKSPUR_H3_SECOND_PASS_ENTRY")
LARKSPUR_H3_SECOND_PASS_BATCH = io.Custom("LARKSPUR_H3_SECOND_PASS_BATCH")


@dataclass(frozen=True, slots=True, eq=False)
class LoadedVideoData:
    frames: object
    audio: object | None
    fps: float
    duration: float
    source_path: str = ""
    video_object: object | None = None


@dataclass(frozen=True, slots=True)
class LarkspurAssetData:
    asset_id: str
    name: str
    kind: str
    declared_path: str
    resolved_path: str | None


@dataclass(frozen=True, slots=True, eq=False)
class LarkspurMediaReferenceData:
    slot_type: str  # "image" | "video" | "audio" | "first_frame" | "last_frame"
    slot_index: int
    label: str
    asset_id: str
    declared_path: str
    resolved_path: str | None
    role: str
    usage: str
    trim_start: float | None = None
    trim_end: float | None = None
    resize_to_target: bool = True
    person_id: str = ""
    person_description: str = ""
    image: object | None = None
    video: LoadedVideoData | None = None
    audio: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class LarkspurSegmentData:
    segment_index: int
    start_seconds: float
    end_seconds: float
    start_frame: int
    end_frame: int
    visible_frames: int
    locked_frames: int
    generation_frames: int
    trailing_frames: int
    context_mode: str  # "full" | "audio" | "off"
    prompt: str
    native_prompt: str
    has_override: bool
    references: tuple[LarkspurMediaReferenceData, ...]
    cached_video: object | None = None
    cached_video_version: int = 0


@dataclass(frozen=True, slots=True)
class LarkspurJobData:
    project_id: str
    project_name: str
    target_id: str
    target_name: str
    source_hash: str
    mode: str
    fps: int
    width: int
    height: int
    aspect_ratio: str
    total_duration_seconds: float
    total_visible_frames: int
    settings: dict
    runner_hints: dict
    assets: tuple[LarkspurAssetData, ...]
    segments: tuple[LarkspurSegmentData, ...]
    source_file: str = ""


@dataclass(frozen=True, slots=True)
class LarkspurH3JobData:
    source_job: LarkspurJobData
    megapixels: float
    aspect_ratio: str
    seed: int
    scheduler: str
    steps: int
    denoise: float
    ref_image_size: str
    continuity_seconds: float
    empty_sections: str
    prompt_format: str
    segments: tuple[LarkspurSegmentData, ...]


@dataclass(frozen=True, slots=True)
class SecondPassConditioningSource:
    generation_job: LarkspurH3JobData
    clip: object
    video_vae: object
    audio_vae: object


@dataclass(frozen=True, slots=True)
class SecondPassEntryData:
    segment_index: int
    conditioning: object | None
    latent: object | None
    video: object
    start_time: float
    end_time: float
    context_frames: int
    generation_frames: int
    visible_frames: int
    visible_duration: float
    cache_file: str
    context_mode: str = "full"
    conditioning_source: SecondPassConditioningSource | None = None


@dataclass(frozen=True, slots=True)
class SecondPassBatchData:
    entries: tuple[SecondPassEntryData, ...]


for _custom_type, _data_type in (
    (LARKSPUR_JOB, LarkspurJobData),
    (LARKSPUR_H3_JOB, LarkspurH3JobData),
    (LARKSPUR_H3_SECOND_PASS_ENTRY, SecondPassEntryData),
    (LARKSPUR_H3_SECOND_PASS_BATCH, SecondPassBatchData),
):
    _custom_type.Type = _data_type
