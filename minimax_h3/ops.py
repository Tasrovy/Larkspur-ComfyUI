import torch
import comfy.model_management
import comfy.sample
import comfy.utils
from comfy_api.latest import io

from ..core.schema import (
    ASPECT_RATIOS,
    FPS,
    INTERNAL_CATEGORY,
    LARKSPUR_H3_JOB,
    LARKSPUR_H3_SECOND_PASS_BATCH,
    LARKSPUR_H3_SECOND_PASS_ENTRY,
    SecondPassBatchData,
    SecondPassConditioningSource,
    SecondPassEntryData,
)
from ..core.utils import _video_size
from .context_lock import _lock_context_prefix


SECOND_PASS_UPSCALE_METHODS = {
    "Lanczos（高质量）": "lanczos",
    "双三次": "bicubic",
    "双线性": "bilinear",
    "区域平均": "area",
    "最近邻": "nearest-exact",
}
SECOND_PASS_CROP_MODES = {"拉伸到目标比例": "disabled", "居中裁切到目标比例": "center"}
AUDIO_SAMPLE_TOLERANCE = 8


class LarkspurH3SegmentSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SegmentSampler",
            display_name="Larkspur H3 分段采样（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                io.Noise.Input("noise"),
                io.Guider.Input("guider"),
                io.Sampler.Input("sampler"),
                io.Sigmas.Input("sigmas"),
                io.Latent.Input("latent_image"),
            ],
            outputs=[io.Latent.Output(display_name="output")],
        )

    @classmethod
    def execute(cls, noise, guider, sampler, sigmas, latent_image):
        latent = latent_image.copy()
        samples_in = comfy.sample.fix_empty_latent_channels(
            guider.model_patcher,
            latent["samples"],
            latent.get("downscale_ratio_spacial"),
            latent.get("downscale_ratio_temporal"),
        )
        latent["samples"] = samples_in
        progress = comfy.utils.ProgressBar(sigmas.shape[-1] - 1)

        def callback(step, _x0, _x, total_steps):
            progress.update_absolute(step + 1, total_steps)

        samples = guider.sample(
            noise.generate_noise(latent),
            samples_in,
            sampler,
            sigmas,
            denoise_mask=latent.get("noise_mask"),
            callback=callback,
            disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
            seed=noise.seed,
        )
        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out["samples"] = samples.to(comfy.model_management.intermediate_device())
        return io.NodeOutput(out)


class LarkspurH3SegmentResultPrepare(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SegmentResultPrepare",
            display_name="Larkspur H3 整理已有片段（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                io.Video.Input("video"),
                io.Float.Input("duration_seconds", min=0.01, step=0.01),
                io.Int.Input("width", min=32),
                io.Int.Input("height", min=32),
            ],
            outputs=[io.Image.Output(display_name="images"), io.Audio.Output(display_name="audio")],
        )

    @classmethod
    def execute(cls, video, duration_seconds, width, height):
        components = video.get_components()
        frames = components.images[..., :3]
        source_fps = float(components.frame_rate)
        target_frames = max(1, round(duration_seconds * FPS))
        if source_fps <= 0 or frames.shape[0] / source_fps + 0.5 / FPS < duration_seconds:
            raise ValueError("已生成结果视频短于其动作片段，无法作为完整片段使用")
        positions = torch.arange(target_frames, device=frames.device, dtype=torch.float32) * (source_fps / FPS)
        indices = positions.round().long().clamp(max=frames.shape[0] - 1)
        frames = frames.index_select(0, indices)
        if frames.shape[1:3] != (height, width):
            frames = comfy.utils.common_upscale(
                frames.movedim(-1, 1), width, height, "lanczos", "disabled"
            ).movedim(1, -1)

        sample_rate = 32000
        sample_count = max(1, round(duration_seconds * sample_rate))
        if components.audio is None:
            waveform = torch.zeros((1, 2, sample_count), dtype=torch.float32)
        else:
            waveform = components.audio["waveform"]
            source_rate = int(components.audio["sample_rate"])
            if source_rate != sample_rate:
                resampled = max(1, round(waveform.shape[-1] * sample_rate / source_rate))
                shape = waveform.shape
                waveform = torch.nn.functional.interpolate(
                    waveform.reshape(-1, 1, shape[-1]),
                    size=resampled,
                    mode="linear",
                    align_corners=False,
                ).reshape(*shape[:-1], resampled)
            if waveform.shape[1] == 1:
                waveform = waveform.repeat(1, 2, 1)
            elif waveform.shape[1] > 2:
                waveform = waveform[:, :2]
            waveform = torch.nn.functional.pad(
                waveform[..., :sample_count], (0, max(0, sample_count - waveform.shape[-1]))
            )
        return io.NodeOutput(frames, {"waveform": waveform, "sample_rate": sample_rate})


class LarkspurH3SegmentTrim(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SegmentTrim",
            display_name="Larkspur H3 片段裁切（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                io.Image.Input("images"),
                io.Audio.Input("audio"),
                io.Int.Input("context_frames", min=0),
                io.Float.Input("duration_seconds", min=0.01, step=0.01),
                io.Int.Input("generated_frames", min=0, default=0, optional=True),
                io.Int.Input("visible_frames", min=0, default=0, optional=True),
            ],
            outputs=[io.Image.Output(display_name="images"), io.Audio.Output(display_name="audio")],
        )

    @classmethod
    def execute(cls, images, audio, context_frames, duration_seconds, generated_frames=0, visible_frames=0):
        if generated_frames and images.shape[0] != generated_frames:
            raise ValueError(f"模型解码得到 {images.shape[0]} 帧，但本次生成目标为 {generated_frames} 帧")
        context_frames = min(max(0, int(context_frames)), max(0, images.shape[0] - 1))
        images = images[context_frames:]
        frame_count = min(images.shape[0], max(1, visible_frames or round(duration_seconds * FPS)))
        images = images[:frame_count]
        sample_rate = audio["sample_rate"]
        audio_offset = min(audio["waveform"].shape[-1], round((context_frames / FPS) * sample_rate))
        waveform = audio["waveform"][..., audio_offset:]
        sample_count = round((frame_count / FPS) * sample_rate)
        waveform = torch.nn.functional.pad(
            waveform[..., :sample_count], (0, max(0, sample_count - waveform.shape[-1]))
        )
        return io.NodeOutput(images, {**audio, "waveform": waveform})


class LarkspurH3SecondPassResize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SecondPassResize",
            display_name="Larkspur H3 二采画面放大（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                io.Image.Input("images"),
                io.Float.Input("megapixels", min=0.01, max=16.0, step=0.01),
                io.Combo.Input("aspect_ratio", options=list(ASPECT_RATIOS)),
                io.Combo.Input("upscale_method", options=list(SECOND_PASS_UPSCALE_METHODS)),
                io.Combo.Input("crop_mode", options=list(SECOND_PASS_CROP_MODES)),
            ],
            outputs=[io.Image.Output(display_name="images")],
        )

    @classmethod
    def execute(cls, images, megapixels, aspect_ratio, upscale_method="Lanczos（高质量）", crop_mode="拉伸到目标比例"):
        width, height = _video_size(megapixels, aspect_ratio)
        images = images[..., :3]
        if images.shape[1:3] != (height, width):
            images = comfy.utils.common_upscale(
                images.movedim(-1, 1),
                width,
                height,
                SECOND_PASS_UPSCALE_METHODS[upscale_method],
                SECOND_PASS_CROP_MODES[crop_mode],
            ).movedim(1, -1)
        return io.NodeOutput(images)


class LarkspurH3SecondPassEntryPack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SecondPassEntryPack",
            display_name="Larkspur H3 二采片段打包（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                io.Video.Input("video"),
                io.Int.Input("segment_index"),
                io.Float.Input("start_time"),
                io.Float.Input("end_time"),
                io.Int.Input("context_frames"),
                io.Int.Input("generation_frames"),
                io.Int.Input("visible_frames"),
                io.Float.Input("visible_duration"),
                io.String.Input("cache_file"),
                io.Combo.Input("context_mode", options=["full", "audio", "off"], default="full"),
                io.Conditioning.Input("conditioning", optional=True),
                io.Latent.Input("latent", optional=True),
                LARKSPUR_H3_JOB.Input("h3_job", optional=True),
                io.Clip.Input("clip", optional=True),
                io.Vae.Input("video_vae", optional=True),
                io.Vae.Input("audio_vae", optional=True),
            ],
            outputs=[LARKSPUR_H3_SECOND_PASS_ENTRY.Output(display_name="entry")],
        )

    @classmethod
    def execute(
        cls,
        video,
        segment_index,
        start_time,
        end_time,
        context_frames,
        generation_frames,
        visible_frames,
        visible_duration,
        cache_file,
        context_mode="full",
        conditioning=None,
        latent=None,
        h3_job=None,
        clip=None,
        video_vae=None,
        audio_vae=None,
    ):
        source = (
            SecondPassConditioningSource(h3_job, clip, video_vae, audio_vae)
            if h3_job is not None and conditioning is None
            else None
        )
        return io.NodeOutput(
            SecondPassEntryData(
                segment_index,
                conditioning,
                latent,
                video,
                start_time,
                end_time,
                context_frames,
                generation_frames,
                visible_frames,
                visible_duration,
                cache_file,
                context_mode,
                source,
            )
        )


class LarkspurH3SecondPassBatchAppend(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SecondPassBatchAppend",
            display_name="Larkspur H3 二采任务打包（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                LARKSPUR_H3_SECOND_PASS_ENTRY.Input("entry"),
                LARKSPUR_H3_SECOND_PASS_BATCH.Input("batch", optional=True),
            ],
            outputs=[LARKSPUR_H3_SECOND_PASS_BATCH.Output(display_name="second_pass_batch")],
        )

    @classmethod
    def execute(cls, entry, batch=None):
        entries = batch.entries if batch is not None else ()
        return io.NodeOutput(SecondPassBatchData((*entries, entry)))


class LarkspurH3SegmentJoin(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SegmentJoin",
            display_name="Larkspur H3 分段拼接（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                io.Image.Input("previous_images"),
                io.Audio.Input("previous_audio"),
                io.Image.Input("current_images"),
                io.Audio.Input("current_audio"),
            ],
            outputs=[io.Image.Output(display_name="images"), io.Audio.Output(display_name="audio")],
        )

    @classmethod
    def execute(cls, previous_images, previous_audio, current_images, current_audio):
        if previous_images.shape[1:] != current_images.shape[1:]:
            raise ValueError("分段画面尺寸不一致，无法拼接")
        if previous_audio["sample_rate"] != current_audio["sample_rate"]:
            raise ValueError("分段音频采样率不一致，无法拼接")
        sample_rate = previous_audio["sample_rate"]
        previous_samples = round((previous_images.shape[0] / FPS) * sample_rate)
        current_samples = round((current_images.shape[0] / FPS) * sample_rate)
        previous_waveform = previous_audio["waveform"]
        current_waveform = current_audio["waveform"]
        if abs(previous_waveform.shape[-1] - previous_samples) > AUDIO_SAMPLE_TOLERANCE:
            raise ValueError("上一段音频长度与画面帧数不一致，无法拼接")
        if abs(current_waveform.shape[-1] - current_samples) > AUDIO_SAMPLE_TOLERANCE:
            raise ValueError("当前段音频长度与画面帧数不一致，无法拼接")

        images = torch.cat((previous_images, current_images), dim=0)
        waveform = torch.cat((previous_waveform, current_waveform), dim=-1)
        sample_count = round((images.shape[0] / FPS) * sample_rate)
        waveform = torch.nn.functional.pad(
            waveform[..., :sample_count], (0, max(0, sample_count - waveform.shape[-1]))
        )
        return io.NodeOutput(images, {**current_audio, "waveform": waveform})


class LarkspurH3SecondPassLock(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SecondPassLock",
            display_name="Larkspur H3 二采段间锁定（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                io.Latent.Input("latent"),
                io.Vae.Input("video_vae"),
                io.Vae.Input("audio_vae"),
                io.Int.Input("locked_frames"),
                io.Boolean.Input("lock_video", default=True),
                io.Int.Input("width", default=0, min=0, optional=True),
                io.Int.Input("height", default=0, min=0, optional=True),
                io.Image.Input("previous_images", optional=True),
                io.Audio.Input("previous_audio", optional=True),
                io.Latent.Input("previous_latent", optional=True),
            ],
            outputs=[io.Latent.Output(display_name="latent")],
        )

    @classmethod
    def execute(
        cls,
        latent,
        video_vae,
        audio_vae,
        locked_frames,
        lock_video=True,
        width=0,
        height=0,
        previous_images=None,
        previous_audio=None,
        previous_latent=None,
    ):
        if not width or not height:
            video = latent["samples"][0]
            ratio = int(video_vae.spacial_compression_encode())
            height = video.shape[-2] * ratio
            width = video.shape[-1] * ratio
        return io.NodeOutput(
            _lock_context_prefix(
                latent,
                previous_images,
                previous_audio,
                previous_latent,
                video_vae,
                audio_vae,
                locked_frames,
                width,
                height,
                lock_video=lock_video,
            )
        )
