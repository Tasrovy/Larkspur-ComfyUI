import json

import torch
import comfy.samplers
import folder_paths
from comfy_api.latest import io
from comfy_execution.graph_utils import GraphBuilder

from ..core.schema import (
    ASPECT_RATIOS,
    FPS,
    H3_CATEGORY,
    LARKSPUR_H3_SECOND_PASS_BATCH,
    SecondPassBatchData,
)
from ..core.utils import _video_size
from . import checkpoints
from .conditioning import segment_requires_previous_pixels
from .ops import SECOND_PASS_CROP_MODES, SECOND_PASS_UPSCALE_METHODS


def _latent_upscaler_models():
    try:
        models = folder_paths.get_filename_list("latent_upscale_models")
    except KeyError:
        models = []
    return models or ["请先安装 Minimax H3 Latent Upscaler 3D 并放入模型"]


def _second_pass_conditioning(graph, entry, previous_entry, stage, parent_node_id):
    if entry.conditioning is not None:
        return entry.conditioning
    source = entry.conditioning_source

    def node(class_type, suffix, **inputs):
        result = graph.node(class_type, id=f"{stage}_{suffix}", **inputs)
        if parent_node_id is not None:
            result.set_override_display_id(parent_node_id)
        return result

    inputs = {
        "h3_job": source.generation_job,
        "segment_index": entry.segment_index,
        "clip": source.clip,
        "video_vae": source.video_vae,
        "audio_vae": source.audio_vae,
    }
    if entry.context_frames and previous_entry is not None:
        require_pixels = previous_entry.latent is None or segment_requires_previous_pixels(
            source.generation_job, entry.segment_index
        )
        if previous_entry.latent is not None and not require_pixels:
            inputs["previous_latent"] = previous_entry.latent
        else:
            components = node("GetVideoComponents", "context_components", video=previous_entry.video)
            trimmed = node(
                "LarkspurH3SegmentTrim",
                "context_trim",
                images=components.out(0),
                audio=components.out(1),
                context_frames=previous_entry.context_frames,
                duration_seconds=previous_entry.visible_duration,
                generated_frames=previous_entry.generation_frames,
                visible_frames=previous_entry.visible_frames,
            )
            inputs.update(previous_images=trimmed.out(0), previous_audio=trimmed.out(1))
            if previous_entry.latent is not None:
                inputs["previous_latent"] = previous_entry.latent
    return node("LarkspurH3SegmentConditioning", "conditioning", **inputs).out(0)


class LarkspurH3SecondPassBatchParser(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SecondPassBatchParser",
            display_name="Larkspur H3 二采任务解析（Second Pass Batch Parser）",
            category=H3_CATEGORY,
            description="将多段生成节点的二采任务包拆成逐片段列表，供外部放大、重编码或采样节点使用。",
            inputs=[LARKSPUR_H3_SECOND_PASS_BATCH.Input("second_pass_batch")],
            outputs=[
                io.Latent.Output(display_name="first_pass_latent", is_output_list=True),
                io.Conditioning.Output(display_name="conditioning", is_output_list=True),
                io.Video.Output(display_name="source_video", is_output_list=True),
                io.Int.Output(display_name="segment_index", is_output_list=True),
                io.Int.Output(display_name="context_frames", is_output_list=True),
                io.Int.Output(display_name="generation_frames", is_output_list=True),
                io.Float.Output(display_name="visible_duration", is_output_list=True),
                io.String.Output(display_name="cache_file", is_output_list=True),
                io.Float.Output(display_name="start_time", is_output_list=True),
                io.Float.Output(display_name="end_time", is_output_list=True),
                io.Int.Output(display_name="visible_frames", is_output_list=True),
            ],
            enable_expand=True,
        )

    @classmethod
    def execute(cls, second_pass_batch):
        if not isinstance(second_pass_batch, SecondPassBatchData):
            raise TypeError("二采任务解析需要 Larkspur H3 二采任务包")
        entries = tuple(
            entry
            for entry in second_pass_batch.entries
            if entry.latent is not None and (entry.conditioning is not None or entry.conditioning_source is not None)
        )
        if not entries:
            raise ValueError("二采任务包中没有可采样片段；直接导入的已有结果不包含 Latent 和 Conditioning")
        if any(entry.conditioning is None for entry in entries):
            graph = GraphBuilder()
            parent_node_id = cls.hidden.unique_id if cls.hidden is not None else None
            batch = None
            for position, entry in enumerate(second_pass_batch.entries):
                if entry.latent is None or (entry.conditioning is None and entry.conditioning_source is None):
                    continue
                packed = entry
                if entry.conditioning is None:
                    stage = f"segment_{position + 1}_of_{len(second_pass_batch.entries)}"
                    conditioning = _second_pass_conditioning(
                        graph,
                        entry,
                        second_pass_batch.entries[position - 1] if position else None,
                        stage,
                        parent_node_id,
                    )
                    packed = graph.node(
                        "LarkspurH3SecondPassEntryPack",
                        id=f"{stage}_entry",
                        video=entry.video,
                        segment_index=entry.segment_index,
                        start_time=entry.start_time,
                        end_time=entry.end_time,
                        context_frames=entry.context_frames,
                        generation_frames=entry.generation_frames,
                        visible_frames=entry.visible_frames,
                        visible_duration=entry.visible_duration,
                        cache_file=entry.cache_file,
                        context_mode=entry.context_mode,
                        latent=entry.latent,
                        conditioning=conditioning,
                    ).out(0)
                inputs = {"entry": packed}
                if batch is not None:
                    inputs["batch"] = batch
                batch = graph.node("LarkspurH3SecondPassBatchAppend", **inputs).out(0)
            parsed = graph.node("LarkspurH3SecondPassBatchParser", second_pass_batch=batch)
            return io.NodeOutput(*(parsed.out(index) for index in range(11)), expand=graph.finalize())
        return io.NodeOutput(
            [entry.latent for entry in entries],
            [entry.conditioning for entry in entries],
            [entry.video for entry in entries],
            [entry.segment_index + 1 for entry in entries],
            [entry.context_frames for entry in entries],
            [entry.generation_frames for entry in entries],
            [entry.visible_duration for entry in entries],
            [entry.cache_file for entry in entries],
            [entry.start_time for entry in entries],
            [entry.end_time for entry in entries],
            [entry.visible_frames for entry in entries],
        )


class LarkspurH3SecondPassUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SecondPassUpscale",
            display_name="Larkspur H3 单段二次采样放大（Second Pass Upscale）",
            category=H3_CATEGORY,
            description="将第一次采样的画面潜变量解码放大并重新编码，保留原音频潜变量，再以较低降噪强度进行第二次采样。",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("conditioning"),
                io.Latent.Input("first_pass_latent"),
                io.Vae.Input("video_vae"),
                io.Vae.Input("audio_vae"),
                io.Sampler.Input("sampler", optional=True),
                io.Float.Input("megapixels", display_name="二采百万像素", default=1.0, min=0.01, max=16.0, step=0.01),
                io.Combo.Input("aspect_ratio", display_name="二采宽高比", options=list(ASPECT_RATIOS), default="16:9"),
                io.Combo.Input(
                    "upscale_method",
                    display_name="画面放大算法",
                    options=list(SECOND_PASS_UPSCALE_METHODS),
                    default="Lanczos（高质量）",
                ),
                io.Combo.Input(
                    "crop_mode",
                    display_name="宽高比处理",
                    options=list(SECOND_PASS_CROP_MODES),
                    default="拉伸到目标比例",
                ),
                io.Combo.Input("sampler_name", display_name="二采采样器", options=comfy.samplers.SAMPLER_NAMES, default="euler"),
                io.Int.Input("seed", display_name="二采噪声种子", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Combo.Input("scheduler", display_name="二采调度器", options=comfy.samplers.SCHEDULER_NAMES, default="beta"),
                io.Int.Input("steps", display_name="二采采样步数", default=4, min=1, max=10000),
                io.Float.Input("denoise", display_name="二采降噪强度", default=0.2, min=0.0, max=1.0, step=0.01),
            ],
            outputs=[io.Video.Output(display_name="video")],
            enable_expand=True,
        )

    @classmethod
    def execute(
        cls,
        model,
        conditioning,
        first_pass_latent,
        video_vae,
        audio_vae,
        sampler=None,
        megapixels=1.0,
        aspect_ratio="16:9",
        upscale_method="Lanczos（高质量）",
        crop_mode="拉伸到目标比例",
        sampler_name="euler",
        seed=0,
        scheduler="beta",
        steps=4,
        denoise=0.2,
    ):
        graph = GraphBuilder()
        parent_node_id = cls.hidden.unique_id if cls.hidden is not None else None

        def stage_node(class_type, node_id, **inputs):
            node = graph.node(class_type, id=node_id, **inputs)
            if parent_node_id is not None:
                node.set_override_display_id(parent_node_id)
            return node

        separated = stage_node("LTXVSeparateAVLatent", "second_pass_separate", av_latent=first_pass_latent)
        decoded = stage_node("VAEDecode", "second_pass_decode_source", samples=separated.out(0), vae=video_vae)
        resized = stage_node(
            "LarkspurH3SecondPassResize",
            "second_pass_resize",
            images=decoded.out(0),
            megapixels=megapixels,
            aspect_ratio=aspect_ratio,
            upscale_method=upscale_method,
            crop_mode=crop_mode,
        )
        video_latent = stage_node("VAEEncode", "second_pass_encode_video", pixels=resized.out(0), vae=video_vae)
        av_latent = stage_node("LTXVConcatAVLatent", "second_pass_concat", video_latent=video_latent.out(0), audio_latent=separated.out(1))
        noise = stage_node("RandomNoise", "second_pass_noise", noise_seed=seed)
        guider = stage_node("BasicGuider", "second_pass_guider", model=model, conditioning=conditioning)
        sigmas = stage_node("BasicScheduler", "second_pass_scheduler", model=model, scheduler=scheduler, steps=steps, denoise=denoise)
        if sampler is None:
            sampler = stage_node("KSamplerSelect", "second_pass_sampler", sampler_name=sampler_name).out(0)
        sampled = stage_node(
            "SamplerCustomAdvanced",
            "second_pass_sampling",
            noise=noise.out(0),
            guider=guider.out(0),
            sampler=sampler,
            sigmas=sigmas.out(0),
            latent_image=av_latent.out(0),
        )
        images = stage_node("VAEDecode", "second_pass_decode_video", samples=sampled.out(0), vae=video_vae)
        audio = stage_node("VAEDecodeAudio", "second_pass_decode_audio", samples=sampled.out(0), vae=audio_vae)
        video = stage_node("CreateVideo", "second_pass_video", images=images.out(0), fps=float(FPS), audio=audio.out(0))
        return io.NodeOutput(video.out(0), expand=graph.finalize())


class LarkspurH3MultiSegmentSecondPass(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3MultiSegmentSecondPass",
            display_name="Larkspur H3 多段二次采样（Decoded Video）",
            category=H3_CATEGORY,
            description="接收一采节点输出的二采任务包，逐段放大、低降噪二采、保存未裁剪片段并拼接。",
            inputs=[
                io.Model.Input("model"),
                io.Vae.Input("video_vae"),
                io.Vae.Input("audio_vae"),
                io.Sampler.Input("sampler"),
                LARKSPUR_H3_SECOND_PASS_BATCH.Input("second_pass_batch"),
                io.Float.Input("megapixels", display_name="二采百万像素", default=1.0, min=0.01, max=16.0, step=0.01),
                io.Combo.Input("aspect_ratio", display_name="二采宽高比", options=list(ASPECT_RATIOS), default="16:9"),
                io.Combo.Input(
                    "upscale_method",
                    display_name="画面放大算法",
                    options=list(SECOND_PASS_UPSCALE_METHODS),
                    default="Lanczos（高质量）",
                ),
                io.Combo.Input(
                    "crop_mode",
                    display_name="宽高比处理",
                    options=list(SECOND_PASS_CROP_MODES),
                    default="拉伸到目标比例",
                ),
                io.Int.Input("seed", display_name="二采噪声种子", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Combo.Input("scheduler", display_name="二采调度器", options=comfy.samplers.SCHEDULER_NAMES, default="beta"),
                io.Int.Input("steps", display_name="二采采样步数", default=4, min=1, max=10000),
                io.Float.Input("denoise", display_name="二采降噪强度", default=0.2, min=0.0, max=1.0, step=0.01),
                io.Combo.Input(
                    "cache_mode",
                    display_name="二采分段缓存",
                    options=["复用已完成片段", "重新生成全部片段"],
                    default="复用已完成片段",
                ),
                io.Int.Input("cache_version", display_name="二采缓存版本", default=0, min=0, max=1000000),
            ],
            outputs=[io.Video.Output(display_name="video")],
            enable_expand=True,
        )

    @classmethod
    def execute(
        cls,
        model,
        video_vae,
        audio_vae,
        sampler,
        second_pass_batch,
        megapixels=1.0,
        aspect_ratio="16:9",
        upscale_method="Lanczos（高质量）",
        crop_mode="拉伸到目标比例",
        seed=0,
        scheduler="beta",
        steps=4,
        denoise=0.2,
        cache_mode="复用已完成片段",
        cache_version=0,
        _latent_upscale=None,
        _sigmas=None,
        _parent_node_id=None,
    ):
        if not isinstance(second_pass_batch, SecondPassBatchData) or not second_pass_batch.entries:
            raise ValueError("二采任务包为空")
        settings = {
            "megapixels": megapixels,
            "aspect_ratio": aspect_ratio,
            "upscale_method": upscale_method,
            "crop_mode": crop_mode,
            "seed": seed,
            "scheduler": scheduler,
            "steps": steps,
            "denoise": denoise,
        }
        if _latent_upscale is not None:
            settings["latent_upscale"] = _latent_upscale
        if _sigmas is not None:
            settings["sigmas"] = _sigmas.detach().to(device="cpu", dtype=torch.float32).tolist()
        cache_files = checkpoints.second_pass_cache_files(second_pass_batch, model, sampler, settings, cache_version)
        width, height = _video_size(megapixels, aspect_ratio) if _latent_upscale is None else (0, 0)
        graph = GraphBuilder()
        parent_node_id = (
            _parent_node_id
            if _parent_node_id is not None
            else (cls.hidden.unique_id if cls.hidden is not None else None)
        )

        def stage_node(class_type, node_id, **inputs):
            node = graph.node(class_type, id=node_id, **inputs)
            if parent_node_id is not None:
                node.set_override_display_id(parent_node_id)
            return node

        def upscale_latent(latent, node_id):
            return stage_node(
                "MinimaxH3LatentUpscaler3D",
                node_id,
                latent=latent,
                model_name=_latent_upscale["model_name"],
                mode="megapixels",
                **{"mode.megapixels": megapixels},
                align=_latent_upscale["align"],
                enable_chunking=_latent_upscale["enable_chunking"],
                device=_latent_upscale["device"],
                precision=_latent_upscale["precision"],
            ).out(0)

        accumulated_images = None
        accumulated_audio = None
        previous_images = None
        previous_audio = None
        previous_latent = None
        total = len(second_pass_batch.entries)

        for position, entry in enumerate(second_pass_batch.entries):
            stage = f"segment_{position + 1}_of_{total}"
            preview_files = json.dumps(cache_files[: position + 1])
            checkpoint_latent = None

            if cache_mode == "复用已完成片段" and checkpoints._cache_path(cache_files[position]).is_file():
                checkpoint = stage_node(
                    "LarkspurH3SegmentCheckpointLoad",
                    f"{stage}_cache_load",
                    cache_file=cache_files[position],
                    preview_files=preview_files,
                )
                if checkpoints._latent_path(cache_files[position]).is_file():
                    checkpoint_latent = checkpoint.out(1)
            elif entry.latent is None or (entry.conditioning is None and entry.conditioning_source is None):
                source = stage_node("GetVideoComponents", f"{stage}_source_components", video=entry.video)
                if _latent_upscale is None:
                    resized_images = stage_node(
                        "LarkspurH3SecondPassResize",
                        f"{stage}_resize",
                        images=source.out(0),
                        megapixels=megapixels,
                        aspect_ratio=aspect_ratio,
                        upscale_method=upscale_method,
                        crop_mode=crop_mode,
                    ).out(0)
                else:
                    source_latent = stage_node("VAEEncode", f"{stage}_encode", pixels=source.out(0), vae=video_vae)
                    upscaled = upscale_latent(source_latent.out(0), f"{stage}_resize")
                    resized_images = stage_node("VAEDecode", f"{stage}_video_decode", samples=upscaled, vae=video_vae).out(0)
                segment_video = stage_node(
                    "CreateVideo", f"{stage}_segment_video", images=resized_images, fps=float(FPS), audio=source.out(1)
                )
                checkpoint = stage_node(
                    "LarkspurH3SegmentCheckpoint",
                    f"{stage}_checkpoint",
                    video=segment_video.out(0),
                    cache_file=cache_files[position],
                    preview_files=preview_files,
                )
            else:
                conditioning = _second_pass_conditioning(
                    graph,
                    entry,
                    second_pass_batch.entries[position - 1] if position else None,
                    stage,
                    parent_node_id,
                )
                separated = stage_node("LTXVSeparateAVLatent", f"{stage}_separate", av_latent=entry.latent)
                if _latent_upscale is None:
                    decoded = stage_node("VAEDecode", f"{stage}_source_decode", samples=separated.out(0), vae=video_vae)
                    resized = stage_node(
                        "LarkspurH3SecondPassResize",
                        f"{stage}_resize",
                        images=decoded.out(0),
                        megapixels=megapixels,
                        aspect_ratio=aspect_ratio,
                        upscale_method=upscale_method,
                        crop_mode=crop_mode,
                    )
                    video_latent = stage_node("VAEEncode", f"{stage}_encode", pixels=resized.out(0), vae=video_vae).out(0)
                else:
                    video_latent = upscale_latent(separated.out(0), f"{stage}_resize")
                av_latent = stage_node("LTXVConcatAVLatent", f"{stage}_concat", video_latent=video_latent, audio_latent=separated.out(1))
                latent = av_latent.out(0)
                if entry.context_frames and (previous_latent is not None or previous_audio is not None):
                    lock_inputs = {
                        "latent": latent,
                        "video_vae": video_vae,
                        "audio_vae": audio_vae,
                        "locked_frames": entry.context_frames,
                        "width": width,
                        "height": height,
                        "lock_video": entry.context_mode == "full",
                    }
                    if previous_latent is not None:
                        lock_inputs["previous_latent"] = previous_latent
                    else:
                        lock_inputs["previous_images"] = previous_images
                        lock_inputs["previous_audio"] = previous_audio
                    latent = stage_node("LarkspurH3SecondPassLock", f"{stage}_lock", **lock_inputs).out(0)
                noise = stage_node("RandomNoise", f"{stage}_noise", noise_seed=(seed + entry.segment_index) & 0xffffffffffffffff)
                guider = stage_node("BasicGuider", f"{stage}_guider", model=model, conditioning=conditioning)
                sigmas = (
                    _sigmas
                    if _sigmas is not None
                    else stage_node("BasicScheduler", f"{stage}_scheduler", model=model, scheduler=scheduler, steps=steps, denoise=denoise).out(0)
                )
                sampled = stage_node(
                    "LarkspurH3SegmentSampler",
                    f"{stage}_sampling",
                    noise=noise.out(0),
                    guider=guider.out(0),
                    sampler=sampler,
                    sigmas=sigmas,
                    latent_image=latent,
                )
                decoded_images = stage_node("VAEDecode", f"{stage}_video_decode", samples=sampled.out(0), vae=video_vae).out(0)
                decoded_audio = stage_node("VAEDecodeAudio", f"{stage}_audio_decode", samples=sampled.out(0), vae=audio_vae).out(0)
                segment_video = stage_node(
                    "CreateVideo", f"{stage}_segment_video", images=decoded_images, fps=float(FPS), audio=decoded_audio
                )
                checkpoint = stage_node(
                    "LarkspurH3SegmentCheckpoint",
                    f"{stage}_checkpoint",
                    video=segment_video.out(0),
                    latent=sampled.out(0),
                    cache_file=cache_files[position],
                    preview_files=preview_files,
                )
                checkpoint_latent = sampled.out(0)

            components = stage_node("GetVideoComponents", f"{stage}_components", video=checkpoint.out(0))
            images = components.out(0)
            audio = components.out(1)
            trimmed = stage_node(
                "LarkspurH3SegmentTrim",
                f"{stage}_trim",
                images=images,
                audio=audio,
                context_frames=entry.context_frames,
                duration_seconds=entry.visible_duration,
                generated_frames=entry.generation_frames,
                visible_frames=entry.visible_frames,
            )
            images = trimmed.out(0)
            audio = trimmed.out(1)
            previous_images = images
            previous_audio = audio
            previous_latent = checkpoint_latent
            if accumulated_images is None:
                accumulated_images = images
                accumulated_audio = audio
            else:
                joined = stage_node(
                    "LarkspurH3SegmentJoin",
                    f"{stage}_join",
                    previous_images=accumulated_images,
                    previous_audio=accumulated_audio,
                    current_images=images,
                    current_audio=audio,
                )
                accumulated_images = joined.out(0)
                accumulated_audio = joined.out(1)

        video = stage_node(
            "CreateVideo",
            f"segment_{total}_of_{total}_final_video",
            images=accumulated_images,
            fps=float(FPS),
            audio=accumulated_audio,
        )
        return io.NodeOutput(video.out(0), expand=graph.finalize())


class LarkspurH3MultiSegmentLatentSecondPass(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3MultiSegmentLatentSecondPass",
            display_name="Larkspur H3 多段 Latent 模型二采（Decoded Video）",
            category=H3_CATEGORY,
            description="使用 Minimax H3 3D Latent 放大模型逐段升分辨率、二采、缓存，并按任务包自动裁剪和拼接。",
            inputs=[
                io.Model.Input("model"),
                io.Vae.Input("video_vae"),
                io.Vae.Input("audio_vae"),
                io.Sampler.Input("sampler"),
                LARKSPUR_H3_SECOND_PASS_BATCH.Input("second_pass_batch"),
                io.Combo.Input("upscaler_model", display_name="Latent 放大模型", options=_latent_upscaler_models()),
                io.Float.Input("megapixels", display_name="目标百万像素", default=1.0, min=0.1, max=8.0, step=0.1),
                io.Int.Input("align", display_name="尺寸对齐", default=32, min=1, max=512),
                io.Boolean.Input("enable_chunking", display_name="时间分块", default=True),
                io.Combo.Input("device", display_name="放大设备", options=["cuda", "rocm", "cpu"], default="cuda"),
                io.Combo.Input("precision", display_name="放大精度", options=["fp32", "fp16", "bf16"], default="bf16"),
                io.Sigmas.Input("sigmas", display_name="二采 Sigmas", optional=True),
                io.Int.Input("seed", display_name="二采噪声种子", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Combo.Input("scheduler", display_name="未连接 Sigmas 时的调度器", options=comfy.samplers.SCHEDULER_NAMES, default="beta"),
                io.Int.Input("steps", display_name="未连接 Sigmas 时的步数", default=4, min=1, max=10000),
                io.Float.Input("denoise", display_name="未连接 Sigmas 时的降噪强度", default=0.2, min=0.0, max=1.0, step=0.01),
                io.Combo.Input(
                    "cache_mode",
                    display_name="二采分段缓存",
                    options=["复用已完成片段", "重新生成全部片段"],
                    default="复用已完成片段",
                ),
                io.Int.Input("cache_version", display_name="二采缓存版本", default=0, min=0, max=1000000),
            ],
            outputs=[io.Video.Output(display_name="video")],
            enable_expand=True,
        )

    @classmethod
    def execute(
        cls,
        model,
        video_vae,
        audio_vae,
        sampler,
        second_pass_batch,
        upscaler_model,
        megapixels=1.0,
        align=32,
        enable_chunking=True,
        device="cuda",
        precision="bf16",
        sigmas=None,
        seed=0,
        scheduler="beta",
        steps=4,
        denoise=0.2,
        cache_mode="复用已完成片段",
        cache_version=0,
    ):
        if upscaler_model.startswith("请先安装"):
            raise ValueError(upscaler_model)
        latent_upscale = {
            "model_name": upscaler_model,
            "align": align,
            "enable_chunking": enable_chunking,
            "device": device,
            "precision": precision,
        }
        parent_node_id = cls.hidden.unique_id if cls.hidden is not None else None
        return LarkspurH3MultiSegmentSecondPass.execute(
            model,
            video_vae,
            audio_vae,
            sampler,
            second_pass_batch,
            megapixels=megapixels,
            seed=seed,
            scheduler=scheduler,
            steps=steps,
            denoise=denoise,
            cache_mode=cache_mode,
            cache_version=cache_version,
            _latent_upscale=latent_upscale,
            _sigmas=sigmas,
            _parent_node_id=parent_node_id,
        )
