import json

from comfy_api.latest import io
from comfy_execution.graph_utils import GraphBuilder

from ..core.schema import FPS, H3_CATEGORY, LARKSPUR_H3_JOB, LARKSPUR_H3_SECOND_PASS_BATCH
from ..core.utils import _video_size
from . import checkpoints
from .conditioning import segment_requires_previous_pixels


class LarkspurH3MultiSegmentGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3MultiSegmentGenerate",
            display_name="Larkspur H3 多段生成（Decoded Video）",
            category=H3_CATEGORY,
            description="消费 Larkspur 编译交付包，自动逐段生成、锁定上下文前缀、保存未裁剪缓存并拼接为完整视频。",
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Vae.Input("video_vae"),
                io.Vae.Input("audio_vae"),
                io.Sampler.Input("sampler"),
                LARKSPUR_H3_JOB.Input("h3_job"),
                io.Combo.Input(
                    "cache_mode",
                    display_name="分段缓存",
                    options=["复用已完成片段", "重新生成全部片段"],
                    default="复用已完成片段",
                ),
                io.Int.Input(
                    "cache_version",
                    display_name="缓存版本",
                    default=0,
                    min=0,
                    max=1000000,
                    tooltip="更换模型、CLIP、VAE 或采样器设置后递增此值，以免复用旧模型生成的片段。",
                ),
            ],
            outputs=[
                io.Video.Output(display_name="video"),
                LARKSPUR_H3_SECOND_PASS_BATCH.Output(display_name="second_pass_batch"),
            ],
            enable_expand=True,
        )

    @classmethod
    def execute(
        cls,
        model,
        clip,
        video_vae,
        audio_vae,
        sampler,
        h3_job,
        cache_mode="复用已完成片段",
        cache_version=0,
    ):
        total = len(h3_job.segments)
        cache_files = checkpoints.segment_cache_files(h3_job, model, sampler, cache_version)
        graph = GraphBuilder()
        parent_node_id = cls.hidden.unique_id if cls.hidden is not None else None

        def stage_node(class_type, node_id, **inputs):
            node = graph.node(class_type, id=node_id, **inputs)
            if parent_node_id is not None:
                node.set_override_display_id(parent_node_id)
            return node

        accumulated_images = None
        accumulated_audio = None
        previous_images = None
        previous_audio = None
        previous_latent = None
        second_pass_batch = None

        for index, seg in enumerate(h3_job.segments):
            stage = f"segment_{index + 1}_of_{total}"
            preview_files = json.dumps(cache_files[: index + 1])
            segment_duration = max(1 / FPS, seg.end_seconds - seg.start_seconds)
            has_cached_result = seg.cached_video is not None
            context_mode = seg.context_mode if not has_cached_result and index > 0 else "off"
            context_frames = seg.locked_frames if context_mode != "off" else 0
            generation_frames = seg.generation_frames if not has_cached_result else seg.visible_frames
            visible_frames = seg.visible_frames
            visible_duration = visible_frames / FPS
            checkpoint_latent = None
            conditioning = None

            if cache_mode == "复用已完成片段" and checkpoints._cache_path(cache_files[index]).is_file():
                checkpoint = stage_node(
                    "LarkspurH3SegmentCheckpointLoad",
                    f"{stage}_cache_load",
                    cache_file=cache_files[index],
                    preview_files=preview_files,
                )
                if checkpoints._latent_path(cache_files[index]).is_file():
                    checkpoint_latent = checkpoint.out(1)
            elif has_cached_result:
                width, height = _video_size(h3_job.megapixels, h3_job.aspect_ratio)
                prepared = stage_node(
                    "LarkspurH3SegmentResultPrepare",
                    f"{stage}_result_prepare",
                    video=seg.cached_video,
                    duration_seconds=segment_duration,
                    width=width,
                    height=height,
                )
                segment_video = stage_node(
                    "CreateVideo",
                    f"{stage}_segment_video",
                    images=prepared.out(0),
                    fps=float(FPS),
                    audio=prepared.out(1),
                )
                checkpoint = stage_node(
                    "LarkspurH3SegmentCheckpoint",
                    f"{stage}_checkpoint",
                    video=segment_video.out(0),
                    cache_file=cache_files[index],
                    preview_files=preview_files,
                )
            else:
                conditioning_inputs = {
                    "clip": clip,
                    "video_vae": video_vae,
                    "audio_vae": audio_vae,
                    "h3_job": h3_job,
                    "segment_index": index,
                }
                require_pixels = previous_images is not None and segment_requires_previous_pixels(h3_job, index)
                if previous_latent is not None and not require_pixels:
                    conditioning_inputs["previous_latent"] = previous_latent
                elif previous_images is not None:
                    conditioning_inputs["previous_images"] = previous_images
                    conditioning_inputs["previous_audio"] = previous_audio
                    if previous_latent is not None:
                        conditioning_inputs["previous_latent"] = previous_latent

                conditioning = stage_node("LarkspurH3SegmentConditioning", f"{stage}_conditioning", **conditioning_inputs)
                noise = stage_node("RandomNoise", f"{stage}_noise", noise_seed=(h3_job.seed + index) & 0xffffffffffffffff)
                guider = stage_node("BasicGuider", f"{stage}_guider", model=model, conditioning=conditioning.out(0))
                sigmas = stage_node(
                    "BasicScheduler",
                    f"{stage}_scheduler",
                    model=model,
                    scheduler=h3_job.scheduler,
                    steps=h3_job.steps,
                    denoise=h3_job.denoise,
                )
                sampled = stage_node(
                    "LarkspurH3SegmentSampler",
                    f"{stage}_sampling",
                    noise=noise.out(0),
                    guider=guider.out(0),
                    sampler=sampler,
                    sigmas=sigmas.out(0),
                    latent_image=conditioning.out(1),
                )
                decoded_images = stage_node("VAEDecode", f"{stage}_video_decode", samples=sampled.out(0), vae=video_vae).out(0)
                decoded_audio = stage_node("VAEDecodeAudio", f"{stage}_audio_decode", samples=sampled.out(0), vae=audio_vae).out(0)
                segment_video = stage_node(
                    "CreateVideo",
                    f"{stage}_segment_video",
                    images=decoded_images,
                    fps=float(FPS),
                    audio=decoded_audio,
                )
                checkpoint = stage_node(
                    "LarkspurH3SegmentCheckpoint",
                    f"{stage}_checkpoint",
                    video=segment_video.out(0),
                    latent=sampled.out(0),
                    cache_file=cache_files[index],
                    preview_files=preview_files,
                )
                checkpoint_latent = sampled.out(0)

            entry_inputs = {
                "video": checkpoint.out(0),
                "segment_index": index,
                "start_time": seg.start_seconds,
                "end_time": seg.end_seconds,
                "context_frames": context_frames,
                "generation_frames": generation_frames,
                "visible_frames": visible_frames,
                "visible_duration": visible_duration,
                "cache_file": cache_files[index],
                "context_mode": context_mode,
            }
            if conditioning is not None:
                entry_inputs["conditioning"] = conditioning.out(0)
            elif not has_cached_result:
                entry_inputs.update(h3_job=h3_job, clip=clip, video_vae=video_vae, audio_vae=audio_vae)
            if checkpoint_latent is not None:
                entry_inputs["latent"] = checkpoint_latent

            entry = stage_node("LarkspurH3SecondPassEntryPack", f"{stage}_second_pass_entry", **entry_inputs)
            batch_inputs = {"entry": entry.out(0)}
            if second_pass_batch is not None:
                batch_inputs["batch"] = second_pass_batch
            second_pass_batch = stage_node("LarkspurH3SecondPassBatchAppend", f"{stage}_second_pass_batch", **batch_inputs).out(0)

            components = stage_node("GetVideoComponents", f"{stage}_components", video=checkpoint.out(0))
            images = components.out(0)
            audio = components.out(1)
            if not has_cached_result:
                trimmed = stage_node(
                    "LarkspurH3SegmentTrim",
                    f"{stage}_trim",
                    images=images,
                    audio=audio,
                    context_frames=context_frames,
                    duration_seconds=visible_duration,
                    generated_frames=generation_frames,
                    visible_frames=visible_frames,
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

        final_video = stage_node(
            "CreateVideo",
            f"segment_{total}_of_{total}_final_video",
            images=accumulated_images,
            fps=float(FPS),
            audio=accumulated_audio,
        )
        return io.NodeOutput(final_video.out(0), second_pass_batch, expand=graph.finalize())
