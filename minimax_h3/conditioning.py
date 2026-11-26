import torch
import torchaudio
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo as NativeRef2VA

from ..core.schema import FPS, INTERNAL_CATEGORY, LARKSPUR_H3_JOB
from ..core.utils import _match_reference_video, _video_size
from .context_lock import _lock_context_prefix


def _fit_reference_video_frames(frames, target_frames, locked_frames=0, previous_images=None):
    frames = frames[..., :3]
    current_needed = max(1, target_frames - max(0, locked_frames))
    positions = torch.linspace(0, frames.shape[0] - 1, current_needed, device=frames.device).round().long()
    fitted = frames.index_select(0, positions)

    if locked_frames > 0:
        if previous_images is not None and previous_images.shape[0] > 0:
            prev = previous_images[..., :3]
            if prev.shape[1:] != fitted.shape[1:]:
                prev = _match_reference_video(prev, fitted.shape[2], fitted.shape[1])
            if prev.shape[0] >= locked_frames:
                prefix = prev[-locked_frames:]
            else:
                prefix = torch.cat((prev[:1].repeat(locked_frames - prev.shape[0], 1, 1, 1), prev), dim=0)
        else:
            prefix = fitted[:1].repeat(locked_frames, 1, 1, 1)
        fitted = torch.cat((prefix.to(device=fitted.device, dtype=fitted.dtype), fitted), dim=0)

    if fitted.shape[0] < target_frames:
        fitted = torch.cat((fitted, fitted[-1:].repeat(target_frames - fitted.shape[0], 1, 1, 1)), dim=0)
    return fitted[:target_frames]


def _fit_reference_audio(audio, target_frames, locked_frames=0, previous_audio=None):
    if audio is None or audio.get("waveform") is None:
        return None
    sample_rate = int(audio["sample_rate"])
    total_samples = max(1, round((target_frames / FPS) * sample_rate))
    locked_samples = round((locked_frames / FPS) * sample_rate) if locked_frames > 0 else 0
    current_samples = max(1, total_samples - locked_samples)

    waveform = audio["waveform"][:1]
    shape = waveform.shape
    current_wave = torch.nn.functional.interpolate(
        waveform.reshape(-1, 1, shape[-1]),
        size=current_samples,
        mode="linear",
        align_corners=False,
    ).reshape(*shape[:-1], current_samples)

    if locked_samples > 0:
        if previous_audio is not None and previous_audio.get("waveform") is not None:
            prev_wave = previous_audio["waveform"][:1].to(device=current_wave.device, dtype=current_wave.dtype)
            prev_rate = int(previous_audio["sample_rate"])
            if prev_rate != sample_rate:
                prev_wave = torchaudio.functional.resample(prev_wave, prev_rate, sample_rate)
            if prev_wave.shape[1] != current_wave.shape[1]:
                if prev_wave.shape[1] == 1:
                    prev_wave = prev_wave.repeat(1, current_wave.shape[1], 1)
                else:
                    prev_wave = prev_wave[:, : current_wave.shape[1]]
            prefix = prev_wave[..., -locked_samples:]
            if prefix.shape[-1] < locked_samples:
                prefix = torch.nn.functional.pad(prefix, (locked_samples - prefix.shape[-1], 0))
        else:
            prefix = torch.zeros((1, current_wave.shape[1], locked_samples), device=current_wave.device, dtype=current_wave.dtype)
        current_wave = torch.cat((prefix, current_wave), dim=-1)

    if current_wave.shape[-1] < total_samples:
        current_wave = torch.nn.functional.pad(current_wave, (0, total_samples - current_wave.shape[-1]))
    return {**audio, "waveform": current_wave[..., :total_samples]}


def segment_requires_previous_pixels(h3_job, segment_index):
    if segment_index <= 0 or segment_index >= len(h3_job.segments):
        return False
    seg = h3_job.segments[segment_index]
    if seg.locked_frames <= 0 or seg.context_mode == "off":
        return False
    return any(ref.slot_type == "video" and ref.video is not None for ref in seg.references)


class LarkspurH3SegmentConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurH3SegmentConditioning",
            display_name="Larkspur H3 分段条件（内部）",
            category=INTERNAL_CATEGORY,
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("video_vae"),
                io.Vae.Input("audio_vae"),
                LARKSPUR_H3_JOB.Input("h3_job"),
                io.Int.Input("segment_index"),
                io.Image.Input("previous_images", optional=True),
                io.Audio.Input("previous_audio", optional=True),
                io.Latent.Input("previous_latent", optional=True),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(),
                io.Int.Output(display_name="context_frames"),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        video_vae,
        audio_vae,
        h3_job,
        segment_index,
        previous_images=None,
        previous_audio=None,
        previous_latent=None,
    ):
        if segment_index < 0 or segment_index >= len(h3_job.segments):
            raise ValueError(f"分段编号超出范围：{segment_index}")
        seg = h3_job.segments[segment_index]
        width, height = _video_size(h3_job.megapixels, h3_job.aspect_ratio)
        length = seg.generation_frames
        locked_frames = seg.locked_frames if segment_index > 0 and seg.context_mode != "off" else 0

        ref_images = {}
        ref_videos = {}
        ref_video_audios = {}
        ref_audios = {}

        img_idx = 0
        vid_idx = 0
        aud_idx = 0
        for ref in seg.references:
            if ref.slot_type in ("image", "first_frame", "last_frame") and ref.image is not None:
                ref_images[f"ref_image_{img_idx}"] = ref.image
                img_idx += 1
            elif ref.slot_type == "video" and ref.video is not None:
                if vid_idx >= 3:
                    raise ValueError("MiniMax H3 单个生成片段最多支持 3 段语义参考视频")
                frames = _fit_reference_video_frames(
                    ref.video.frames,
                    length,
                    locked_frames=locked_frames if seg.context_mode == "full" else 0,
                    previous_images=previous_images,
                )
                if ref.resize_to_target:
                    frames = _match_reference_video(frames, width, height)
                ref_videos[f"ref_video_{vid_idx}"] = frames
                if ref.video.audio is not None:
                    ref_video_audios[f"ref_video_audio_{vid_idx}"] = _fit_reference_audio(
                        ref.video.audio,
                        length,
                        locked_frames=locked_frames,
                        previous_audio=previous_audio,
                    )
                vid_idx += 1
            elif ref.slot_type == "audio" and ref.audio is not None:
                if aud_idx >= 3:
                    raise ValueError("MiniMax H3 单个生成片段最多支持 3 段独立参考音频")
                ref_audios[f"ref_audio_{aud_idx}"] = _fit_reference_audio(
                    ref.audio,
                    length,
                    locked_frames=locked_frames,
                    previous_audio=previous_audio,
                )
                aud_idx += 1

        if previous_latent is not None and not ref_videos:
            previous_images = None
            previous_audio = None

        native = NativeRef2VA.execute(
            clip=clip,
            vae=video_vae,
            audio_vae=audio_vae,
            prompt=seg.prompt,
            width=width,
            height=height,
            length=length,
            ref_image_size=h3_job.ref_image_size,
            ref_images=ref_images,
            ref_videos=ref_videos,
            ref_video_audios=ref_video_audios,
            ref_audios=ref_audios,
        )
        positive, latent = native[0], native[1]

        if locked_frames > 0:
            latent = _lock_context_prefix(
                latent,
                previous_images,
                previous_audio,
                previous_latent,
                video_vae,
                audio_vae,
                locked_frames,
                width,
                height,
                lock_video=seg.context_mode == "full",
            )
        return io.NodeOutput(positive, latent, locked_frames)
