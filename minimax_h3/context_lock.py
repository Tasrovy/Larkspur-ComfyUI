import torch
import comfy.nested_tensor
import torchaudio
from comfy_extras.nodes_minimax_h3 import _resize as resize_h3_image, align_frame_count, video_latent_t

from ..core.schema import FPS


def _video_steps_for_frames(frame_count):
    if align_frame_count(frame_count) != frame_count:
        raise ValueError(f"{frame_count} 帧不能表示为完整的 MiniMax H3 视频 Latent 步")
    return video_latent_t(frame_count)


def _encode_context_audio(audio_vae, audio):
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    vae_sample_rate = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if sample_rate != vae_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, vae_sample_rate)
    return audio_vae.encode(waveform[:1].movedim(1, -1))


def _lock_context_prefix(
    latent,
    previous_images,
    previous_audio,
    previous_latent,
    video_vae,
    audio_vae,
    locked_frames,
    width,
    height,
    lock_video=True,
):
    video, audio = (stream.clone() for stream in latent["samples"].unbind())
    video_steps = _video_steps_for_frames(locked_frames)
    previous_video = None
    previous_audio_latent = None
    if previous_latent is not None:
        previous_video, previous_audio_latent = previous_latent["samples"].unbind()
    if lock_video:
        if previous_images is not None and previous_images.shape[0]:
            tail = previous_images[-locked_frames:, ..., :3]
            if tail.shape[1] != height or tail.shape[2] != width:
                tail = resize_h3_image(tail, width, height, "disabled")
            tail_latent = video_vae.encode(tail)
            if tail_latent.shape[2] != video_steps:
                raise ValueError(
                    f"{locked_frames} 帧段间画面编码得到 {tail_latent.shape[2]} 个 Latent 步，预期 {video_steps} 个"
                )
        elif previous_video is not None:
            if previous_video.shape[1] != video.shape[1]:
                raise ValueError("上一片段视频 Latent 通道数与当前模型不一致")
            if previous_video.shape[3:] != video.shape[3:]:
                raise ValueError("上一片段与当前片段分辨率不一致，无法直接传递 Latent")
            if previous_video.shape[2] < video_steps:
                raise ValueError("上一片段视频 Latent 短于要求的段间锁定窗口")
            tail_latent = previous_video[:, :, -video_steps:]
        else:
            raise ValueError("段间画面锁定缺少上一片段画面或 Latent")
    if video_steps >= video.shape[2]:
        raise ValueError("段间锁定窗口必须短于本次生成视频")
    video_mask = torch.ones_like(video)
    if lock_video:
        video[:, :, :video_steps] = tail_latent.to(device=video.device, dtype=video.dtype)
        video_mask[:, :, :video_steps] = 0

    audio_mask = torch.ones_like(audio)
    audio_steps = max(1, round((locked_frames / FPS) * 40))
    if previous_audio is not None:
        sample_rate = int(previous_audio["sample_rate"])
        audio_samples = max(1, round((locked_frames / FPS) * sample_rate))
        tail_audio = {**previous_audio, "waveform": previous_audio["waveform"][..., -audio_samples:]}
        audio_latent = _encode_context_audio(audio_vae, tail_audio)
    elif previous_audio_latent is not None:
        if previous_audio_latent.shape[-1] < audio_steps:
            raise ValueError("上一片段音频 Latent 短于要求的段间锁定窗口")
        audio_latent = previous_audio_latent[..., -audio_steps:]
    else:
        audio_latent = None
    if audio_latent is not None:
        audio_latent = audio_latent.to(device=audio.device, dtype=audio.dtype)
        audio_steps = min(audio_latent.shape[-1], audio.shape[-1] - 1)
        audio[..., :audio_steps] = audio_latent[..., :audio_steps]
        audio_mask[..., :audio_steps] = 0

    out = dict(latent)
    out["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
    return out
