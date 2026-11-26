import json

from PIL import ImageDraw, ImageFont
import torchvision.transforms.functional as TF
from comfy_api.latest import io

from ..core.schema import (
    BRIDGE_CATEGORY,
    FPS,
    H3_CATEGORY,
    LARKSPUR_H3_JOB,
    LARKSPUR_JOB,
    LarkspurH3JobData,
    LarkspurJobData,
)
from ..core.utils import _time
from .loader import load_larkspur_job_from_file, parse_larkspur_job_json


def _draw_picture_label(tensor_image, label_text):
    pil_img = TF.to_pil_image(tensor_image.squeeze(0).permute(2, 0, 1).cpu().clamp(0, 1))
    draw = ImageDraw.Draw(pil_img)
    font_size = max(18, int(pil_img.height * 0.04))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((12, 12), label_text, font=font)
    draw.rectangle((bbox[0] - 6, bbox[1] - 6, bbox[2] + 6, bbox[3] + 6), fill=(0, 0, 0, 210), outline=(127, 141, 255), width=2)
    draw.text((12, 12), label_text, fill=(255, 255, 255), font=font)
    return TF.to_tensor(pil_img).permute(1, 2, 0).unsqueeze(0)


def _format_job_summary(job):
    lines = [
        f"Project: {job.project_name} ({job.project_id})",
        f"Target: {job.target_name} [{job.target_id}] | Mode: {job.mode}",
        f"Video: {job.width}x{job.height} @ {job.fps}fps ({job.aspect_ratio}) | {len(job.segments)} segment(s) | {_time(job.total_duration_seconds)}s ({job.total_visible_frames} frames)",
        f"Hash: {job.source_hash[:16]}",
    ]
    for seg in job.segments:
        lines.append(
            f"  - Seg {seg.segment_index + 1}: {_time(seg.start_seconds)}-{_time(seg.end_seconds)}s | "
            f"visible={seg.visible_frames}f locked={seg.locked_frames}f ({seg.context_mode}) gen={seg.generation_frames}f | "
            f"refs={len(seg.references)}"
        )
    return "\n".join(lines)


class LarkspurJobLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurJobLoader",
            display_name="Larkspur 编译任务加载器（Job Loader）",
            category=BRIDGE_CATEGORY,
            description="加载 Larkspur 导出的 .larkjob.json 交付包（支持文件路径或直接粘贴 JSON）并解析参考媒体。",
            inputs=[
                io.String.Input(
                    "job_file_path",
                    display_name="交付包文件路径 (.larkjob.json)",
                    default="",
                    placeholder="绝对路径或 ComfyUI input 目录下的相对路径",
                    optional=True,
                ),
                io.String.Input(
                    "job_json",
                    display_name="内联 JSON（可选，优先于文件路径）",
                    default="",
                    multiline=True,
                    placeholder="可直接粘贴 Larkspur 交付包 JSON 内容",
                    optional=True,
                ),
                io.String.Input(
                    "asset_base_dir",
                    display_name="媒体素材根目录（可选）",
                    default="",
                    placeholder="留空时自动在交付包目录与 ComfyUI input 目录查找",
                    optional=True,
                ),
                io.Boolean.Input(
                    "strict_assets",
                    display_name="严格校验媒体文件存在",
                    default=True,
                    tooltip="关闭后可在缺失媒体文件时仅加载文本与分段计划进行预览。",
                ),
            ],
            outputs=[
                LARKSPUR_JOB.Output(display_name="larkspur_job"),
                io.String.Output(display_name="target_id"),
                io.String.Output(display_name="summary"),
                io.Int.Output(display_name="segment_count"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="fps"),
            ],
        )

    @classmethod
    def execute(cls, job_file_path="", job_json="", asset_base_dir="", strict_assets=True):
        inline = (job_json or "").strip()
        file_path = (job_file_path or "").strip()
        if inline:
            job = parse_larkspur_job_json(inline, asset_base_dir=asset_base_dir, strict_assets=strict_assets)
        elif file_path:
            job = load_larkspur_job_from_file(file_path, asset_base_dir=asset_base_dir, strict_assets=strict_assets)
        else:
            raise ValueError("请提供 job_file_path 或 job_json")
        return io.NodeOutput(
            job,
            job.target_id,
            _format_job_summary(job),
            len(job.segments),
            job.width,
            job.height,
            job.fps,
        )


class LarkspurSegmentExtractor(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurSegmentExtractor",
            display_name="Larkspur 通用分段提取器（Segment Extractor）",
            category=BRIDGE_CATEGORY,
            description="模型无关节点：提取任意 Larkspur 交付包中指定分段的提示词、尺寸、帧数与参考图，供 Wan/LTX/任意视频工作流使用。",
            inputs=[
                LARKSPUR_JOB.Input("larkspur_job"),
                io.Int.Input("segment_number", display_name="分段序号（从 1 开始）", default=1, min=1, max=200),
            ],
            outputs=[
                io.String.Output(display_name="prompt"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
                io.Int.Output(display_name="length"),
                io.Int.Output(display_name="visible_frames"),
                io.Int.Output(display_name="fps"),
                io.Image.Output(display_name="reference_images", is_output_list=True),
                io.String.Output(display_name="segment_meta_json"),
            ],
        )

    @classmethod
    def execute(cls, larkspur_job, segment_number=1):
        if not isinstance(larkspur_job, LarkspurJobData):
            raise TypeError("需要 LarkspurJobData 输入")
        index = int(segment_number) - 1
        if index < 0 or index >= len(larkspur_job.segments):
            raise ValueError(f"分段序号 {segment_number} 超出范围（共有 {len(larkspur_job.segments)} 段）")
        seg = larkspur_job.segments[index]
        images = [ref.image for ref in seg.references if ref.image is not None]
        meta = {
            "project_name": larkspur_job.project_name,
            "target_id": larkspur_job.target_id,
            "mode": larkspur_job.mode,
            "segment_index": seg.segment_index,
            "start_seconds": seg.start_seconds,
            "end_seconds": seg.end_seconds,
            "visible_frames": seg.visible_frames,
            "locked_frames": seg.locked_frames,
            "generation_frames": seg.generation_frames,
            "trailing_frames": seg.trailing_frames,
            "context_mode": seg.context_mode,
            "has_override": seg.has_override,
            "references": [
                {
                    "slot_type": r.slot_type,
                    "slot_index": r.slot_index,
                    "label": r.label,
                    "role": r.role,
                    "path": r.resolved_path or r.declared_path,
                }
                for r in seg.references
            ],
        }
        return io.NodeOutput(
            seg.prompt,
            larkspur_job.width,
            larkspur_job.height,
            seg.generation_frames,
            seg.visible_frames,
            larkspur_job.fps,
            images,
            json.dumps(meta, ensure_ascii=False, indent=2),
        )


class LarkspurJobPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurJobPreview",
            display_name="Larkspur 任务与提示词预览（Job Preview）",
            category=BRIDGE_CATEGORY,
            description="按多段生成顺序预览所有提示词、帧数计划、媒体绑定清单并输出带标签参考图。",
            inputs=[LARKSPUR_JOB.Input("larkspur_job")],
            outputs=[
                io.String.Output(display_name="preview_text"),
                io.Image.Output(display_name="labeled_reference_images", is_output_list=True),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, larkspur_job):
        if not isinstance(larkspur_job, LarkspurJobData):
            raise TypeError("需要 LarkspurJobData 输入")
        sections = []
        labeled_images = []
        seen_keys = set()

        for seg in larkspur_job.segments:
            ref_lines = []
            for ref in seg.references:
                status = "已加载" if (ref.image is not None or ref.video is not None or ref.audio is not None) else "未加载"
                ref_lines.append(f"{ref.label or ref.slot_type} = [{ref.role}] {ref.resolved_path or ref.declared_path} ({status})")
                if ref.image is not None:
                    dedup_key = (ref.label, ref.asset_id)
                    if dedup_key not in seen_keys:
                        seen_keys.add(dedup_key)
                        labeled_images.append(_draw_picture_label(ref.image, f"{ref.label}: {ref.role}"))

            header = [
                f"========== 片段 {seg.segment_index + 1}/{len(larkspur_job.segments)} ({larkspur_job.target_id} · {larkspur_job.mode}) ==========",
                f"时间轴：{_time(seg.start_seconds)}–{_time(seg.end_seconds)}s | 可见 {seg.visible_frames} 帧 | 锁定 {seg.locked_frames} 帧 ({seg.context_mode}) | 模型生成 {seg.generation_frames} 帧 | {larkspur_job.width}x{larkspur_job.height}@{larkspur_job.fps}fps",
                *(ref_lines or ["参考媒体：无"]),
                "",
                seg.prompt,
            ]
            sections.append("\n".join(header))

        preview_text = "\n\n".join(sections)
        return io.NodeOutput(preview_text, labeled_images, ui={"text": (preview_text,)})


class LarkspurMiniMaxH3Adapter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LarkspurMiniMaxH3Adapter",
            display_name="Larkspur → MiniMax H3 任务适配器（H3 Adapter）",
            category=H3_CATEGORY,
            description="将 Larkspur 为 minimax-h3 编译的交付包转换为多段生成管线可直接执行的任务对象。",
            inputs=[
                LARKSPUR_JOB.Input("larkspur_job"),
                io.Int.Input(
                    "seed_override",
                    display_name="覆盖种子（-1 使用交付包配置）",
                    default=-1,
                    min=-1,
                    max=0xffffffffffffffff,
                ),
                io.Int.Input(
                    "steps_override",
                    display_name="覆盖采样步数（0 使用交付包配置）",
                    default=0,
                    min=0,
                    max=10000,
                ),
                io.Float.Input(
                    "denoise_override",
                    display_name="覆盖去噪强度（0 使用交付包配置）",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                ),
            ],
            outputs=[LARKSPUR_H3_JOB.Output(display_name="h3_job")],
        )

    @classmethod
    def execute(cls, larkspur_job, seed_override=-1, steps_override=0, denoise_override=0.0):
        if not isinstance(larkspur_job, LarkspurJobData):
            raise TypeError("需要 LarkspurJobData 输入")
        if larkspur_job.target_id != "minimax-h3":
            raise ValueError(
                f"当前交付包目标模型为 {larkspur_job.target_id!r}，MiniMax H3 适配器仅接受 targetId='minimax-h3' 的交付包"
            )
        hints = dict(larkspur_job.runner_hints.get("comfyui") or {})
        settings = larkspur_job.settings
        seed = int(seed_override) if seed_override >= 0 else int(hints.get("seed", settings.get("seed", 0)))
        steps = int(steps_override) if steps_override > 0 else int(hints.get("steps", settings.get("steps", 30)))
        denoise = (
            float(denoise_override)
            if denoise_override > 0.0
            else float(hints.get("denoise", settings.get("denoise", 1.0)))
        )
        return io.NodeOutput(
            LarkspurH3JobData(
                source_job=larkspur_job,
                megapixels=float(hints.get("megapixels", settings.get("megapixels", 0.98))),
                aspect_ratio=str(hints.get("aspect_ratio", larkspur_job.aspect_ratio or "16:9")),
                seed=seed,
                scheduler=str(hints.get("scheduler", settings.get("scheduler", "simple"))),
                steps=steps,
                denoise=denoise,
                ref_image_size=str(hints.get("ref_image_size", settings.get("refImageSize", "match"))),
                continuity_seconds=float(hints.get("continuity_seconds", settings.get("continuitySeconds", 0.8))),
                empty_sections=str(hints.get("empty_sections", settings.get("emptySections", "自动补全"))),
                prompt_format=str(hints.get("prompt_format", settings.get("promptFormat", "Ref"))),
                segments=larkspur_job.segments,
            )
        )


BRIDGE_NODES = (
    LarkspurJobLoader,
    LarkspurSegmentExtractor,
    LarkspurJobPreview,
    LarkspurMiniMaxH3Adapter,
)
