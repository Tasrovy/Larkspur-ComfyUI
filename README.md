# Larkspur-ComfyUI

**Larkspur-ComfyUI** 是独立视频提示词编排软件 [Larkspur](https://github.com/Tasrovy/Larkspur) 的 ComfyUI 极简解析与多段视频执行伴侣插件。

所有导演时间轴编排、角色/环境卡管理、AI 自动组装与 MCP 协议均由独立的 **Larkspur** 桌面端完成；ComfyUI 侧仅需解析 Larkspur 导出的标准化交付包（`.larkjob.json`）并执行 GPU 推理、段间潜空间锁定、分段缓存与二采放大。

## 典型工作流（只需 3~4 个节点）

### 1. MiniMax H3 多段视频生成工作流
```text
LarkspurJobLoader (.larkjob.json)
   ├─► LarkspurJobPreview（可选：预览每段提示词与带标签参考图）
   └─► LarkspurMiniMaxH3Adapter
          └─► LarkspurH3MultiSegmentGenerate (接 MODEL / CLIP / Video VAE / Audio VAE / Sampler)
                 ├─► SaveVideo（一采成片）
                 └─► LarkspurH3MultiSegmentSecondPass / LarkspurH3MultiSegmentLatentSecondPass（可选：高分二采）
```

### 2. 任意模型通用工作流（Wan / LTX / Hunyuan 等）
```text
LarkspurJobLoader (.larkjob.json)
   └─► LarkspurSegmentExtractor (指定分段序号)
          └─► 输出 prompt / width / height / length / fps / reference_images 接任意视频模型节点
```

## 节点清单（共 20 个 V3 节点，与旧插件零命名冲突）

- **通用桥接层（`Larkspur`）**：
  - `LarkspurJobLoader`：读取 `.larkjob.json`（支持本地路径、ComfyUI `input/` 相对路径或直接粘贴 JSON）并自动加载绑定图片/参考视频/音频。
  - `LarkspurSegmentExtractor`：模型无关分段提取器，输出标准 ComfyUI 基础类型。
  - `LarkspurJobPreview`：按段预览提示词、帧数计划、媒体清单及带标签参考图。
- **MiniMax H3 执行层（`Larkspur/MiniMax H3`）**：
  - `LarkspurMiniMaxH3Adapter`：将 `targetId="minimax-h3"` 交付包转换为 H3 执行任务（支持种子/步数/去噪快速覆盖）。
  - `LarkspurH3MultiSegmentGenerate`：自动多段生成、Latent 强锁定前缀、分段断点缓存、拼接与二采任务打包。
  - `LarkspurH3MultiSegmentSecondPass`：多段像素放大二采。
  - `LarkspurH3MultiSegmentLatentSecondPass`：多段 3D Latent 放大模型二采。
  - `LarkspurH3SecondPassUpscale` / `LarkspurH3SecondPassBatchParser`：单段二采放大与二采批任务拆解。
- **内部展开节点（`Larkspur/内部`）**：11 个供 `GraphBuilder` 动态展开调度的内部节点（Conditioning、Sampler、Trim、Join、ResultPrepare、Checkpoint、SecondPassResize/Lock/EntryPack/BatchAppend）。

## 目录结构

```text
Larkspur-ComfyUI/
├── __init__.py          # ComfyUI V3 插件入口与 WEB_DIRECTORY
├── core/                # 共享数据结构（LarkspurJobData / LarkspurH3JobData）与帧/尺寸工具
├── bridge/              # .larkjob.json 解析、安全媒体加载与通用桥接节点
├── minimax_h3/          # MiniMax H3 多段执行、上下文锁定、缓存与一采/二采图展开
├── web/extensions/      # 轻量前端扩展（实时分段进度条 + 任务预览框）
└── tests/               # 单元测试与跨仓库 .larkjob.json 端到端兼容测试
```

## 安装与测试

将本目录放入 `ComfyUI/custom_nodes/Larkspur-ComfyUI` 即可使用。

运行测试（使用 ComfyUI 的 Python 环境）：

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
