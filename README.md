# ComfyUI-Qwen-Skill-Prompt

> 在 ComfyUI 里用本地 GGUF 模型，把「文字要求 + SKILL.md 写作规则 + 最多 10 张参考图 / 一段视频帧序列」整理成一段可直接投入工作流的成品提示词。

[![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20node-2f3640)](https://github.com/comfyanonymous/ComfyUI)
[![llama.cpp](https://img.shields.io/badge/runtime-llama.cpp%20b12464-0b7285)](https://github.com/ggml-org/llama.cpp)
[![Platform](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20manual%20others-495057)](#兼容性与限制)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

四个节点构成一条完整链路：**选模型 → 选 Skill 规则 → 结合参考图或视频帧生成提示词**。模型通过插件私有的 `llama-server` 进程运行，不新增任何 Python 依赖，不访问外部 API，每次执行结束后关闭进程、释放显存。

> **English**: This is a ComfyUI custom node set that runs a local GGUF vision-language model through a private `llama.cpp` server. It turns a plain-language request, optional `SKILL.md` writing rules and up to ten ordered reference images into a finished prompt string. No Python packages are added to ComfyUI, no external API is called, and the model process is released after every run. Node labels are currently Chinese only.

## 目录

[特性](#特性) · [环境要求](#环境要求) · [安装](#安装) · [快速开始](#快速开始) · [节点说明](#节点说明) · [多图用法](#多图用法) · [视频用法](#视频用法) · [Skill 使用](#skill-使用) · [运行机制](#运行机制) · [显存与性能](#显存与性能) · [日志与排错](#日志与排错) · [测试](#测试) · [目录结构](#目录结构) · [兼容性与限制](#兼容性与限制) · [致谢](#致谢) · [许可证](#许可证)

## 特性

- **纯本地推理**：模型与运行时都在本机，请求只发往 `127.0.0.1` 上的私有 `llama-server`，随机端口 + 随机 API Key。
- **零 Python 依赖变更**：运行时是独立的 llama.cpp 二进制，不升级、不替换 ComfyUI 的 Python 包。
- **完整的多图链路**：动态图片输入口（最多 10 张），批次自动展开，按输入顺序编号，逐张声明用途（身份 / 服装 / 姿势 / 风格……）。
- **视频也能读**：接任意视频加载节点的 `IMAGE` 帧序列，超过上限时按时间均匀抽帧并保留首尾，逐帧标注秒数，模型据此描述动作先后与镜头运动。
- **视频人物替换**：同一个节点还能接最多 10 张参考图，消息里把「【参考图】目标人物」与「【视频帧】原始画面」分段标注，让模型用参考图锁身份、用视频帧只取动作与运镜。
- **Skill 即规则**：读取 `SKILL.md` 作为写作规范，支持 `auto` 自动挑选技能、附带 `references/` 资料、文件变更自动失效缓存；不执行技能里的任何脚本。
- **显存友好**：执行前卸载 ComfyUI 已缓存的模型，执行后 `terminate`/`kill` 模型进程；不会与图像模型长期抢显存。
- **可观测**：中文阶段日志、模型加载等待心跳、输出字符心跳、服务端日志尾部随错误一起抛出。
- **可扩展**：模型目录递归扫描、相对路径显示；附加技能目录；`llama-server` 路径可指向任意兼容构建。

## 环境要求

| 项目 | 要求 |
| --- | --- |
| ComfyUI | 需要支持 V3 节点 API 与 `io.Autogrow` 动态输入的版本；在 **0.45.4** 上开发与验证 |
| 操作系统 | **Windows x64**（自动安装器）；Linux / macOS 可自行准备 `llama-server` 并在节点中填写路径 |
| GPU 后端 | Vulkan（默认，依赖显卡驱动的 Vulkan 支持）或 CUDA 12.4（NVIDIA，安装器自带 cudart） |
| 模型 | 任意 `.gguf` 对话模型；使用参考图时还需要配套的 `mmproj` 视觉投影 |
| Python | 使用 ComfyUI 自带环境即可，只需要已有的 PyYAML、NumPy、Pillow、PyTorch |
| 显存 | 以 27B / 3.69bpw（约 12 GB 权重）+ `16384` 上下文为例，建议 24 GB 以上；16 GB 显卡可降低上下文使用 |

插件不会下载模型权重，只下载 llama.cpp 运行时。

## 安装

### 1. 放入 custom_nodes

将仓库解压或克隆到 ComfyUI 的 `custom_nodes` 目录，**目录名保持 `ComfyUI-Qwen-Skill-Prompt`**：

```text
ComfyUI/
└─ custom_nodes/
   └─ ComfyUI-Qwen-Skill-Prompt/
      ├─ __init__.py
      ├─ nodes.py
      └─ ...
```

### 2. 安装私有 llama.cpp 运行时

在 ComfyUI 根目录执行（便携版用自带 Python）：

```powershell
# Windows 便携版：默认安装约 38 MB 的 Vulkan 运行时
.\python_embeded\python.exe -X utf8 .\ComfyUI\custom_nodes\ComfyUI-Qwen-Skill-Prompt\install_runtime.py
```

```powershell
# NVIDIA 显卡：可选约 700 MB 的 CUDA 12.4 运行时
.\python_embeded\python.exe -X utf8 .\ComfyUI\custom_nodes\ComfyUI-Qwen-Skill-Prompt\install_runtime.py --backend cuda
```

使用系统 Python 时把 `.\python_embeded\python.exe` 换成 `python`。

安装器固定使用 llama.cpp 官方 **b12464** 预发布构建，从 GitHub Releases 分块并行下载、支持断点续传，解压前校验 SHA-256，安装完成后写入 `runtime/active_backend.txt` 记录本次选择的后端：

```text
ComfyUI-Qwen-Skill-Prompt/runtime/
├─ active_backend.txt   # vulkan 或 cuda
├─ vulkan/llama-server.exe
└─ cuda/llama-server.exe
```

`runtime/` 已在 `.gitignore` 中忽略，不要提交。Vulkan 与 CUDA 分目录存放，避免两套 DLL 混用。

也可以跳过安装器，把模型节点的 **llama-server 路径** 指向已有的 `llama-server.exe` / `llama-server`（高级参数）。此时该二进制需支持 `--fit`、`--fit-target`、`--n-gpu-layers auto`、`--flash-attn auto` 等较新参数，否则启动阶段会直接报退出码错误。

### 3. 准备模型

把 GGUF 放进 `ComfyUI/models/LLM/` 下的任意子目录，插件会递归扫描：

```text
ComfyUI/models/LLM/
├─ Qwen3.8/
│  ├─ qwen3.8-27b-abliterated-3.69bpw-12GB-MTP.gguf
│  └─ mmproj-F16.gguf
└─ Qwen3.5-9B/
   ├─ Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q8_0.gguf
   └─ mmproj-Qwen3.5-9B-...-BF16.gguf
```

- 语言模型与视觉投影按文件名区分：文件名含 `mmproj` 的进入「视觉投影」下拉列表，其余 `.gguf` 进入「语言模型」列表。
- 列表显示的是 **相对 `models/LLM` 的路径**，便于区分不同目录的同名文件。
- 只收录 `.gguf`；`.safetensors` 等其他格式不会出现在列表中。
- 指向其他磁盘的**符号链接 / junction（目录或文件）会被跟随**，模型本体可以留在原处，只在 `models/LLM` 下放链接即可；链接成环时按真实目录去重，不会重复列出或无限递归。
- 新增或删除模型后，刷新浏览器页面（或重启 ComfyUI）以更新下拉列表。

### 4. 重启并导入示例

重启 ComfyUI、刷新浏览器页面，然后在菜单 **新建节点 → Qwen → 技能提示词** 中找到三个节点，或直接拖入示例工作流：

| 示例文件 | 内容 |
| --- | --- |
| `examples/三节点提示词示例.json` | 最小链路：模型 + Skill + 生成，纯文字，不依赖任何图片 |
| `examples/三图输入与文本完善示例.json` | 3 个原生「加载图像」+ 原生多行文本框 + 三个插件节点，演示身份 / 服装 / 姿势三图分工 |

两个示例保存的是作者的模型路径与（后者）本机样图文件名，导入后请重新选择自己的模型与视觉投影；三图示例中的 `LoadImage` 节点请替换为你的图片。

## 快速开始

最小接线（纯文字）：

```text
[Qwen 技能模型加载] ──Qwen 模型──┐
                                  ├──> [Qwen Skill 多图提示词生成] ──提示词──> [文本编码 / 其他下游节点]
[Qwen 提示词 Skill 加载] ─Skill───┘
```

接参考图时，再给生成节点挂上图片输入口：

```text
[LoadImage] ──IMAGE──> images.image_0
[LoadImage] ──IMAGE──> images.image_1   （接满当前口后自动出现下一个）
```

1. **Qwen 技能模型加载**：选语言模型；纯文字把视觉投影设为 `none`，多图则选配套的 `mmproj`。
2. **Qwen 提示词 Skill 加载**：先用 `auto`，或在「补充规则」里写清各图用途与输出要求。
3. **Qwen Skill 多图提示词生成**：写原始想法，连参考图，按需调整「参考图用途」每行；本节点是输出节点，可直接点运行。

执行结束后节点上会出现只读的 **提示词预览**，同时 `提示词` 输出可直接接到下游字符串输入。

## 节点说明

分类：`Qwen/技能提示词`。

### 1. Qwen 技能模型加载 · `QwenSkillModelLoader`

输出：`QWEN_SKILL_MODEL`（加载配置，不是已加载的模型）。

| 输入 | API 名 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- | --- |
| 语言模型 | `model_name` | 下拉 | 列表首项 | 递归扫描 `models/LLM` 下的 `.gguf`（跟随符号链接 / junction），显示相对路径 |
| 视觉投影 | `projector_name` | 下拉 | `none` | 多图推理必须选择与主模型配套的 `mmproj` |
| 上下文长度 | `context_size` | 整数 | `16384` | 1024–262144，步长 1024，直接作为 `--ctx-size` |
| GPU 层数 | `gpu_layers` | 整数 | `-1` | `-1` 交给 `--n-gpu-layers auto` 自动分层，`0` 为纯 CPU |
| 预留显存 MiB | `reserve_vram_mb` | 整数 | `2048` | 高级；自动分层时作为 `--fit-target`，给视觉投影与图像计算留余量 |
| 视觉投影使用 GPU | `vision_on_gpu` | 布尔 | `true` | 高级；关闭后追加 `--no-mmproj-offload` |
| llama-server 路径 | `server_path` | 文本 | 空 | 高级；留空则使用 `runtime/active_backend.txt` 指定的私有运行时 |

该节点只输出配置，**不加载模型**；真正加载发生在生成节点执行时，且结束后立即释放。模型文件、视觉投影与 `llama-server` 路径会在执行边界重新校验。

### 2. Qwen 提示词 Skill 加载 · `QwenPromptSkillLoader`

输出：`QWEN_PROMPT_SKILL`（技能目录、所选技能、是否带 references、补充规则）。

| 输入 | API 名 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- | --- |
| Skill | `skill_name` | 下拉 | `auto` | `none` / `auto` / 扫描到的技能目录名 |
| 附带 references 资料 | `include_references` | 布尔 | `false` | 启用后递归读取该技能 `references/` 内的文本资料 |
| 附加技能目录 | `extra_directory` | 文本 | 空 | 另一个「包含多个技能子目录」的本地目录，其技能可被 `auto` 选择 |
| 补充规则 | `instructions` | 多行文本 | 空 | 追加到系统提示，用于约定各图用途、风格、禁用项 |

- `none`：不使用技能正文，只用内置系统提示 + 补充规则。
- `auto`：先让模型从候选技能里挑一项（额外一次小请求），再读取正文生成。
- 固定技能名：直接读取该技能的 `SKILL.md`。

### 3. Qwen Skill 多图提示词生成 · `QwenSkillPromptGenerate`

输出：`提示词`（`STRING`）、`执行信息`（`STRING`，JSON）。

| 输入 | API 名 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- | --- |
| Qwen 模型 | `model` | 输入口 | — | 接「Qwen 技能模型加载」 |
| 原始提示词／生成要求 | `request` | 多行文本 | 见下 | 你的想法；支持转为输入口，接原生多行文本框等 `STRING` 来源 |
| 参考图用途 | `reference_roles` | 多行文本 | `人物身份` / `服装` / `姿势` | 每行对应一张实际参考图；行数不足时按「参考图」处理 |
| 输出语言 | `language` | 下拉 | `中文` | `中文` / `英文` / `跟随用户`，以系统提示追加约束 |
| 最大生成长度 | `max_tokens` | 整数 | `2048` | 64–32768，步长 64 |
| 种子 | `seed` | 整数 | `0` | 传入服务端时对 `0xFFFFFFFF` 取模 |
| 温度 | `temperature` | 浮点 | `0.7` | 高级，0–2.0，步长 0.05 |
| 参考图最长边 | `max_image_size` | 整数 | `768` | 高级，只等比缩小、不拼图；`0` 表示保持原尺寸 |
| Skill 规则 | `skill` | 输入口 | 可选 | 接「Qwen 提示词 Skill 加载」；不接等同 `none` |
| 参考图片 | `images.image_N` | 动态图片口 | 可选 | 最多 10 张（含批次展开） |

`request` 默认值：

```text
结合参考图完善下面的想法，编写一段可直接用于 Qwen Image 的图像生成提示词。
```

`执行信息` 是一个 JSON 对象，便于排查与统计（数值仅示意）：

```json
{
  "selected_skill": "gam-pic-prompt",
  "reference_images": 2,
  "usage": { "prompt_tokens": 1523, "completion_tokens": 386, "total_tokens": 1909, "finish_reason": "stop" },
  "routing_usage": { "prompt_tokens": 412, "completion_tokens": 14, "total_tokens": 426, "finish_reason": "stop" },
  "model_released": true
}
```

`selected_skill` 为本次实际使用的技能（`none` 表示未使用），`usage` 是生成请求的用量，`routing_usage` 只在 `auto` 模式有内容、其余情况为空对象，`model_released` 表示模型进程已关闭。

### 4. Qwen Skill 视频提示词生成 · `QwenSkillVideoPromptGenerate`

输出：`提示词`（`STRING`）、`执行信息`（`STRING`，JSON）。

| 输入 | API 名 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- | --- |
| Qwen 模型 | `model` | 输入口 | — | 接「Qwen 技能模型加载」，**必须选视觉投影** |
| 视频帧序列 | `frames` | 图像输入口 | — | 接视频加载节点的 `IMAGE` 输出（批次即帧序） |
| 参考图片 | `references.image_N` | 动态图片口 | 可选 | 目标人物 / 服装等参考图，最多 10 张（含批次展开） |
| 原始提示词／生成要求 | `request` | 多行文本 | 见下 | 你的想法；支持转为输入口 |
| 参考图用途 | `reference_roles` | 多行文本 | `人物身份` / `服装` | 每行对应一张实际参考图；行数不足按「参考图」处理 |
| 源视频帧率 | `fps` | 浮点 | `24.0` | 0–240，只用来说明帧间隔；`0` 表示不标注时间 |
| 单批／抽样帧数 | `max_frames` | 整数 | `8` | 1–64；全帧模式为每批上限，关闭全帧模式时为全片均匀抽样数量 |
| 输出语言 | `language` | 下拉 | `中文` | `中文` / `英文` / `跟随用户` |
| 最大生成长度 | `max_tokens` | 整数 | `2048` | 64–32768，步长 64 |
| 种子 | `seed` | 整数 | `0` | 传入服务端时对 `0xFFFFFFFF` 取模 |
| 温度 | `temperature` | 浮点 | `0.7` | 高级，0–2.0 |
| 单帧最长边 | `max_image_size` | 整数 | `512` | 高级，参考图与视频帧都按此上限等比缩小；帧多时调小可省上下文 |
| Skill 规则 | `skill` | 输入口 | 可选 | 接「Qwen 提示词 Skill 加载」；不接等同 `none` |
| 全帧分段分析 | `full_video_analysis` | 布尔 | `true` | 逐批覆盖全部输入帧，再汇总生成；关闭可恢复旧均匀抽帧模式 |

`request` 默认值：

```text
把视频里的人物替换成参考图中的人物，写一段可直接用于视频生成的提示词。
```

参考图与视频素材分别标注，区分目标身份和原视频动作：直接生成时先声明参考图用途，再按时间顺序给出视频帧；全帧多批模式先观察视频，最终提供参考图和整段观察记录。没有接参考图时按视频素材描述。

**默认全帧模式**：当输入超过单批上限，按连续帧分批观察，相邻批重叠一帧（单批为 1 时不重叠），再结合参考图和 Skill 生成最终提示词。各批共用一次模型加载；每次仅编码当前批次，参考图只在最终生成时送入。超过四份观察记录时，按四份一组逐层归并，最终综合所有时段。短片一批能容纳时直接生成。

例如输入 121 帧、每批 8 帧，会用 18 批观察覆盖全部 121 帧，不受 64 张总帧数限制。关闭全帧分析后才会沿整段视频均匀抽取至多 8 帧，并非只取前 8 帧。

全帧分析耗时随输入帧数增长；模型看到每帧不保证理解无遗漏，摘要归并仍会损失细节。单批过大或参考资料过长仍可能超出上下文，可减小单批帧数或单帧尺寸。它无法恢复上游加载器跳过或截断的帧；上游若抽帧，应把 `fps` 填为实际传入序列的有效帧率，否则秒数会失真。

`执行信息` 另加 `video_frames`（实际分析的不同帧数，不重复计入重叠帧）、`source_frames`（上游传入总帧数）、`analysis_mode`（`full` / `sampled`）、`analysis_batches`（视觉批次数）、`summary_merges`（归并请求次数）、`analysis_usage`（观察与归并请求的累计 token 用量）和 `analysis_truncated`（摘要是否达到生成上限）。`usage` 仍仅指最终生成。摘要截断会记录警告。以下为 65 帧合成样本的真实执行信息，用量随模型与素材变化：

```json
{
  "selected_skill": "none",
  "reference_images": 0,
  "video_frames": 65,
  "source_frames": 65,
  "analysis_mode": "full",
  "analysis_batches": 10,
  "summary_merges": 3,
  "analysis_usage": { "prompt_tokens": 7565, "completion_tokens": 1304, "total_tokens": 8869 },
  "analysis_truncated": false,
  "usage": { "prompt_tokens": 863, "completion_tokens": 108, "total_tokens": 971, "finish_reason": "stop" },
  "routing_usage": {},
  "model_released": true
}
```

## 多图用法

- **顺序如何决定**：按输入口名称末尾数字排序（`image_0` → `image_1` → … → `image_10`），同一输入口内按批次顺序逐张展开；编号即「图片1、图片2……」。不会只取首张，也不会把多图拼成一张。
- **最多 10 张**：所有图片口与批次合计超过 10 张会明确报错，而不是静默丢弃。
- **用途与图对应**：`参考图用途` 第 N 行对应第 N 张实际图片。建议写成「对象：保留 / 排除什么」：

  ```text
  人物身份：只保留五官、脸型、肤色和发型
  服装：只提取款式、剪裁、颜色、面料与装饰
  姿势：只提取肢体动作、朝向、重心和观察角度
  ```

- **尺寸与格式**：不同输入可以尺寸不同；默认把最长边缩到 `768`（LANCZOS 等比缩小），转 PNG 后以 base64 内联发送。通道支持 1 / 3 / 4，像素需为有限值（NaN / Inf 会报错）。
- **纯文字**：不接任何图片，并把模型节点的视觉投影设为 `none`。
- **接了图片但投影为 `none`**：执行时直接报错并提示补选 `mmproj`。

## 视频用法

视频不进插件，只进帧。插件不解码容器，任何能解出 `IMAGE` 帧批次的节点都能接：

```text
视频帧序列 ← VHS_LoadVideo / VideoLoader /（LoadVideo → GetVideoComponents）
参考图片   ← LoadImage（可选；人物替换时填目标人物）
```

**典型用途：人物替换。** 视频帧提供动作、表情、运镜与场景，参考图提供要换上的人：

1. `LoadImage` 载入目标人物图 → 接到「参考图片」口，`参考图用途` 写「人物身份」。
2. `VHS_LoadVideo` 载入原视频 → `IMAGE` 接到「视频帧序列」。
3. `Qwen 提示词 Skill 加载` 选你的替换 / 分镜技能 → 接 `skill`。
4. 生成节点输出即为可直接投喂视频模型的提示词。

- **帧序即时间序**：`IMAGE` 批次的第 0 张是视频第一帧，依次往后。加载节点里设置的截取范围、跳帧、缩放都会原样生效。
- **抽帧**：批次超过「最多送入帧数」时按时间均匀取点，首尾帧一定保留，不会只取开头一段。默认 8 帧覆盖全片；镜头切换密集的片子调到 16–24 更稳。
- **参考图与视频帧分开标注**：消息里先是「【参考图】目标人物」逐张说明用途，再是「【视频帧】原始画面」逐帧给秒数；系统提示明确要求用参考图锁身份、用视频帧只为取动作，避免沿用原人物的长相。
- **时间标注**：填了「源视频帧率」后，每帧会写成「视频帧 3/8：原视频约 1.25 秒处」，模型据此描述先后与节奏；填 `0` 则只写帧号。
  加载时若做了跳帧（如 `select_every_nth=2`），把帧率相应地除一下时间才准（24 → 12）。
- **上下文预算**：每帧都要占 token。实测 Qwen2.5-VL 7B 单帧 384px 约 150 token（6 帧一次约 930 prompt token），每张参考图与同尺寸单帧相当。8 帧 + 512px 是保守起点；拉到 32 帧建议同时把「单帧最长边」降到 384–448，或把模型节点的上下文长度提到 32768。
- **配合 Skill**：适合固定镜头语言、运镜术语或分镜格式的技能；Skill 的 `auto` 选择也能用，路由能看到参考图数、帧数与文字要求。

## Skill 使用

### 扫描位置与优先级

| 顺序 | 目录 | 说明 |
| --- | --- | --- |
| 1 | 插件内 `skills/` | 随仓库分发的技能，优先级最高 |
| 2 | `~/.agents/skills/` | 用户级技能 |
| 3 | `~/.codex/skills/` | 用户级技能 |
| 4 | 「附加技能目录」 | 节点上临时指定的技能根目录 |

每个技能是扫描根下的**一级子目录**，目录内必须有 UTF-8 编码的 `SKILL.md`：

```text
skills/
└─ fashion-fusion/
   ├─ SKILL.md
   └─ references/
      └─ framing.md
```

同名技能按上表顺序取第一个；目录名不能是保留字 `none` 或 `auto`。

### SKILL.md 结构

```markdown
---
name: fashion-fusion
description: 多参考图的人物时尚融合提示词，适用于身份 / 服装 / 姿势拆分描述
---

# 写作规则

- 先写主体与服装，再写姿态、镜头、光线。
- 每张参考图只取其声明的维度，不得混用身份与服装。
- 输出一段连续的自然语言，不输出标题、列表或解释。
```

- `description` 供 `auto` 模式挑选技能，最长取 400 字符；缺省时退回正文第一段。
- 其余 front matter 字段会被 YAML 解析但当前不参与推理。
- 正文长度不做静默截断，长资料需要相应提高上下文长度。

### references 资料

勾选「附带 references 资料」后，会递归读取该技能 `references/` 下的 `.md`、`.txt`、`.yaml`、`.yml`、`.json`，与正文一起注入系统提示（带 `<skill>` / `<skill_reference>` 包裹）。默认不读取，避免无意中撑爆上下文。

### 缓存与安全

- 技能正文或已启用的 references 文件被修改（mtime / 大小变化）后，下次执行自动失效缓存；`auto` 模式还会追踪技能的新增与删除。
- 技能只是**文本规则**：插件不会执行其中的脚本、不会调用外部工具，也不会因此生成图片或视频。
- 模型路径只做**词法包含性检查**：`..`、绝对路径等越界名称仍被拒绝，但 `models/LLM` 内指向其他磁盘的符号链接 / junction 属于允许用法，会被跟随并加载。
- 技能路径按**真实路径**检查，越界符号链接会被警告并跳过；references 目录出现循环链接会直接报错。

## 运行机制

一次生成节点的执行过程：

1. **准备输入**：把图片批次拍平成有序帧，逐张编码为 PNG base64，与 `参考图用途` 对应。
2. **调度**：获取全局推理锁（同时只跑一个任务），调用 `unload_all_models()` + `soft_empty_cache()` 释放 ComfyUI 已缓存的模型。
3. **启动服务**：用随机空闲端口与随机 API Key 启动 `llama-server`，轮询 `/health` 直到就绪（最长 240 秒）。
4. **选择 Skill**：`auto` 时先发一次路由请求（`temperature=0`、128 tokens、只接受 `{"skill":"..."}` 形式的 JSON），再读取选中技能正文。
5. **生成**：以 SSE 流式请求 `/v1/chat/completions`，拼装 `delta.content` 并记录 `usage`。
6. **释放**：`terminate()`，10 秒内未退出则 `kill()`；关闭临时日志。取消或报错同样走这条清理路径。

`llama-server` 启动参数：

| 参数 | 取值 | 作用 |
| --- | --- | --- |
| `--host` / `--port` | `127.0.0.1` / 随机空闲端口 | 只监听本机 |
| `--api-key` | 每次随机 24 字节 | 防止本机其他进程误用 |
| `--alias` | `qwen-skill-local` | 请求中的模型别名 |
| `--ctx-size` | 节点「上下文长度」 | 上下文窗口 |
| `--parallel` | `1` | 单路推理 |
| `--n-gpu-layers` | `auto` 或节点「GPU 层数」 | 自动分层或手动指定 |
| `--fit` / `--fit-target` | `on` / 节点「预留显存 MiB」 | 自动分层时预留显存 |
| `--flash-attn` | `auto` | 由 llama.cpp 决定是否启用 |
| `--batch-size` / `--ubatch-size` | `256` / `128` | 批处理规模 |
| `--jinja` | 开启 | 使用模型自带聊天模板 |
| `--no-webui` | 开启 | 不提供内置 Web UI |
| `--mmproj` | 节点「视觉投影」 | 装载多模态投影 |
| `--no-mmproj-offload` | 关闭「视觉投影使用 GPU」时 | 投影留在 CPU |

推理采样参数：`temperature` 取节点值，`top_p=0.8`、`top_k=20`、`seed` 对 `0xFFFFFFFF` 取模，并通过 `chat_template_kwargs.enable_thinking=false` 关闭思考链，避免输出思考过程。本地 HTTP 请求绕过系统代理，避免 `127.0.0.1` 被代理劫持。

## 显存与性能

- 默认 `context_size=16384`、`gpu_layers=-1`、`reserve_vram_mb=2048`：把分层交给 llama.cpp 的自动 fit，同时给视觉投影和图像计算留出余量。
- **显存不足时**依次尝试：降低上下文长度 → 减少参考图数量或把 `max_image_size` 调小 → 关闭「视觉投影使用 GPU」 → 手动把 `gpu_layers` 设小。
- **上下文吃紧**：10 张图片 + 较长的 `references` 很容易超过 16384；此时提高上下文或精简资料，报错会提示「减少参考资料或增加上下文长度」。
- **每次执行都会重新加载模型**：这是刻意的取舍——不与图像模型长期争显存，但连续多次生成会重复付出加载时间（日志每 5 秒报告已等待时长）。
- **执行会卸载 ComfyUI 已缓存的模型**：随后回到图像采样时，ComfyUI 会重新加载自己的模型，属预期行为。
- **纯 CPU**：把 `gpu_layers` 设为 `0` 可以跑，但速度通常无法接受，仅适合验证链路。

## 日志与排错

所有日志走 ComfyUI 原有日志系统，统一带 `[Qwen提示词]` 前缀，按 5 个阶段输出：

```text
[Qwen提示词] [1/5] 准备用户要求与参考图片
[Qwen提示词] [2/5] 释放 ComfyUI 模型缓存，准备加载本地模型
[Qwen提示词] [3/5] 选择并读取 Skill 规则
[Qwen提示词] [4/5] 开始完善提示词，参考图 2 张
[Qwen提示词] [5/5] 完成，输出 612 个字符，模型已释放，总用时 42.7 秒
```

模型加载与首段输出前每 5 秒更新心跳；开始输出后显示已接收的**字符数**（不是 token 数，也不代表完成百分比）。`llama-server` 自身的输出写入临时文件，启动失败、超时或推理出错时，错误信息会附带服务端日志尾部（约 8 KB）。

| 报错 / 现象 | 原因 | 处理 |
| --- | --- | --- |
| 模型下拉只有「未找到 GGUF 模型」 | `models/LLM` 下没有 `.gguf` | 放入模型后刷新页面 |
| `未找到语言模型：xxx` | 文件被移动或删除 | 重新扫描并重选 |
| `未找到视觉投影：xxx` | `mmproj` 文件缺失 | 检查配套文件，重选 |
| `未找到 llama-server：...` | 未安装运行时，或后端配置指向不存在的文件 | 运行 `install_runtime.py`，或填写 `server_path` |
| `运行时后端配置无效` | `active_backend.txt` 内容不是 `vulkan` / `cuda` | 重新运行安装器，或直接填 `server_path` |
| `运行时路径必须指向 llama-server.exe 或 llama-server` | `server_path` 指错文件 | 改为指向可执行文件本身 |
| `已连接参考图片，请在模型加载节点选择配套的 mmproj 视觉投影` | 接了图但投影为 `none` | 选择配套 `mmproj`，或断开图片 |
| `最多支持 10 张参考图` | 图片口 + 批次合计超限 | 减少图片数量，或把同类图合并成一次请求并在用途里说明 |
| `参考图输入口 image_N 的形状必须为 [批次, 高, 宽, 通道]` | 接了非 `IMAGE` 类型 | 检查连线来源 |
| `Skill 不存在：xxx` | 技能被删或未扫描到 | 刷新页面重选 |
| `附加 Skill 目录不存在` | `extra_directory` 填错 | 改为包含技能子目录的本地目录 |
| `无法读取 UTF-8 Skill 文件` | 文件不是 UTF-8 | 另存为 UTF-8 |
| `自动 Skill 选择必须返回 JSON` | 模型没按格式输出（模型太小或模板不合适） | 改用固定技能或 `none` |
| `llama-server 启动失败，退出码 N` | 参数不兼容、模型损坏、驱动问题 | 看错误里的日志尾部；确认运行时是 b12464 或同级新版本 |
| `模型在 240 秒内未就绪` | 模型太大、磁盘太慢、显存不足 | 换更小的量化，或降低上下文 |
| `本地推理请求失败（HTTP 400）` | 上下文不足或请求超限 | 增加上下文长度、精简资料或减少图片 |
| `模型未返回提示词` / `本地推理连接提前结束` | 聊天模板不匹配、生成长度过短、服务端异常退出 | 确认模型模板、提高 `max_tokens`，并查看日志尾部 |
| 生成达到 token 上限（warning） | `max_tokens` 偏小 | 调高最大生成长度后重跑 |

## 测试

单元测试不依赖 ComfyUI 服务，可在便携版 Python 下直接运行：

```powershell
.\python_embeded\python.exe -X utf8 -m unittest discover -s .\ComfyUI\custom_nodes\ComfyUI-Qwen-Skill-Prompt\tests -p "test_*.py" -v
```

当前结果：共 **58 项，55 项通过、3 项跳过**（Windows 默认不允许创建文件符号链接，相关用例自动跳过；目录链接在 Windows 上自动退回 junction），覆盖：

- 模型路径包含性与 `.gguf` 格式校验、链接目录 / 链接文件的列出与加载、链接成环去重、后端配置解析、`llama-server` 路径校验；
- 流式响应拼装、`[DONE]` 前中断、错误事件、超时与进程清理、取消清理；
- 图片批次顺序与编号、10 张边界、文本与图片混合、base64 往返；
- 视频抽帧均匀性与首尾保留、时间标注、只编码选中帧、帧尺寸上限与形状校验、参考图先于视频帧的分段标注；
- 技能发现优先级、YAML 描述、references 开关、越界与循环链接拒绝、缓存指纹。

`tests/` 下另有两个**联网/带模型**的烟雾脚本，需要先按本机环境改参数：

- `smoke_local.py`：直接调用插件内部模块，验证纯文字、Skill 自动选择与两张独立图片识别；默认读取 `models/LLM/Qwen3.8/` 下的模型与 `mmproj-F16.gguf`，并期望存在 `gam-pic-prompt` 技能。
- `smoke_api.py`：通过 ComfyUI HTTP API 跑完整三节点图（含动态多图口），默认目标是 `http://127.0.0.1:8189`，脚本内写死了示例模型名。

## 目录结构

```text
ComfyUI-Qwen-Skill-Prompt/
├─ __init__.py            # 扩展入口：注册四个节点、挂载 web 目录
├─ nodes.py               # 节点定义（V3 Schema）、执行流程、系统提示词
├─ runtime.py             # llama-server 生命周期、参数拼装、SSE 流式调用
├─ media.py               # 图像批次拍平、视频抽帧与时间标注、等比缩放、PNG base64 编码
├─ skills.py              # 技能发现、描述提取、references 读取、缓存指纹
├─ install_runtime.py     # Windows 运行时安装器（下载 + SHA-256 校验 + 解压）
├─ web/
│  └─ prompt_preview.js   # 节点上的只读提示词预览；旧模型名的前端迁移
├─ examples/              # 示例工作流
├─ tests/                 # 单元测试与烟雾脚本
├─ runtime/               # 安装器写入的私有运行时（已忽略，不提交）
└─ skills/                # 可选：随仓库分发的技能（按需创建）
```

## 兼容性与限制

- 自动安装器**仅面向 Windows x64**；其他系统请自行提供 `llama-server` 并填写路径。
- 手动指定的 `llama-server` 需要较新的 llama.cpp（`--fit`、`--n-gpu-layers auto`、`--flash-attn auto` 等参数），旧版会在启动阶段报退出码错误。
- `.gguf` 后缀不等于架构兼容：具体架构、量化与聊天模板仍由所选 llama.cpp 后端在加载时校验。
- 每次执行**重新加载模型**，首段输出前等待较长；如需常驻服务，建议直接用 `llama-server` 自行部署。
- 含 MTP 权重的模型可以正常加载，但本插件**未启用** MTP 推测解码加速。
- 推理全局串行：多个生成任务会排队，不会并行占用显存。
- 插件只产出**提示词字符串**，不采样图片、不做图像编辑。
- 视频节点只消费 `IMAGE` 帧批次，**不解码视频容器、不读 `input/*.mp4`**；也不处理音轨。
- 静态图片批次接进视频节点会被当成「只有一帧的视频」，属预期语义。
- Skill 仅被当作文字规则读取，不执行其中的脚本，也不调用任何工具。
- 节点界面文案目前只有中文。
- 项目尚未发布正式版本；节点 ID 与输入名以本文件为准。

## 致谢

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)：节点 API、执行与显存管理。
- [llama.cpp](https://github.com/ggml-org/llama.cpp)：`llama-server` 运行时与 GGUF 推理。
- Qwen 系列模型作者：模型权重与聊天模板，使用前请遵守各自的模型许可证。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。模型权重与 llama.cpp 运行时分别受其原始许可证约束，不包含在本仓库中。
