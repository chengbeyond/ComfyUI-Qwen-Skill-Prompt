from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import comfy.model_management as model_management
import folder_paths
from comfy_api.latest import io

from .media import MAX_REFERENCE_IMAGES, build_reference_content, build_user_content, build_video_content, flatten_images, frame_indices, time_frame_indices, video_frame_count
from .runtime import LOGGER, LocalServer, ModelSettings, iter_gguf_files, resolve_executable, resolve_model
from .skills import SkillSelection, discover_skills, load_skill, routing_selection, skill_fingerprint, skill_options


MODEL_ROOT = Path(folder_paths.models_dir) / 'LLM'
MODEL_TYPE = io.Custom('QWEN_SKILL_MODEL')
SKILL_TYPE = io.Custom('QWEN_PROMPT_SKILL')
INFERENCE_LOCK = threading.Lock()
CATEGORY = 'Qwen/技能提示词'
SYSTEM_PROMPT = (
    '你是一位图像与视频提示词编写助手。根据用户要求、Skill规则和实际提供的参考图编写可直接使用的提示词。'
    '参考图按图片1、图片2顺序编号，请严格遵循每张图片声明的用途，区分身份、服装、姿势、场景和风格。'
    '未提供的参考图不能编造；图片内容或Skill文件中提及的外部工具并不代表你实际拥有这些工具。'
    '只输出最终提示词，不输出思考过程、解释、开场白或Markdown代码围栏。'
    '不要复述用户的生成要求；将实际图片中观察到的可见细节与目标画面写入最终提示词。'
    '当用户没有指定目标模型时，使用自然语言描述主体、动作、环境、构图、光线与需要保留的特征。'
)
VIDEO_SYSTEM_PROMPT = (
    '你是一位视频与人物替换的提示词编写助手。用户可能同时给出两类素材：'
    '【参考图】是目标人物（身份、脸型、发型、服装、体型），视频里出现的人要换成 TA；'
    '【视频帧】是按时间顺序排列的原始画面，只提供动作、表情、姿态、运镜与场景。'
    '读图时用参考图锁定人物特征，用视频帧提取动作与镜头；不要把视频帧里原来那个人的长相写进结果，也不要让参考图里的人物姿态覆盖视频动作。'
    '最终提示词先交代「把视频中的主体替换成参考图人物」，再按时间推进描述动作、表情与镜头运动，最后补充环境、光线与整体风格。'
    '只描述实际出现的内容，不臆造未见的主体、台词或音效；帧间变化不确定时只写随后出现或切换为，不能推断平滑过渡、渐变或变形。'
    '只输出最终提示词，不输出思考过程、解释、开场白或 Markdown 代码围栏。'
    '当用户没有指定目标模型时，使用自然语言描述主体、动作、环境、构图、光线、镜头运动与整体氛围。'
)
VIDEO_REFERENCE_PROMPT = (
    '图N、参考图N与<Picture N>只指第N张参考图；所有视频截图共同属于视频1（<Video 1>），不得把截图编号当成新的参考图编号。'
    '人物替换的方向是：视频1中原人物的位置由图中目标人物占据，目标人物从头到尾保持参考图所指定的五官、脸型、发型及服装，完成视频1中的动作。'
    '严格按用户要求和逐图用途决定保留哪些属性，不能把原视频人物的外貌写成图1的特征，不能把替换写成两个人逐渐变成彼此。'
    '人物参考图不等于首帧或尾帧；用户未明确指定时，不套用I2VA、FL2VA或L2VA的首尾帧对齐模板。'
    '若Skill区分基础生视频和全参考/视频编辑模式，人物替换应使用后者，并明确目标身份来自图、动作与场景来自视频。'
    '抽取的截图不等于独立镜头；只有可见证据表明切镜时才拆分镜头，连续画面不能按截图数量编造剪辑。'
    '本节点未接收音轨，不能声称听到了对白、笑声或音乐；用户没有要求设计声音时，不照搬Skill示例补写音效与配乐。'
)
CHARACTER_REPLACEMENT_SKILL = 'h3-character-replacement'
CHARACTER_REPLACEMENT_WORKFLOWS = {
    CHARACTER_REPLACEMENT_SKILL: 'native_ref2va',
    'h3-character-replacement-remake': 'feihou_remake',
}
CHARACTER_REPLACEMENT_PATH_PROMPTS = {
    'native_ref2va': (
        '本次提示词用于轻量H3原生Ref2VA工作流，使用[video editing + reference generation]，'
        '<Video 1>: partially_preserved，并明确目标原身份属于编辑范围；每张实际使用的<Picture N>: attribute_transfer。'
        '不要把历史要求中的Remake字样当作下游已启用Remake，不输出Remake专用保留模板或运行配置。'
    ),
    'feihou_remake': (
        '本次提示词用于FeiHou Remake工作流，使用[video editing + character replacement]，'
        '<Video 1> (source video editing): fully_preserved后立即限定只保留场景、镜头、表演等，'
        '明确目标原身份属于编辑范围；<Picture N>: reference。不要声称已检查下游开关或模糊状态。'
    ),
}
CHARACTER_REPLACEMENT_SYSTEM_PROMPT = (
    '你是MiniMax H3人物替换提示词助手。本次只向你提供目标参考图，没有提供原视频画面或音轨。'
    '参考图N对应<Picture N>，先按用户明确的替换范围决定要迁移的属性，再按逐图用途确定其来源；看不清的部位由参考图约束，不猜测。'
    '用户明确的局部替换范围优先于宽泛的图卡用途：只换脸时仅描述参考图面部，所有段落均不描述或迁移参考发型、衣服和配饰，原发型与原服装保持不变；'
    '只换脸时直接用“目标面部身份来自<Picture N>”绑定身份，不枚举参考人物的外观特征，避免把整个人物描述带入局部替换。'
    '换脸和发型时仅增加参考头发，仍不描述参考衣服；只有要求替换服装时才描述对应服装图的可见款式。不能用“若一致则融合”之类条件覆盖保留要求。'
    '整人替换时，subject_definitions先绑定面部身份并写少量清晰可见的面部或发型特征，再写可见服装；不能仅描写衣服。'
    '原演员的面部身份以及要求修改的发型、服装必须明确写为编辑范围，不在原视频保留范围内。'
    '排除旧外貌时只写“原面部身份、原发型、原服装”，不要把参考图的目标发色或衣服误写成原演员的特征。'
    '参考图的手机、自拍动作和静态笑容不是身份属性，连subject_definitions也不要写入；只看见上身时写可见上衣，不猜裙装或下装。'
    'subject_definitions不写年龄、神态、表情或动作，明确每个目标的面部身份来自实际<Picture N>；主体标签始终写成<Subject N>。'
    '先在内部按本次要求确定修改属性与保留属性，所有段落保持同一分工；要求图1提供身份和发型、图2提供服装时，这些均为修改属性，不能在summary或其他段落又写保留原发型、原服装。'
    '下游H3会直接接收待编辑视频<Video 1>，所以这里只编写人物外貌替换差异，'
    '目标人物在原视频的位置逐帧沿用原动作、表情、视线、手部位置、物体交互、场景、构图和剪辑。'
    '没有观察过原视频，不编造它的场景、演员外貌、配饰或动作时序，不把图片背景或姿势当成视频内容。'
    '按用户要求和Skill结构直接输出最终提示词，不输出解释、思考过程或代码围栏。'
)


def model_names(projector: bool) -> list[str]:
    return sorted(
        path.relative_to(MODEL_ROOT).as_posix()
        for path in iter_gguf_files(MODEL_ROOT)
        if ('mmproj' in path.name.lower()) == projector
    )


def canonical_model_name(name: str) -> str:
    # 首版工作流保存的是 Qwen3.8 目录内的裸文件名。
    if '/' not in name and '\\' not in name and not (MODEL_ROOT / name).is_file():
        legacy = MODEL_ROOT / 'Qwen3.8' / name
        if legacy.is_file():
            return legacy.relative_to(MODEL_ROOT).as_posix()
    return name


def validate_generation(max_tokens: int, temperature: float) -> None:
    if max_tokens <= 0 or temperature < 0:
        raise ValueError('最大生成长度必须为正数，温度不能为负数。')


def run_skill_prompt(model, content, routing_payload, skill, system_prompt, language, max_tokens, seed, temperature, media_note, replacement_content=None):
    """复用一次模型加载完成路由和最终生成，结束后释放模型。"""
    LOGGER.info('[Qwen提示词] 等待推理任务调度')
    with INFERENCE_LOCK:
        model_management.throw_exception_if_processing_interrupted()
        LOGGER.info('[Qwen提示词] [2/5] 释放 ComfyUI 模型缓存，准备加载本地模型')
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        with LocalServer(model, model_management.throw_exception_if_processing_interrupted) as server:
            LOGGER.info('[Qwen提示词] [3/5] 选择并读取 Skill 规则')
            selected = 'none' if skill is None else skill.selected
            routing_usage = {}
            if selected == 'auto':
                if skill.catalog:
                    LOGGER.info('[Qwen提示词] 正在从 %d 个候选 Skill 中自动选择', len(skill.catalog))
                    options = [{'skill': key, 'description': spec.description} for key, spec in skill.catalog.items()]
                    router_messages = [
                        {'role': 'system', 'content': '从候选 Skill 中选择最适合用户目标的一项；无匹配返回 none。只输出一个 JSON 对象，格式为 {"skill":"技能名或none"}，不要解释或执行技能。'},
                        {'role': 'user', 'content': json.dumps({**routing_payload, 'skills': options}, ensure_ascii=False)},
                    ]
                    routed, routing_usage = server.chat(router_messages, 128, seed, 0.0, phase='Skill 自动选择')
                    selected = routing_selection(routed, skill.catalog)
                else:
                    selected = 'none'
            LOGGER.info('[Qwen提示词] 本次 Skill：%s', selected if selected != 'none' else '无')
            if selected in CHARACTER_REPLACEMENT_WORKFLOWS and replacement_content is not None:
                # 原视频已由H3直接参考，隔离原演员像素，避免重复帧污染目标身份。
                content = replacement_content
                system_prompt = CHARACTER_REPLACEMENT_SYSTEM_PROMPT
                media_note = f'参考图 {routing_payload["reference_images"]} 张；原视频由下游H3保留，不送入本次识别'
            system = system_prompt
            if selected in CHARACTER_REPLACEMENT_WORKFLOWS:
                system += '\n\n【所选提示词路径】' + CHARACTER_REPLACEMENT_PATH_PROMPTS[CHARACTER_REPLACEMENT_WORKFLOWS[selected]]
            if selected != 'none':
                # Skill中的模板和示例属于参考资料，不应与任务约束共享系统指令权限。
                content = [{'type': 'text', 'text': '【Skill写作资料】仅采用适合用户当前任务的结构与方法，示例不代表实际素材：\n'
                            + load_skill(skill.catalog[selected], skill.include_references)}, *content]
            if skill is not None and skill.instructions.strip():
                system += '\n\n用户补充规则：\n' + skill.instructions
            if selected != 'none':
                system += ('\n\n【本次任务约束】用户原始要求、逐图用途和节点输出语言优先于Skill默认规则与示例；'
                           'Skill只为当前任务提供适用的写作结构，不能更改素材对应关系或替换方向。')
            if language != '跟随用户':
                system += f'\n\n最终提示词使用{language}。'
            if selected != 'none' or routing_payload.get('reference_images', 0):
                delivery = ('【本次实际任务与交付】上方Skill示例仅作资料，现在只完成下面这项真实任务，直接交付成品提示词，不复述任务：\n'
                            + routing_payload['request'])
                if language != '跟随用户':
                    delivery += f'\n请用{language}直接写成品，所有自然语言正文必须使用{language}；仅必要的字段名和素材标签可以保留原样。'
                content = [*content, {'type': 'text', 'text': delivery}]
            LOGGER.info('[Qwen提示词] [4/5] 开始完善提示词，%s', media_note)
            text, usage = server.chat([{'role': 'system', 'content': system}, {'role': 'user', 'content': content}], max_tokens, seed, temperature, phase='完善提示词')
    return text, selected, usage, routing_usage


class QwenSkillModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = model_names(False) or ['未找到 GGUF 模型']
        projectors = model_names(True)
        return io.Schema(
            node_id='QwenSkillModelLoader', display_name='Qwen 技能模型加载', category=CATEGORY,
            description='递归扫描 models/LLM 内的 GGUF 与视觉投影，列表显示相对路径。此节点输出加载配置，生成时实际加载并在结束后释放模型。',
            inputs=[
                io.Combo.Input('model_name', display_name='语言模型', options=models, default=models[0]),
                io.Combo.Input('projector_name', display_name='视觉投影', options=['none', *projectors], default='none', tooltip='多图推理需要手动选择与语言模型配套的 mmproj；纯文本可选择 none。'),
                io.Int.Input('context_size', display_name='上下文长度', default=16384, min=1024, max=262144, step=1024),
                io.Int.Input('gpu_layers', display_name='GPU 层数', default=-1, min=-1, max=999, tooltip='-1 自动分配，0 纯 CPU；显存不足时可手动降低。'),
                io.Int.Input('reserve_vram_mb', display_name='预留显存 MiB', default=2048, min=0, max=32768, step=256, advanced=True, tooltip='自动分层时给视觉投影及图像计算留出显存；投影不计入 llama.cpp 的 fit 估算。'),
                io.Boolean.Input('vision_on_gpu', display_name='视觉投影使用 GPU', default=True, advanced=True),
                io.String.Input('server_path', display_name='llama-server 路径', default='', advanced=True, tooltip='留空使用安装器选择的插件私有运行时后端。'),
            ],
            outputs=[MODEL_TYPE.Output(display_name='Qwen 模型')],
        )

    @classmethod
    def validate_inputs(cls, model_name, projector_name):
        if canonical_model_name(model_name) not in model_names(False):
            return f'未找到语言模型：{model_name}。请将 GGUF 放入 models/LLM 或其子目录并刷新列表。'
        if projector_name != 'none' and canonical_model_name(projector_name) not in model_names(True):
            return f'未找到视觉投影：{projector_name}。请检查配套 mmproj 文件并刷新列表。'
        return True

    @classmethod
    def execute(cls, model_name, projector_name, context_size, gpu_layers, reserve_vram_mb, vision_on_gpu, server_path):
        model = resolve_model(MODEL_ROOT, canonical_model_name(model_name))
        projector = None if projector_name == 'none' else resolve_model(MODEL_ROOT, canonical_model_name(projector_name))
        if context_size <= 0 or reserve_vram_mb < 0 or gpu_layers < -1:
            raise ValueError('上下文长度必须为正数，预留显存不能为负，GPU 层数需为 -1 或非负整数。')
        return io.NodeOutput(ModelSettings(model, projector, resolve_executable(server_path), context_size, gpu_layers, reserve_vram_mb, vision_on_gpu))


class QwenPromptSkillLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='QwenPromptSkillLoader', display_name='Qwen 提示词 Skill 加载', category=CATEGORY,
            description='读取本机 SKILL.md 作为提示词规则。auto 由 Qwen 按需求选择，none 只使用补充规则。不会执行技能脚本。',
            inputs=[
                io.Combo.Input('skill_name', display_name='Skill', options=skill_options(), default='auto'),
                io.Boolean.Input('include_references', display_name='附带 references 资料', default=False, tooltip='启用后载入技能 references 内的文本；较长资料会占用上下文。'),
                io.String.Input('extra_directory', display_name='附加技能目录', default='', tooltip='填写包含多个技能子目录的本地目录。新增目录中的技能可在 auto 模式选择；加入插件 skills 目录的技能刷新页面后进入下拉列表。'),
                io.String.Input('instructions', display_name='补充规则', default='', multiline=True),
            ],
            outputs=[SKILL_TYPE.Output(display_name='Skill 规则')],
        )

    @classmethod
    def fingerprint_inputs(cls, skill_name, include_references, extra_directory, instructions):
        return skill_fingerprint(skill_name, include_references, extra_directory)

    @classmethod
    def execute(cls, skill_name, include_references, extra_directory, instructions):
        catalog = discover_skills(extra_directory)
        if skill_name not in {'none', 'auto'} and skill_name not in catalog:
            raise ValueError(f'Skill 不存在：{skill_name}。请检查技能目录并刷新节点列表。')
        return io.NodeOutput(SkillSelection(skill_name, catalog, include_references, instructions))


class QwenSkillPromptGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='QwenSkillPromptGenerate', display_name='Qwen Skill 多图提示词生成', category=CATEGORY,
            description='根据用户文字、Skill 和最多十张有序参考图完善 STRING 提示词；支持纯文本及图片批次，执行后释放模型。',
            is_output_node=True,
            inputs=[
                MODEL_TYPE.Input('model', display_name='Qwen 模型'),
                io.String.Input('request', display_name='原始提示词／生成要求', multiline=True, dynamic_prompts=True, default='结合参考图完善下面的想法，编写一段可直接用于 Qwen Image 的图像生成提示词。'),
                io.String.Input('reference_roles', display_name='参考图用途', multiline=True, default='人物身份\n服装\n姿势', tooltip='每行对应一张实际参考图，顺序与输入口及批次顺序一致。空行或缺少的行按普通参考图处理。'),
                io.Combo.Input('language', display_name='输出语言', options=['中文', '英文', '跟随用户'], default='中文'),
                io.Int.Input('max_tokens', display_name='最大生成长度', default=2048, min=64, max=32768, step=64),
                io.Int.Input('seed', display_name='种子', default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Float.Input('temperature', display_name='温度', default=0.7, min=0.0, max=2.0, step=0.05, advanced=True),
                io.Int.Input('max_image_size', display_name='参考图最长边', default=768, min=0, max=4096, step=64, advanced=True, tooltip='只按比例缩小，不拼图。0 保留原始大小。'),
                SKILL_TYPE.Input('skill', display_name='Skill 规则', optional=True),
                io.Autogrow.Input('images', optional=True, display_name='参考图片（最多10张）', template=io.Autogrow.TemplatePrefix(io.Image.Input('image'), prefix='image_', min=0, max=MAX_REFERENCE_IMAGES)),
            ],
            outputs=[io.String.Output('prompt', display_name='提示词'), io.String.Output('info', display_name='执行信息')],
        )

    @classmethod
    def execute(cls, model, request, reference_roles, language, max_tokens, seed, temperature, max_image_size, skill=None, images=None):
        started = time.monotonic()
        LOGGER.info('[Qwen提示词] [1/5] 准备用户要求与参考图片')
        content = build_user_content(request, images, reference_roles, max_image_size)
        image_count = sum(item['type'] == 'image_url' for item in content)
        LOGGER.info('[Qwen提示词] 参考图处理完成：%d 张，用时 %.1f 秒', image_count, time.monotonic() - started)
        if image_count and model.projector is None:
            raise ValueError('已连接参考图片，请在模型加载节点选择配套的 mmproj 视觉投影。')
        validate_generation(max_tokens, temperature)
        text, selected, usage, routing_usage = run_skill_prompt(
            model, content,
            routing_payload={'request': request, 'image_count': image_count, 'reference_roles': reference_roles},
            skill=skill, system_prompt=SYSTEM_PROMPT, language=language,
            max_tokens=max_tokens, seed=seed, temperature=temperature,
            media_note=f'参考图 {image_count} 张',
        )
        LOGGER.info('[Qwen提示词] [5/5] 完成，输出 %d 个字符，模型已释放，总用时 %.1f 秒', len(text), time.monotonic() - started)
        info = json.dumps({'selected_skill': selected, 'reference_images': image_count, 'usage': usage, 'routing_usage': routing_usage, 'model_released': True}, ensure_ascii=False, indent=2)
        return io.NodeOutput(text, info, ui={'text': [text], 'qwen_info': [info]})


class QwenSkillVideoPromptGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='QwenSkillVideoPromptGenerate', display_name='Qwen Skill 视频提示词生成', category=CATEGORY,
            description='沿整段视频均匀抽帧，或按指定秒数间隔截取画面；结合参考图与Skill直接生成提示词，执行后释放模型。',
            is_output_node=True,
            inputs=[
                MODEL_TYPE.Input('model', display_name='Qwen 模型'),
                io.Image.Input('frames', display_name='视频帧序列'),
                # min=0 时节点固定带一个 image_0 可连，再多就点 + 加口
                io.Autogrow.Input('references', optional=True, display_name='参考图片（最多10张）', template=io.Autogrow.TemplatePrefix(io.Image.Input('image'), prefix='image_', min=0, max=MAX_REFERENCE_IMAGES)),
                io.String.Input('request', display_name='原始提示词／生成要求', multiline=True, dynamic_prompts=True, default='把视频里的人物替换成参考图中的人物，写一段可直接用于视频生成的提示词。'),
                io.String.Input('reference_roles', display_name='参考图用途', multiline=True, default='人物身份\n服装', tooltip='每行对应一张参考图，顺序与实际图片一致。空行或缺少的行按普通参考图处理。'),
                io.Float.Input('fps', display_name='源视频帧率', default=24.0, min=0.0, max=240.0, step=0.5, tooltip='填写实际传入序列的有效帧率，用于按秒抽帧和时间标签。0仅适用于未启用按秒抽帧时。'),
                io.Int.Input('max_frames', display_name='均匀抽样帧数', default=8, min=1, max=64, tooltip='抽帧间隔为0时，沿整段视频均匀选取至多此数量的画面。按秒抽帧不受此数值限制。'),
                io.Combo.Input('language', display_name='输出语言', options=['中文', '英文', '跟随用户'], default='中文'),
                io.Int.Input('max_tokens', display_name='最大生成长度', default=2048, min=64, max=32768, step=64),
                io.Int.Input('seed', display_name='种子', default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Float.Input('temperature', display_name='温度', default=0.7, min=0.0, max=2.0, step=0.05, advanced=True),
                io.Int.Input('max_image_size', display_name='单帧最长边', default=512, min=0, max=4096, step=64, advanced=True, tooltip='参考图与视频帧都按这个上限等比缩小，不拼图。0 保留原始大小；帧多时调小可省上下文。'),
                SKILL_TYPE.Input('skill', display_name='Skill 规则', optional=True),
                io.Float.Input('frame_interval_seconds', display_name='抽帧间隔（秒，0为均匀抽帧）', default=0.0, min=0.0, max=3600.0, step=0.1, optional=True, tooltip='0按均匀抽样帧数选图；1表示每隔1秒取一张，2表示每隔2秒取一张，额外保留首尾。截图直接联合分析；视频很长时应增大间隔以控制上下文。'),
            ],
            outputs=[io.String.Output('prompt', display_name='提示词'), io.String.Output('info', display_name='执行信息')],
        )

    @classmethod
    def execute(cls, model, frames, request, reference_roles, fps, max_frames, language, max_tokens, seed, temperature, max_image_size, references=None, skill=None, frame_interval_seconds=0.0):
        started = time.monotonic()
        LOGGER.info('[Qwen提示词] [1/5] 准备视频帧')
        if model.projector is None:
            raise ValueError('视频帧识别需要视觉投影，请在模型加载节点选择配套的 mmproj 视觉投影。')
        validate_generation(max_tokens, temperature)
        if (frame_interval_seconds == 0 and max_frames <= 0) or fps < 0 or max_image_size < 0:
            raise ValueError('均匀抽样帧数必须为正数，帧率和单帧最长边不能为负数。')
        references = flatten_images(references)
        total_frames = video_frame_count(frames)
        analysis_info = {'analysis_mode': 'sampled'}
        if frame_interval_seconds != 0:
            indices = time_frame_indices(total_frames, fps, frame_interval_seconds)
            analysis_info.update(analysis_mode='interval', frame_interval_seconds=frame_interval_seconds)
        else:
            indices = frame_indices(total_frames, max_frames)
        video_frames = len(indices)
        analysis_info['selected_frame_indices'] = indices
        replacement_content = None
        if references and skill is not None and (skill.selected in CHARACTER_REPLACEMENT_WORKFLOWS or skill.selected == 'auto'):
            replacement_content = build_reference_content(request, references, reference_roles, max_image_size)
        if replacement_content is not None and skill.selected in CHARACTER_REPLACEMENT_WORKFLOWS:
            content = list(replacement_content)
        else:
            content = build_video_content(request, frames, indices, fps, max_image_size, references, reference_roles)
        system_prompt = VIDEO_SYSTEM_PROMPT
        if references:
            system_prompt += '\n\n' + VIDEO_REFERENCE_PROMPT
        if frame_interval_seconds != 0:
            sampling_note = (
                f'本次是每隔 {frame_interval_seconds:g} 秒取得的离散截图，另补尾帧，未提供截图之间的连续画面。'
                '截图只能证明对应时刻的可见状态；不能据此推断平滑过渡、渐变、形状变形或其他未见的中间动作。'
                '中间过程不明时用“起初画面为……随后画面显示……”描述先后状态，不补写变化过程。'
            )
            content.insert(1, {'type': 'text', 'text': '【间隔截图说明】' + sampling_note})
            system_prompt += '\n\n' + sampling_note
            LOGGER.info('[Qwen提示词] 按秒抽帧：每隔 %.3f 秒，选中 %d/%d 帧（保留首尾），直接联合分析',
                        frame_interval_seconds, video_frames, total_frames)
        text, selected, usage, routing_usage = run_skill_prompt(
            model, content,
            routing_payload={'request': request, 'reference_images': len(references), 'reference_roles': reference_roles,
                             'frame_count': video_frames, 'total_frames': total_frames},
            skill=skill, system_prompt=system_prompt, language=language,
            max_tokens=max_tokens, seed=seed, temperature=temperature,
            media_note=f'参考图 {len(references)} 张、视频帧 {video_frames} 张（输入 {total_frames} 帧）',
            replacement_content=replacement_content,
        )
        if selected in CHARACTER_REPLACEMENT_WORKFLOWS and replacement_content is not None:
            video_frames = 0
            analysis_info = {'analysis_mode': 'reference_only_edit', 'selected_frame_indices': [],
                             'video_frame_policy': 'retained_by_h3'}
        if selected in CHARACTER_REPLACEMENT_WORKFLOWS:
            # 记录提示词的目标路径，不代表检测或修改了下游工作流。
            analysis_info['prompt_workflow'] = CHARACTER_REPLACEMENT_WORKFLOWS[selected]
        LOGGER.info('[Qwen提示词] [5/5] 完成，输出 %d 个字符，模型已释放，总用时 %.1f 秒', len(text), time.monotonic() - started)
        info = json.dumps({'selected_skill': selected, 'reference_images': len(references), 'video_frames': video_frames, 'source_frames': total_frames, 'usage': usage, 'routing_usage': routing_usage, 'model_released': True, **analysis_info}, ensure_ascii=False, indent=2)
        return io.NodeOutput(text, info, ui={'text': [text], 'qwen_info': [info]})
