"""使用现有 GGUF 验证文本、Skill 自动选择和两张独立参考图片。"""

import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch


PLUGIN = Path(__file__).resolve().parents[1]
COMFY_ROOT = PLUGIN.parents[1]
sys.path.insert(0, str(COMFY_ROOT))
spec = importlib.util.spec_from_file_location('qwen_skill_smoke', PLUGIN / '__init__.py', submodule_search_locations=[str(PLUGIN)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
from qwen_skill_smoke.runtime import LocalServer, ModelSettings, resolve_executable
from qwen_skill_smoke.media import build_user_content
from qwen_skill_smoke.skills import discover_skills, load_skill, routing_selection


def main():
    model_root = COMFY_ROOT / 'models' / 'LLM' / 'Qwen3.8'
    model = next(path for path in model_root.glob('*.gguf') if 'mmproj' not in path.name.lower())
    settings = ModelSettings(model, model_root / 'mmproj-F16.gguf', resolve_executable(''), 16384)
    started = time.monotonic()
    with LocalServer(settings) as server:
        print(f'模型与视觉投影已就绪，用时 {time.monotonic() - started:.1f} 秒', flush=True)
        text, usage = server.chat([{'role': 'system', 'content': '用中文回答，不输出思考过程。'}, {'role': 'user', 'content': '只写一句关于雨后森林的图像生成提示词。'}], 128, 7)
        print(json.dumps({'text_test': text, 'usage': usage}, ensure_ascii=False), flush=True)
        assert text.strip(), '文本推理未输出内容'

        catalog = discover_skills()
        candidates = {key: value for key, value in catalog.items() if key in {'gam-pic-prompt', 'gam-video-prompt', 'yue2-music'}}
        routed, _ = server.chat([
            {'role': 'system', 'content': '根据需求选择一个Skill，只输出JSON，例如 {"skill":"gam-pic-prompt"}。'},
            {'role': 'user', 'content': json.dumps({'request': '为原创游戏角色编写自然语言图像提示词', 'skills': [{'skill': key, 'description': item.description} for key, item in candidates.items()]}, ensure_ascii=False)},
        ], 64, 7, 0)
        selected = routing_selection(routed, candidates)
        assert selected == 'gam-pic-prompt', f'自动技能选择结果不符：{selected}'
        skill_result, _ = server.chat([
            {'role': 'system', 'content': load_skill(candidates[selected]) + '\n请直接输出最终提示词，不提问。'},
            {'role': 'user', 'content': '为一位持剑的森林精灵游戏角色写三句中文图像提示词，用于角色立绘，正面全身，背景简洁。'},
        ], 256, 7)
        print(json.dumps({'selected_skill': selected, 'skill_result': skill_result}, ensure_ascii=False), flush=True)

        red = Image.new('RGB', (256, 256), 'white')
        ImageDraw.Draw(red).rectangle((48, 48, 208, 208), fill='red')
        blue = Image.new('RGB', (256, 256), 'white')
        ImageDraw.Draw(blue).ellipse((48, 48, 208, 208), fill='blue')
        images = {'image_0': torch.from_numpy(np.asarray(red).copy()).float().unsqueeze(0) / 255, 'image_1': torch.from_numpy(np.asarray(blue).copy()).float().unsqueeze(0) / 255}
        content = build_user_content('分别说出图片1和图片2中的形状和颜色，一张图片一句，不混淆顺序。', images, '第一张参考图\n第二张参考图')
        result, usage = server.chat([{'role': 'system', 'content': '准确识别实际提供的两张图片，用中文简洁回答。'}, {'role': 'user', 'content': content}], 128, 7)
        print(json.dumps({'two_image_test': result, 'usage': usage}, ensure_ascii=False), flush=True)
        assert '红' in result and '蓝' in result, f'未能识别两张独立图片：{result}'
        assert ('方' in result or '矩形' in result) and '圆' in result, f'形状识别不符：{result}'
    print(f'全部烟雾测试通过，模型进程已释放，总用时 {time.monotonic() - started:.1f} 秒', flush=True)


if __name__ == '__main__':
    main()
