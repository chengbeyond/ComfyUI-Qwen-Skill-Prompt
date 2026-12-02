"""使用示例工作流的本地模型，验证均匀抽帧或按秒截图、最终生成和模型释放。"""

import importlib.util
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch


PLUGIN = Path(__file__).resolve().parents[1]
COMFY_ROOT = PLUGIN.parents[1]
sys.path.insert(0, str(COMFY_ROOT))
spec = importlib.util.spec_from_file_location('qwen_skill_video_smoke', PLUGIN / '__init__.py', submodule_search_locations=[str(PLUGIN)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
from qwen_skill_video_smoke.nodes import QwenSkillModelLoader, QwenSkillPromptGenerate, QwenSkillVideoPromptGenerate
from qwen_skill_video_smoke.media import frame_indices, time_frame_indices


def main(frame_interval_seconds=0.0):
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    inputs = {item.id: item for item in QwenSkillVideoPromptGenerate.define_schema().inputs}
    assert 'full_video_analysis' not in inputs
    assert inputs['frame_interval_seconds'].default == 0
    assert inputs['frame_interval_seconds'].optional
    assert 'full_video_analysis' not in {item.id for item in QwenSkillPromptGenerate.define_schema().inputs}
    graph = json.loads(next((PLUGIN / 'examples').glob('*.json')).read_text(encoding='utf-8'))
    values = next(node['widgets_values'] for node in graph['nodes'] if node['type'] == 'QwenSkillModelLoader')
    model = QwenSkillModelLoader.execute(*values).result[0]
    pixels = []
    for index in range(65):
        image = Image.new('RGB', (192, 192), 'white')
        draw = ImageDraw.Draw(image)
        if index < 32:
            draw.rectangle((40, 40, 152, 152), fill='red')
        else:
            draw.ellipse((40, 40, 152, 152), fill='blue')
        pixels.append(np.asarray(image).copy())
    frames = torch.from_numpy(np.stack(pixels)).float() / 255
    started = time.monotonic()
    output = QwenSkillVideoPromptGenerate.execute(
        model=model, frames=frames, request='按时间顺序简洁描述视频中几何图形的颜色与形状变化，覆盖开头和结尾，不添加人物。',
        reference_roles='', fps=24, max_frames=8, language='中文', max_tokens=512, seed=7,
        temperature=0.0, max_image_size=192,
        frame_interval_seconds=frame_interval_seconds,
    )
    prompt, raw_info = output.result
    info = json.loads(raw_info)
    assert info['source_frames'] == 65
    if frame_interval_seconds > 0:
        assert info['analysis_mode'] == 'interval'
        expected_indices = time_frame_indices(65, 24, frame_interval_seconds)
        assert info['selected_frame_indices'] == expected_indices
        assert info['video_frames'] == len(expected_indices)
    else:
        assert info['analysis_mode'] == 'sampled'
        assert info['selected_frame_indices'] == frame_indices(65, 8)
        assert info['video_frames'] == 8
    assert {'analysis_batches', 'summary_merges', 'analysis_usage', 'analysis_truncated'}.isdisjoint(info)
    assert info['model_released'] is True
    assert '红' in prompt and '蓝' in prompt, f'最终汇总未包含开头与结尾的颜色：{prompt}'
    assert prompt.index('红') < prompt.index('蓝'), f'最终汇总未按时间顺序描述：{prompt}'
    assert not any(word in prompt for word in ('平滑', '变形', '渐变', '逐渐')), f'把直接切换臆写成连续变化：{prompt}'
    result = {'prompt': prompt, 'info': info, 'elapsed_seconds': round(time.monotonic() - started, 1)}
    destination = PLUGIN / 'runtime' / ('verify_video_interval_smoke.json' if frame_interval_seconds else 'verify_video_sampled_smoke.json')
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    print('真实视频分析测试通过。', flush=True)


if __name__ == '__main__':
    main()
