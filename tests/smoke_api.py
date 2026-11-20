"""通过独立 ComfyUI 实例验证三个节点与动态多图输入的实际执行。"""

import json
import time
import urllib.request


BASE = 'http://127.0.0.1:8189'


def main():
    graph = {
        '1': {'class_type': 'QwenSkillModelLoader', 'inputs': {'model_name': 'Qwen3.8/qwen3.8-27b-abliterated-3.69bpw-12GB-MTP.gguf', 'projector_name': 'Qwen3.8/mmproj-F16.gguf', 'context_size': 16384, 'gpu_layers': -1, 'reserve_vram_mb': 2048, 'vision_on_gpu': True, 'server_path': ''}},
        '2': {'class_type': 'QwenPromptSkillLoader', 'inputs': {'skill_name': 'auto', 'include_references': False, 'extra_directory': '', 'instructions': '只输出三句话的最终图像提示词，必须说明两张参考图分别使用什么颜色，不要提问。'}},
        '3': {'class_type': 'QwenSkillPromptGenerate', 'inputs': {'model': ['1', 0], 'skill': ['2', 0], 'request': '为原创游戏角色编写自然语言图像提示词：一位正面全身的森林精灵，长袍主色取自图片1，佩剑和腰带装饰色取自图片2，简洁纯色背景，2D手绘游戏角色立绘。', 'reference_roles': '长袍的颜色参考\n佩剑和腰带装饰的颜色参考', 'language': '中文', 'max_tokens': 512, 'seed': 7, 'temperature': 0.7, 'max_image_size': 768, 'images.image_0': ['4', 0], 'images.image_1': ['5', 0]}},
        '4': {'class_type': 'EmptyImage', 'inputs': {'width': 256, 'height': 256, 'batch_size': 1, 'color': 0xFF0000}},
        '5': {'class_type': 'EmptyImage', 'inputs': {'width': 256, 'height': 256, 'batch_size': 1, 'color': 0x0000FF}},
    }
    request = urllib.request.Request(BASE + '/prompt', json.dumps({'prompt': graph}).encode('utf-8'), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request) as response:
        queued = json.load(response)
    print(json.dumps({'queued': queued}, ensure_ascii=False), flush=True)
    prompt_id = queued['prompt_id']
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        with urllib.request.urlopen(BASE + '/history/' + prompt_id) as response:
            history = json.load(response)
        if prompt_id in history:
            result = history[prompt_id]
            print(json.dumps({'status': result['status'], 'outputs': result['outputs']}, ensure_ascii=False), flush=True)
            assert result['status']['status_str'] == 'success', 'ComfyUI 图执行失败'
            text = '\n'.join(result['outputs']['3']['text'])
            info = json.loads(result['outputs']['3']['qwen_info'][0])
            assert info['reference_images'] == 2, f'动态图片口未接收两张参考图：{info}'
            assert info['selected_skill'] == 'gam-pic-prompt', f'自动 Skill 选择不符：{info}'
            assert '红' in text and '蓝' in text, f'提示词未保留两张图的颜色：{text}'
            print('三个节点与动态多图输入的实际 ComfyUI API 测试通过。', flush=True)
            return
        time.sleep(0.5)
    raise TimeoutError('ComfyUI API 测试超时')


if __name__ == '__main__':
    main()
