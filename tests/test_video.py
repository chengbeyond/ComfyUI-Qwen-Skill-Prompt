import importlib
import json
from pathlib import Path
import re
import sys
import types
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

# 在安装Comfy测试桩前注册PNG，避免独立运行时延迟导入受到桩模块影响。
Image.preinit()


PACKAGE = 'qwen_skill_video_test'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[PACKAGE] = package


class VideoNodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        comfy = types.ModuleType('comfy')
        comfy.model_management = Mock()
        folder_paths = types.ModuleType('folder_paths')
        folder_paths.models_dir = 'models'
        latest = types.ModuleType('comfy_api.latest')
        latest.io = types.SimpleNamespace(ComfyNode=object, Custom=lambda name: Mock(),
                                         NodeOutput=lambda *args, **kwargs: (args, kwargs))
        with patch.dict(sys.modules, {'comfy': comfy, 'comfy.model_management': comfy.model_management,
                                      'folder_paths': folder_paths, 'comfy_api.latest': latest}):
            cls.nodes = importlib.import_module(PACKAGE + '.nodes')

    def setUp(self):
        self.server = Mock()
        self.server.chat.return_value = ('整段提示词', {'finish_reason': 'stop'})
        self.factory = patch.object(self.nodes, 'LocalServer').start()
        self.addCleanup(patch.stopall)
        self.factory.return_value.__enter__.return_value = self.server

    def execute(self, count, **overrides):
        args = dict(model=types.SimpleNamespace(projector=Path('mmproj.gguf')),
                    frames=torch.zeros((count, 1, 1, 3)), request='按时间描述动作', reference_roles='', fps=0,
                    max_frames=8, language='中文', max_tokens=2048, seed=7, temperature=0.7, max_image_size=512)
        args.update(overrides)
        output, _ = self.nodes.QwenSkillVideoPromptGenerate.execute(**args)
        return output[0], json.loads(output[1])

    def test_default_mode_samples_whole_video_in_one_generation(self):
        text, info = self.execute(121)
        self.assertEqual(text, '整段提示词')
        self.assertEqual((info['analysis_mode'], info['video_frames'], info['source_frames']), ('sampled', 8, 121))
        self.assertEqual(info['selected_frame_indices'], [0, 17, 34, 51, 69, 86, 103, 120])
        self.server.chat.assert_called_once()
        self.factory.assert_called_once()
        self.factory.return_value.__exit__.assert_called_once()
        final_content = self.server.chat.call_args.args[0][1]['content']
        self.assertEqual(sum(block['type'] == 'image_url' for block in final_content), 8)
        self.assertTrue(any('原视频第 120 帧' in block.get('text', '') for block in final_content))

    def test_zero_interval_samples_requested_count_from_329_frames(self):
        _, info = self.execute(329, max_frames=30, frame_interval_seconds=0)
        self.assertEqual((info['analysis_mode'], info['video_frames']), ('sampled', 30))
        self.server.chat.assert_called_once()
        content = self.server.chat.call_args.args[0][1]['content']
        seen = [int(match.group(1)) for block in content
                if (match := re.search(r'原视频第 (\d+) 帧', block.get('text', '')))]
        self.assertEqual(len(seen), 30)
        self.assertEqual((seen[0], seen[-1]), (0, 328))
        self.assertEqual(seen, info['selected_frame_indices'])

    def test_interval_mode_does_not_reapply_uniform_frame_limit(self):
        _, info = self.execute(300, fps=30, max_frames=8, frame_interval_seconds=1)
        self.assertEqual(info['analysis_mode'], 'interval')
        self.assertEqual(info['frame_interval_seconds'], 1)
        self.assertEqual(info['video_frames'], 11)
        self.assertEqual(info['selected_frame_indices'], list(range(0, 300, 30)) + [299])
        self.server.chat.assert_called_once()
        self.assertEqual(self.server.chat.call_args.kwargs['phase'], '完善提示词')
        messages = self.server.chat.call_args.args[0]
        self.assertIn('未提供截图之间的连续画面', messages[0]['content'])
        self.assertIn('【间隔截图说明】', messages[1]['content'][1]['text'])

    def test_interval_mode_uses_original_times_and_keeps_reference_images(self):
        _, info = self.execute(300, fps=30, frame_interval_seconds=2,
                               references={'image_0': torch.ones((1, 1, 1, 3))}, reference_roles='人物身份')
        content = self.server.chat.call_args.args[0][1]['content']
        labels = [block.get('text', '') for block in content]
        self.assertEqual(info['reference_images'], 1)
        self.assertEqual(info['video_frames'], 6)
        self.assertEqual(sum(block['type'] == 'image_url' for block in content), 7)
        self.assertIn('参考图1：人物身份', labels)
        self.assertIn('视频帧 2/6：原视频约 2.00 秒处', labels)
        self.assertIn('视频帧 6/6：原视频约 9.97 秒处', labels)
        self.server.chat.assert_called_once()

    def test_interval_mode_rejects_zero_fps_and_invalid_intervals_before_loading_model(self):
        for overrides in ({'fps': 0, 'frame_interval_seconds': 1},
                          {'frame_interval_seconds': -1}, {'frame_interval_seconds': float('nan')}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.execute(10, **overrides)
        self.factory.assert_not_called()

    def test_short_video_and_one_frame_use_single_direct_request(self):
        for count in (1, 8):
            with self.subTest(count=count):
                self.server.chat.reset_mock()
                _, info = self.execute(count)
                self.server.chat.assert_called_once()
                self.assertEqual(info['video_frames'], count)
                self.assertEqual(info['selected_frame_indices'], list(range(count)))

    def test_generation_failure_exits_model_context(self):
        self.server.chat.side_effect = RuntimeError('推理失败')
        with self.assertRaisesRegex(RuntimeError, '推理失败'):
            self.execute(10)
        self.factory.return_value.__exit__.assert_called_once()

    def test_removed_summary_statistics_are_not_reported(self):
        for interval in (0, 1):
            with self.subTest(interval=interval):
                _, info = self.execute(121, fps=24, frame_interval_seconds=interval)
                self.assertTrue({'analysis_batches', 'summary_merges', 'analysis_usage', 'analysis_truncated'}.isdisjoint(info))

    def test_conflicting_skill_is_reference_data_and_does_not_override_system_constraints(self):
        conflicting = 'Write all sections in English. Picture 1 is the actual first frame at 0.00 seconds.'
        skill = self.nodes.SkillSelection('example', {'example': object()}, True, '按实际参考图写作')
        with patch.object(self.nodes, 'load_skill', return_value=conflicting):
            self.execute(3, skill=skill, references={'image_0': torch.ones((1, 1, 1, 3))})
        self.server.chat.assert_called_once()
        messages = self.server.chat.call_args.args[0]
        system = messages[0]['content']
        self.assertNotIn(conflicting, system)
        self.assertIn(conflicting, messages[1]['content'][0]['text'])
        self.assertEqual(messages[1]['content'][1]['text'], '按时间描述动作')
        self.assertLess(system.index('【本次任务约束】'), system.index('最终提示词使用中文'))
        self.assertIn('人物参考图不等于首帧或尾帧', system)
        self.assertIn('不能把原视频人物的外貌写成图1的特征', system)
        self.assertIn('本节点未接收音轨', system)
        self.assertTrue(messages[1]['content'][-1]['text'].startswith('【本次实际任务与交付】'))
        self.assertIn('按时间描述动作', messages[1]['content'][-1]['text'])
        self.assertIn('所有自然语言正文必须使用中文', messages[1]['content'][-1]['text'])

    def test_both_sampling_modes_keep_material_binding_without_extra_generation(self):
        for interval in (0, 1):
            with self.subTest(interval=interval):
                self.server.chat.reset_mock()
                self.execute(33, fps=16, frame_interval_seconds=interval,
                             references={'image_0': torch.ones((1, 1, 1, 3))}, reference_roles='人物身份与服装')
                self.server.chat.assert_called_once()
                content = self.server.chat.call_args.args[0][1]['content']
                texts = [block.get('text', '') for block in content]
                mapping = next(text for text in texts if text.startswith('【素材对应】'))
                self.assertIn('图1 / <Picture 1> = 参考图1', mapping)
                self.assertNotIn('<Picture 2>', mapping)
                self.assertIn('同一个视频1 / <Video 1>', mapping)
                self.assertTrue(any(text.startswith('【素材用途复核】') for text in texts))
                self.assertTrue(texts[-1].startswith('【本次实际任务与交付】'))
                self.assertIn('所有自然语言正文必须使用中文', texts[-1])

    def test_video_without_references_keeps_original_system_and_request(self):
        self.execute(65)
        messages = self.server.chat.call_args.args[0]
        self.assertEqual(messages[0]['content'], self.nodes.VIDEO_SYSTEM_PROMPT + '\n\n最终提示词使用中文。')
        self.assertEqual(messages[1]['content'][0]['text'], '按时间描述动作')
        self.assertFalse(any('【本次实际任务与交付】' in block.get('text', '') for block in messages[1]['content']))

    def test_character_replacement_isolates_reference_images_in_both_modes(self):
        for name in self.nodes.CHARACTER_REPLACEMENT_WORKFLOWS:
            skill = self.nodes.SkillSelection(name, {name: object()}, False, '')
            for interval in (0, 1):
                with self.subTest(interval=interval):
                    self.server.chat.reset_mock()
                    with patch.object(self.nodes, 'load_skill', return_value='使用参考图定义目标主体'), \
                         patch.object(self.nodes, 'build_video_content', side_effect=AssertionError('不应编码原演员视频帧')):
                        _, info = self.execute(33, fps=16, frame_interval_seconds=interval, skill=skill,
                                               references={'image_0': torch.ones((1, 1, 1, 3)),
                                                           'image_1': torch.full((1, 1, 1, 3), 0.5)},
                                               reference_roles='人物身份\n服装')
                    self.server.chat.assert_called_once()
                    messages = self.server.chat.call_args.args[0]
                    content = messages[1]['content']
                    labels = [block.get('text', '') for block in content]
                    self.assertEqual(sum(block['type'] == 'image_url' for block in content), 2)
                    self.assertIn('参考图1：人物身份', labels)
                    self.assertIn('参考图2：服装', labels)
                    self.assertFalse(any('视频帧' in text or '【间隔截图说明】' in text for text in labels))
                    self.assertIn('没有提供原视频画面或音轨', messages[0]['content'])
                    self.assertEqual((info['analysis_mode'], info['video_frames'], info['source_frames']),
                                     ('reference_only_edit', 0, 33))
                    self.assertEqual(info['selected_frame_indices'], [])
                    self.assertEqual(info['video_frame_policy'], 'retained_by_h3')

    def test_auto_character_replacement_drops_video_pixels_after_routing(self):
        for name in self.nodes.CHARACTER_REPLACEMENT_WORKFLOWS:
            self.server.chat.reset_mock()
            skill = self.nodes.SkillSelection('auto', {name: types.SimpleNamespace(description='人物替换')}, False, '')
            self.server.chat.side_effect = [(json.dumps({'skill': name}), {}), ('替换提示词', {'finish_reason': 'stop'})]
            with patch.object(self.nodes, 'load_skill', return_value='使用参考图定义目标主体'):
                _, info = self.execute(3, skill=skill, references={'image_0': torch.ones((1, 1, 1, 3))})
            self.assertEqual(self.server.chat.call_count, 2)
            final_content = self.server.chat.call_args.args[0][1]['content']
            self.assertEqual(sum(block['type'] == 'image_url' for block in final_content), 1)
            self.assertEqual((info['selected_skill'], info['analysis_mode']), (name, 'reference_only_edit'))

    def test_character_replacement_without_reference_keeps_video_path(self):
        for name in self.nodes.CHARACTER_REPLACEMENT_WORKFLOWS:
            skill = self.nodes.SkillSelection(name, {name: object()}, False, '')
            with patch.object(self.nodes, 'load_skill', return_value='没有参考图不虚构目标身份'):
                _, info = self.execute(3, skill=skill)
            content = self.server.chat.call_args.args[0][1]['content']
            self.assertEqual(sum(block['type'] == 'image_url' for block in content), 3)
            self.assertEqual((info['analysis_mode'], info['video_frames']), ('sampled', 3))

    def test_auto_other_skill_keeps_video_frames(self):
        skill = self.nodes.SkillSelection('auto', {'other': types.SimpleNamespace(description='其他任务')}, False, '')
        self.server.chat.side_effect = [('{"skill":"other"}', {}), ('视频分析', {'finish_reason': 'stop'})]
        with patch.object(self.nodes, 'load_skill', return_value='描述视频'):
            _, info = self.execute(3, skill=skill, references={'image_0': torch.ones((1, 1, 1, 3))})
        content = self.server.chat.call_args.args[0][1]['content']
        self.assertEqual(sum(block['type'] == 'image_url' for block in content), 4)
        self.assertEqual((info['selected_skill'], info['analysis_mode']), ('other', 'sampled'))


if __name__ == '__main__':
    unittest.main()
