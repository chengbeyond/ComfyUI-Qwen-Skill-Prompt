import importlib
import json
from pathlib import Path
import re
import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch


PACKAGE = 'qwen_skill_video_test'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[PACKAGE] = package
video = importlib.import_module(PACKAGE + '.video')


class VideoAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.server = Mock()
        self.server.settings.context_size = 16384
        self.server.chat.return_value = ('观察记录', {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15, 'finish_reason': 'stop'})

    def analyze(self, count=121, batch=8, references=None):
        return video.analyze_video(self.server, torch.zeros((count, 1, 1, 3)), '保留全部动作', 0, batch, 512, references, '人物身份', 7)

    def test_more_than_64_frames_are_all_sent_and_last_frame_is_seen(self):
        _, info = self.analyze()
        seen = []
        for call in self.server.chat.call_args_list:
            if not call.kwargs['phase'].startswith('视频分段观察'):
                continue
            content = call.args[0][1]['content']
            self.assertLessEqual(sum(block['type'] == 'image_url' for block in content), 8)
            seen.extend(int(match.group(1)) for block in content
                        if (match := re.search(r'原视频第 (\d+) 帧', block.get('text', ''))))
        self.assertEqual(sorted(set(seen)), list(range(121)))
        self.assertEqual(seen[-1], 120)
        self.assertEqual(info['analysis_batches'], 18)
        self.assertGreater(info['summary_merges'], 0)
        self.assertEqual(info['analysis_usage']['total_tokens'], self.server.chat.call_count * 15)
        self.assertFalse(info['analysis_truncated'])

    def test_hierarchical_merge_keeps_all_sections_in_chronological_order(self):
        observations = 0

        def chat(messages, *args, phase, **kwargs):
            nonlocal observations
            if phase.startswith('视频分段观察'):
                observations += 1
                text = f'事件<{observations}>'
            else:
                text = ' '.join(re.findall(r'事件<\d+>', messages[1]['content']))
            return text, {}

        self.server.chat.side_effect = chat
        content, info = self.analyze()
        final = content[-1]['text']
        self.assertEqual(re.findall(r'事件<\d+>', final), [f'事件<{i}>' for i in range(1, observations + 1)])
        self.assertIn('输入帧 0–', final)
        self.assertIn('–120', final)
        self.assertEqual(info['summary_merges'], 6)
        self.assertEqual(sum(block['type'] == 'image_url' for block in content), 0)

    def test_references_are_only_encoded_for_final_prompt(self):
        content, _ = self.analyze(count=10, references=[np.ones((1, 1, 3), dtype=np.float32)])
        self.assertEqual(sum(block['type'] == 'image_url' for block in content), 1)
        self.assertEqual(content[2]['text'], '参考图1：人物身份')
        for call in self.server.chat.call_args_list:
            blocks = call.args[0][1]['content']
            self.assertFalse(any('【参考图】' in block.get('text', '') for block in blocks))

    def test_truncated_summary_is_reported(self):
        self.server.chat.return_value = ('被截断的记录', {'finish_reason': 'length'})
        with self.assertLogs(video.LOGGER, level='WARNING'):
            _, info = self.analyze(count=2, batch=1)
        self.assertTrue(info['analysis_truncated'])

    def test_interrupt_before_next_batch_does_not_report_success(self):
        def chat(*args, **kwargs):
            self.server.interrupt.side_effect = InterruptedError('用户取消')
            return '首批记录', {}

        self.server.chat.side_effect = chat
        with self.assertRaisesRegex(InterruptedError, '用户取消'):
            self.analyze(count=10)
        self.assertEqual(self.server.chat.call_count, 1)

    def test_failed_batch_is_not_silently_skipped(self):
        self.server.chat.side_effect = [('首批记录', {}), RuntimeError('上下文不足')]
        with self.assertRaisesRegex(RuntimeError, '上下文不足'):
            self.analyze(count=10)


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
        self.server.settings.context_size = 16384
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

    def test_default_full_mode_loads_model_once_and_covers_all_frames(self):
        text, info = self.execute(121)
        self.assertEqual(text, '整段提示词')
        self.assertEqual((info['analysis_mode'], info['video_frames'], info['source_frames']), ('full', 121, 121))
        self.assertEqual(info['analysis_batches'], 18)
        self.factory.assert_called_once()
        self.factory.return_value.__exit__.assert_called_once()
        final_content = self.server.chat.call_args.args[0][1]['content']
        self.assertIn('全部 121 帧', final_content[-1]['text'])

    def test_disabling_full_mode_preserves_uniform_sampling(self):
        _, info = self.execute(121, full_video_analysis=False)
        self.assertEqual((info['analysis_mode'], info['video_frames']), ('sampled', 8))
        self.server.chat.assert_called_once()
        content = self.server.chat.call_args.args[0][1]['content']
        labels = [block.get('text', '') for block in content]
        self.assertTrue(any('原视频第 120 帧' in text for text in labels))

    def test_one_batch_and_one_frame_use_single_direct_request(self):
        for count in (1, 8):
            with self.subTest(count=count):
                self.server.chat.reset_mock()
                _, info = self.execute(count)
                self.server.chat.assert_called_once()
                self.assertEqual(info['video_frames'], count)
                self.assertEqual(info['analysis_usage'], {})

    def test_analysis_failure_exits_model_context(self):
        self.server.chat.side_effect = RuntimeError('推理失败')
        with self.assertRaisesRegex(RuntimeError, '推理失败'):
            self.execute(10)
        self.factory.return_value.__exit__.assert_called_once()


if __name__ == '__main__':
    unittest.main()
