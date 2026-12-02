import base64
import importlib.util
import io
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch


spec = importlib.util.spec_from_file_location("qwen_skill_media", Path(__file__).resolve().parents[1] / "media.py")
media = importlib.util.module_from_spec(spec)
spec.loader.exec_module(media)


def decode_image(block):
    prefix, data = block["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/png;base64"
    image = Image.open(io.BytesIO(base64.b64decode(data)))
    image.load()
    return image


class MediaTests(unittest.TestCase):
    def test_numeric_input_order_and_every_batch_frame(self):
        images = {
            "image_10": torch.full((1, 2, 2, 3), 1.0),
            "image_2": torch.full((2, 2, 2, 3), 0.5),
            "image_0": torch.zeros((1, 2, 2, 3)),
        }
        images["image_2"][1].fill_(0.75)
        content = media.build_user_content("生成提示词", images, "人物身份\n服装\n姿势")
        self.assertEqual(len(content), 9)
        self.assertEqual([content[i]["text"] for i in (1, 3, 5, 7)], ["图片1：人物身份", "图片2：服装", "图片3：姿势", "图片4：参考图"])
        self.assertEqual([decode_image(content[i]).getpixel((0, 0))[0] for i in (2, 4, 6, 8)], [0, 128, 191, 255])
        self.assertEqual(content[0], {"type": "text", "text": "生成提示词"})

    def test_text_only(self):
        for images in (None, {}, {"image_0": None}):
            with self.subTest(images=images):
                self.assertEqual(media.build_user_content("写提示词", images, ""), [{"type": "text", "text": "写提示词"}])

    def test_ten_images_across_batches_are_preserved(self):
        images = {"image_0": torch.zeros((3, 1, 1, 3)), "image_1": torch.ones((7, 1, 1, 3))}
        content = media.build_user_content("完善提示词", images, "")
        self.assertEqual(sum(block["type"] == "image_url" for block in content), 10)
        self.assertEqual(content[-2]["text"], "图片10：参考图")
        self.assertEqual(decode_image(content[-1]).getpixel((0, 0)), (255, 255, 255))

    def test_eleven_images_are_rejected_without_truncation(self):
        inputs = [
            {"image_0": torch.zeros((11, 1, 1, 3))},
            {"image_0": torch.zeros((6, 1, 1, 3)), "image_1": torch.zeros((5, 1, 1, 3))},
        ]
        for images in inputs:
            with self.subTest(sockets=len(images)), self.assertRaisesRegex(ValueError, "最多支持 10 张参考图.*累计为 11 张"):
                media.build_user_content("完善提示词", images, "")

    def test_rgba_preserves_alpha_and_clamps_pixels(self):
        pixels = torch.tensor([[[[-1.0, 2.0, 0.5, 0.25]]]], requires_grad=True)
        image = decode_image(media.build_user_content("", {"reference_0": pixels}, "")[2])
        self.assertEqual(image.mode, "RGBA")
        self.assertEqual(image.getpixel((0, 0)), (0, 255, 128, 64))

    def test_grayscale(self):
        image = decode_image(media.build_user_content("", {"reference_0": torch.full((1, 2, 3, 1), 0.5)}, "")[2])
        self.assertEqual(image.mode, "L")
        self.assertEqual(image.getpixel((0, 0)), 128)

    def test_role_blank_line_keeps_correspondence(self):
        content = media.build_user_content("", {"image_0": torch.zeros((3, 1, 1, 3))}, " 人物 \n\n风格")
        self.assertEqual([content[i]["text"] for i in (1, 3, 5)], ["图片1：人物", "图片2：参考图", "图片3：风格"])

    def test_long_edge_resize_preserves_aspect_ratio(self):
        for height, width, expected in ((40, 100, (50, 20)), (100, 40, (20, 50)), (10, 20, (20, 10))):
            with self.subTest(height=height, width=width):
                content = media.build_user_content("", {"image_0": torch.zeros((1, height, width, 3))}, "", max_image_size=50)
                self.assertEqual(decode_image(content[2]).size, expected)

    def test_zero_size_retains_original(self):
        content = media.build_user_content("", {"image_0": torch.zeros((1, 10, 100, 3))}, "", max_image_size=0)
        self.assertEqual(decode_image(content[2]).size, (100, 10))

    def test_invalid_image_shape_reports_socket(self):
        shapes = ((3, 10, 20), (1, 10, 20, 2), (0, 10, 20, 3), (1, 0, 20, 3), (1, 10, 0, 3))
        for shape in shapes:
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "image_0"):
                media.build_user_content("", {"image_0": torch.zeros(shape)}, "")

    def test_invalid_pixel_values(self):
        for invalid in (float("nan"), float("inf")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "NaN.*无穷大"):
                media.build_user_content("", {"image_0": torch.full((1, 1, 1, 3), invalid)}, "")

    def test_invalid_input_type_and_negative_max_size(self):
        with self.assertRaisesRegex(ValueError, "字典"):
            media.build_user_content("", [], "")
        with self.assertRaisesRegex(ValueError, "图像张量"):
            media.build_user_content("", {"image_0": np.zeros((1, 1, 1, 3))}, "")
        with self.assertRaisesRegex(ValueError, "不能为负数"):
            media.build_user_content("", None, "", max_image_size=-1)


class VideoMediaTests(unittest.TestCase):
    def test_time_sampling_ten_seconds_at_one_and_two_second_intervals(self):
        self.assertEqual(media.time_frame_indices(300, 30, 1), list(range(0, 300, 30)) + [299])
        self.assertEqual(media.time_frame_indices(300, 30, 2), list(range(0, 300, 60)) + [299])

    def test_time_sampling_uses_absolute_timestamps_for_fractional_fps(self):
        indices = media.time_frame_indices(2400, 23.976, 1)
        self.assertEqual(indices[50], 1199)
        self.assertEqual(indices[-1], 2399)
        self.assertEqual(indices, sorted(set(indices)))
        for second, index in enumerate(indices[:-1]):
            self.assertLessEqual(abs(index - second * 23.976), 0.5)

    def test_time_sampling_preserves_endpoints_without_duplicate_frames(self):
        cases = [(1, 24, 1, [0]), (2, 24, 2, [0, 1]), (61, 30, 1, [0, 30, 60]),
                 (10, 30, 100, [0, 9]), (5, 30, 0.01, list(range(5))),
                 (5, 2, 0.5, list(range(5)))]
        for total, fps, interval, expected in cases:
            with self.subTest(total=total, fps=fps, interval=interval):
                self.assertEqual(media.time_frame_indices(total, fps, interval), expected)

    def test_time_sampling_rejects_invalid_fps_and_intervals(self):
        for fps in (0, -1, float('nan'), float('inf')):
            with self.subTest(fps=fps), self.assertRaisesRegex(ValueError, '有效帧率'):
                media.time_frame_indices(300, fps, 1)
        for interval in (0, -1, float('nan'), float('inf')):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, '抽帧间隔'):
                media.time_frame_indices(300, 30, interval)
        with self.assertRaisesRegex(ValueError, '为空'):
            media.time_frame_indices(0, 30, 1)

    def test_frame_count_rejects_empty_and_bad_shapes(self):
        self.assertEqual(media.video_frame_count(torch.zeros((7, 4, 4, 3))), 7)
        cases = [
            (torch.zeros((10, 10, 3)), "形状必须为 \\[批次, 高, 宽, 通道\\]"),
            (torch.zeros((2, 4, 4, 2)), "通道数只支持 1、3、4"),
            (torch.zeros((0, 4, 4, 3)), "批次为空"),
            (torch.zeros((1, 0, 4, 3)), "宽高必须大于零"),
        ]
        for frames, message in cases:
            with self.subTest(shape=tuple(frames.shape)), self.assertRaisesRegex(ValueError, message):
                media.video_frame_count(frames)

    def test_frame_indices_sample_evenly_and_keep_ends(self):
        for total, limit in ((300, 8), (120, 16), (10, 3), (10, 9)):
            with self.subTest(total=total, limit=limit):
                indices = media.frame_indices(total, limit)
                self.assertEqual(len(indices), limit)
                self.assertEqual(indices, sorted(set(indices)))
                self.assertEqual((indices[0], indices[-1]), (0, total - 1))

    def test_frame_indices_keep_all_frames_when_under_limit(self):
        self.assertEqual(media.frame_indices(5, 8), [0, 1, 2, 3, 4])
        self.assertEqual(media.frame_indices(8, 8), list(range(8)))
        self.assertEqual(media.frame_indices(10, 1), [0])

    def test_frame_indices_reject_empty_and_non_positive_limit(self):
        with self.assertRaisesRegex(ValueError, "为空"):
            media.frame_indices(0, 8)
        with self.assertRaisesRegex(ValueError, "必须为正数"):
            media.frame_indices(10, 0)

    def test_video_labels_use_timestamps_when_fps_given(self):
        content = media.build_video_content("写提示词", torch.zeros((5, 2, 2, 3)), [0, 2, 4], fps=2.0)
        self.assertEqual(content[0], {"type": "text", "text": "写提示词"})
        self.assertEqual(content[1], {"type": "text", "text": "【视频帧】按时间顺序排列的原始画面，提供动作、表情、运镜与场景："})
        self.assertEqual([block["text"] for block in content if block["type"] == "text" and block["text"].startswith("视频帧")], [
            "视频帧 1/3：原视频约 0.00 秒处",
            "视频帧 2/3：原视频约 1.00 秒处",
            "视频帧 3/3：原视频约 2.00 秒处",
        ])

    def test_video_labels_fall_back_to_frame_numbers_without_fps(self):
        content = media.build_video_content("", torch.zeros((3, 1, 1, 3)), [0, 2], fps=0.0)
        labels = [block["text"] for block in content if block["type"] == "text" and block["text"].startswith("视频帧")]
        self.assertEqual(labels, ["视频帧 1/2：原视频第 0 帧", "视频帧 2/2：原视频第 2 帧"])

    def test_video_encodes_only_selected_frames(self):
        frames = torch.zeros((10, 1, 1, 3))
        for index in range(10):
            frames[index].fill_(index / 10)
        content = media.build_video_content("", frames, media.frame_indices(10, 3), fps=0)
        pixels = [decode_image(block).getpixel((0, 0))[0] for block in content if block["type"] == "image_url"]
        self.assertEqual(pixels, [0, 102, 230])

    def test_video_frame_size_cap(self):
        content = media.build_video_content("", torch.zeros((1, 40, 100, 3)), [0], fps=0, max_image_size=50)
        images = [block for block in content if block["type"] == "image_url"]
        self.assertEqual(decode_image(images[0]).size, (50, 20))

    def test_video_references_come_before_frames(self):
        # 节点会把参考图先过 flatten_images，这里直接给 numpy 数组
        references = [np.full((1, 1, 3), 0.2, dtype=np.float32), np.full((1, 1, 3), 0.8, dtype=np.float32)]
        content = media.build_video_content("把视频里的人换成参考图的人", torch.zeros((3, 1, 1, 3)), [0, 2],
                                            fps=0, references=references, reference_roles="人物身份\n\n服装")
        texts = [block["text"] for block in content if block["type"] == "text"]
        self.assertEqual(texts[0], "把视频里的人换成参考图的人")
        self.assertEqual(texts[1], "【参考图】目标人物，视频里出现的人要换成它：")
        self.assertEqual(texts[2:4], ["参考图1：人物身份", "参考图2：参考图"])
        self.assertIn('图1 / <Picture 1> = 参考图1', texts[4])
        self.assertIn('图2 / <Picture 2> = 参考图2', texts[4])
        self.assertIn('同一个视频1 / <Video 1>', texts[4])
        self.assertNotIn('<Picture 3>', texts[4])
        self.assertEqual(texts[5], "【视频帧】按时间顺序排列的原始画面，提供动作、表情、运镜与场景：")
        self.assertTrue(texts[-1].startswith('【素材用途复核】'))
        self.assertIn('不要反过来', texts[-1])
        images = [decode_image(block).getpixel((0, 0))[0] for block in content if block["type"] == "image_url"]
        self.assertEqual(images, [51, 204, 0, 0])

    def test_video_without_references_has_no_reference_block(self):
        content = media.build_video_content("描述视频", torch.zeros((2, 1, 1, 3)), [0, 1], fps=0)
        self.assertNotIn("【参考图】目标人物，视频里出现的人要换成它：", [block.get("text") for block in content])
        self.assertFalse(any('<Picture ' in block.get('text', '') or '【素材用途复核】' in block.get('text', '') for block in content))

    def test_video_rejects_invalid_pixels_and_parameters(self):
        with self.assertRaisesRegex(ValueError, "NaN"):
            media.build_video_content("", torch.full((2, 1, 1, 3), float("nan")), [1])
        with self.assertRaisesRegex(ValueError, "帧率不能为负数"):
            media.build_video_content("", torch.zeros((1, 1, 1, 3)), [0], fps=-1)
        with self.assertRaisesRegex(ValueError, "不能为负数"):
            media.build_video_content("", torch.zeros((1, 1, 1, 3)), [0], max_image_size=-1)
        with self.assertRaisesRegex(ValueError, "至少需要一帧"):
            media.build_video_content("", torch.zeros((1, 1, 1, 3)), [])
        with self.assertRaisesRegex(ValueError, "图像张量"):
            media.build_video_content("", np.zeros((1, 1, 1, 3)), [0])


if __name__ == "__main__":
    unittest.main()
