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


if __name__ == "__main__":
    unittest.main()
