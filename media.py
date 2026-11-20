"""把 ComfyUI 的多路图像批次转换为本地模型的多图消息。"""

import base64
import io
import re

import numpy as np
from PIL import Image


MAX_REFERENCE_IMAGES = 10


def flatten_images(images: dict | None) -> list[np.ndarray]:
    if images is None:
        return []
    if not isinstance(images, dict):
        raise ValueError("参考图输入必须是按输入口名称索引的字典。")

    def input_order(name):
        match = re.search(r"(\d+)$", str(name))
        return (int(match.group(1)) if match else -1, str(name))

    frames = []
    for name in sorted(images, key=input_order):
        batch = images[name]
        if batch is None:
            continue
        try:
            pixels = batch.detach().cpu().numpy()
        except (AttributeError, TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"参考图输入口 {name} 需要可转换为数组的图像张量。") from error
        if pixels.ndim != 4 or pixels.shape[-1] not in (1, 3, 4):
            raise ValueError(f"参考图输入口 {name} 的形状必须为 [批次, 高, 宽, 通道]，通道数只支持 1、3、4；实际为 {pixels.shape}。")
        if any(size <= 0 for size in pixels.shape):
            raise ValueError(f"参考图输入口 {name} 的批次、宽高和通道数必须大于零。")
        image_count = len(frames) + pixels.shape[0]
        if image_count > MAX_REFERENCE_IMAGES:
            raise ValueError(f"最多支持 {MAX_REFERENCE_IMAGES} 张参考图；输入口 {name} 的批次展开后累计为 {image_count} 张，请减少图片数量。")
        if not np.isfinite(pixels).all():
            raise ValueError(f"参考图输入口 {name} 包含 NaN 或无穷大像素。")
        frames.extend(pixels)
    return frames


def build_user_content(request: str, images: dict | None, roles: str, max_image_size: int = 768) -> list[dict]:
    if max_image_size < 0:
        raise ValueError("参考图最大边长不能为负数；填写 0 可保持原图尺寸。")
    frames = flatten_images(images)
    image_roles = roles.splitlines()
    # 先给出生成目标，避免长 Skill 与多图之后的原始要求被当作成品复述。
    content = [{"type": "text", "text": request}]
    for index, pixels in enumerate(frames):
        pixels = (np.clip(pixels, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        if pixels.shape[-1] == 1:
            pixels = pixels[..., 0]
        image = Image.fromarray(pixels)
        if max_image_size and max(image.size) > max_image_size:
            image.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        image_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        role = image_roles[index].strip() if index < len(image_roles) else ""
        content.append({"type": "text", "text": f"图片{index + 1}：{role or '参考图'}"})
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    return content
