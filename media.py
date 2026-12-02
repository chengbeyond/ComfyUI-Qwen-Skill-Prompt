"""把 ComfyUI 的多路图像批次与视频帧批次转换为本地模型的多图消息。"""

import base64
import io
import math
import re

import numpy as np
from PIL import Image


MAX_REFERENCE_IMAGES = 10


def _png_data_url(pixels: np.ndarray, max_image_size: int = 0) -> str:
    """把 [高, 宽, 通道] 的 0~1 浮点像素编码成 PNG 的 data URL。"""
    pixels = (np.clip(pixels, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if pixels.shape[-1] == 1:
        pixels = pixels[..., 0]
    image = Image.fromarray(pixels)
    if max_image_size and max(image.size) > max_image_size:
        image.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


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
        role = image_roles[index].strip() if index < len(image_roles) else ""
        content.append({"type": "text", "text": f"图片{index + 1}：{role or '参考图'}"})
        content.append({"type": "image_url", "image_url": {"url": _png_data_url(pixels, max_image_size)}})
    return content


def _batch_shape(frames) -> tuple[int, int, int, int]:
    """校验视频帧批次的形状；只读 shape，不搬像素。"""
    shape = getattr(frames, "shape", None)
    if shape is None or len(tuple(shape)) != 4:
        actual = tuple(shape) if shape is not None else type(frames).__name__
        raise ValueError(f"视频帧输入的形状必须为 [批次, 高, 宽, 通道]；实际为 {actual}。")
    batch, height, width, channels = (int(size) for size in shape)
    if channels not in (1, 3, 4):
        raise ValueError(f"视频帧通道数只支持 1、3、4；实际为 {channels}。")
    if batch <= 0:
        raise ValueError("视频帧批次为空，请检查视频加载节点是否真的解出了画面。")
    if height <= 0 or width <= 0:
        raise ValueError("视频帧的宽高必须大于零。")
    return batch, height, width, channels


def video_frame_count(frames) -> int:
    return _batch_shape(frames)[0]


def frame_indices(total: int, limit: int) -> list[int]:
    """从 total 帧中挑出不超过 limit 帧的序号；超限时按时间均匀抽取并保留首尾帧。"""
    if total <= 0:
        raise ValueError("视频帧序列为空，请检查视频加载节点。")
    if limit <= 0:
        raise ValueError("最多送入帧数必须为正数。")
    if total <= limit:
        return list(range(total))
    picks = np.linspace(0, total - 1, limit).round().astype(np.int64)
    return [int(index) for index in np.unique(picks)]


def time_frame_indices(total: int, fps: float, interval_seconds: float) -> list[int]:
    """按固定秒数取最近的可用帧，并补齐尾帧，避免漏掉视频结束画面。"""
    if total <= 0:
        raise ValueError("视频帧序列为空，请检查视频加载节点。")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("按秒抽帧需要大于零的有效帧率，请填写实际传入帧序列的帧率。")
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("抽帧间隔必须为大于零的有限秒数；填写 0 可使用均匀抽帧。")
    step = fps * interval_seconds
    if step <= 1:
        return list(range(total))
    last = total - 1
    if step >= last:
        return [0, last] if last else [0]
    # 根据绝对时刻换算，避免先取整步长造成非整数帧率的累计偏移。
    indices = [int(math.floor(number * step + 0.5)) for number in range(math.floor(last / step) + 1)]
    if indices[-1] != last:
        indices.append(last)
    return indices


def build_reference_content(request: str, references: list[np.ndarray] | None, reference_roles: str,
                            max_image_size: int) -> list[dict]:
    content = [{"type": "text", "text": request}]
    if references:
        roles = reference_roles.splitlines()
        content.append({"type": "text", "text": "【参考图】目标人物，视频里出现的人要换成它："})
        for index, pixels in enumerate(references):
            role = roles[index].strip() if index < len(roles) else ""
            content.append({"type": "text", "text": f"参考图{index + 1}：{role or '参考图'}"})
            content.append({"type": "image_url", "image_url": {"url": _png_data_url(pixels, max_image_size)}})
    return content


def build_video_content(request: str, frames, indices: list[int], fps: float = 0.0, max_image_size: int = 512,
                        references: list[np.ndarray] | None = None, reference_roles: str = "") -> list[dict]:
    if fps < 0:
        raise ValueError("源视频帧率不能为负数；填写 0 表示不标注时间。")
    if max_image_size < 0:
        raise ValueError("单帧最大边长不能为负数；填写 0 可保持原图尺寸。")
    _batch_shape(frames)
    if not indices:
        raise ValueError("至少需要一帧视频画面。")
    # 先给出生成目标，再按「参考图定身份 → 视频帧定动作」的顺序喂图，模型才知道谁要替换谁。
    content = build_reference_content(request, references, reference_roles, max_image_size)
    if references:
        mapping = '；'.join(f'图{index + 1} / <Picture {index + 1}> = 参考图{index + 1}' for index in range(len(references)))
        content.append({"type": "text", "text": (
            '【素材对应】' + mapping + '。下方所有视频帧均来自同一个视频1 / <Video 1>，只是它在不同时刻的截图，'
            '不是新增参考图。人物身份和服装按用户指定的参考图用途确定，动作、表情、镜头与场景来自视频1。'
        )})
    content.append({"type": "text", "text": "【视频帧】按时间顺序排列的原始画面，提供动作、表情、运镜与场景："})
    for order, index in enumerate(indices, 1):
        # 只搬运被选中的帧：整批 .cpu() 会把长视频的显存整段拷进内存
        try:
            pixels = frames[index].detach().cpu().numpy()
        except (AttributeError, TypeError, ValueError, RuntimeError) as error:
            raise ValueError("视频帧输入需要可转换为数组的图像张量。") from error
        if not np.isfinite(pixels).all():
            raise ValueError(f"视频帧 {index} 包含 NaN 或无穷大像素。")
        if fps > 0:
            label = f"视频帧 {order}/{len(indices)}：原视频约 {index / fps:.2f} 秒处"
        else:
            label = f"视频帧 {order}/{len(indices)}：原视频第 {index} 帧"
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": _png_data_url(pixels, max_image_size)}})
    if references:
        content.append({"type": "text", "text": (
            '【素材用途复核】请按最前面的用户要求生成。人物替换时，让参考图中的目标人物处于视频1原人物的位置，'
            '保持参考图指定的人物特征并完成视频1的动作；不要反过来用视频原人物改写参考图人物。'
            '参考图仅按声明用途使用，用户没有指定首尾帧时，不把它写成视频首帧或尾帧。'
        )})
    return content
