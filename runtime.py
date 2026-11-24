from __future__ import annotations

import json
import logging
import os
import queue
import secrets
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNTIME_ROOT = ROOT / 'runtime'
LOGGER = logging.getLogger('ComfyUI.QwenSkillPrompt')
PROGRESS_INTERVAL = 5.0
LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class ModelSettings:
    model: Path
    projector: Path | None
    executable: Path
    context_size: int = 16384
    gpu_layers: int = -1
    reserve_vram_mb: int = 2048
    vision_on_gpu: bool = True


def iter_gguf_files(root: Path) -> Iterator[Path]:
    """递归列出 root 下的 GGUF 文件，跟随指向外部的符号链接 / junction，按真实目录去重以避开链接成环。"""
    pending = [root]
    seen = {root.resolve()}
    while pending:
        directory = pending.pop()
        try:
            entries = list(directory.iterdir())
        except OSError as error:
            LOGGER.warning('跳过无法读取的模型目录：%s；%s', directory, error)
            continue
        for path in entries:
            if path.is_dir():
                real = path.resolve()
                if real not in seen:
                    seen.add(real)
                    pending.append(path)
            elif path.suffix.lower() == '.gguf' and path.is_file():
                yield path


def resolve_model(root: Path, name: str) -> Path:
    root = root.resolve()
    # 只做词法包含性检查：把模型留在其他磁盘、在 models/LLM 里放符号链接或 junction 是允许的用法，不能按真实路径判越界。
    path = Path(os.path.normpath(root / name))
    if not path.is_relative_to(root) or path.suffix.lower() != '.gguf' or not path.is_file():
        raise ValueError(f'模型不存在或不在允许的 GGUF 目录中：{name}')
    return path


def resolve_executable(value: str) -> Path:
    if value.strip():
        path = Path(value.strip()).expanduser().resolve()
    else:
        configuration = RUNTIME_ROOT / 'active_backend.txt'
        backend = 'vulkan'
        if configuration.exists():
            try:
                backend = configuration.read_text(encoding='utf-8-sig').strip()
            except (OSError, UnicodeError) as error:
                raise ValueError(f'无法读取运行时后端配置：{configuration}；{error}') from error
        if backend not in {'vulkan', 'cuda'}:
            raise ValueError(f'运行时后端配置无效：{backend!r}；只支持 vulkan 或 cuda。')
        path = (RUNTIME_ROOT / backend / 'llama-server.exe').resolve()
    if not path.is_file():
        raise FileNotFoundError(f'未找到 llama-server：{path}。请先运行插件目录中的 install_runtime.py，或填写现有 llama-server 路径。')
    if path.name.lower() not in {'llama-server.exe', 'llama-server'}:
        raise ValueError('运行时路径必须指向 llama-server.exe 或 llama-server。')
    return path


def build_arguments(settings: ModelSettings, port: int, api_key: str) -> list[str]:
    args = [
        str(settings.executable), '--model', str(settings.model),
        '--host', '127.0.0.1', '--port', str(port), '--api-key', api_key,
        '--alias', 'qwen-skill-local', '--ctx-size', str(settings.context_size),
        '--parallel', '1', '--n-gpu-layers', 'auto' if settings.gpu_layers < 0 else str(settings.gpu_layers),
        '--fit', 'on', '--fit-target', str(settings.reserve_vram_mb),
        '--flash-attn', 'auto', '--batch-size', '256', '--ubatch-size', '128',
        '--jinja', '--no-webui',
    ]
    if settings.projector is not None:
        args.extend(['--mmproj', str(settings.projector)])
        if not settings.vision_on_gpu:
            args.append('--no-mmproj-offload')
    return args


class LocalServer:
    def __init__(self, settings: ModelSettings, interrupt=lambda: None):
        self.settings = settings
        self.interrupt = interrupt
        self.process = None
        self.log = None
        self.worker = None
        self.generated_characters = 0
        self.api_key = secrets.token_urlsafe(24)
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            self.port = listener.getsockname()[1]
        self.base_url = f'http://127.0.0.1:{self.port}'

    def __enter__(self):
        try:
            self.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_value is not None:
            LOGGER.warning('[Qwen提示词] 任务已中止，正在清理模型：%s', exc_value)
        self.close()

    def log_tail(self) -> str:
        if self.log is None:
            return ''
        self.log.flush()
        self.log.seek(max(0, os.fstat(self.log.fileno()).st_size - 8000))
        return self.log.read().decode('utf-8', errors='replace')

    def start(self, timeout: float = 240):
        started = time.monotonic()
        next_report = started + PROGRESS_INTERVAL
        LOGGER.info('[Qwen提示词] 开始加载模型：%s；视觉投影：%s', self.settings.model.name, self.settings.projector.name if self.settings.projector else '无')
        self.log = tempfile.TemporaryFile(mode='w+b')
        self.process = subprocess.Popen(
            build_arguments(self.settings, self.port, self.api_key),
            cwd=str(ROOT), stdout=self.log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
        )
        deadline = started + timeout
        while time.monotonic() < deadline:
            self.interrupt()
            if self.process.poll() is not None:
                raise RuntimeError(f'llama-server 启动失败，退出码 {self.process.returncode}：\n{self.log_tail()}')
            request = urllib.request.Request(self.base_url + '/health', headers={'Authorization': f'Bearer {self.api_key}'})
            try:
                with LOCAL_HTTP.open(request, timeout=1) as response:
                    if response.status == 200:
                        LOGGER.info('[Qwen提示词] 模型加载完成，用时 %.1f 秒', time.monotonic() - started)
                        return
            except (urllib.error.URLError, TimeoutError):
                pass
            now = time.monotonic()
            if now >= next_report:
                LOGGER.info('[Qwen提示词] 模型仍在加载，已等待 %.1f 秒', now - started)
                next_report = now + PROGRESS_INTERVAL
            time.sleep(0.25)
        raise TimeoutError(f'模型在 {timeout:.0f} 秒内未就绪：\n{self.log_tail()}')

    def chat(self, messages: list[dict], max_tokens: int, seed: int, temperature: float = 0.7, *, phase: str = '提示词生成') -> tuple[str, dict]:
        self.interrupt()
        started = time.monotonic()
        next_report = started + PROGRESS_INTERVAL
        first_output_reported = False
        self.generated_characters = 0
        LOGGER.info('[Qwen提示词] %s：请求已开始，正在处理输入', phase)
        results = queue.Queue(maxsize=1)

        def request():
            try:
                results.put((True, self._chat_request(messages, max_tokens, seed, temperature)))
            except BaseException as error:
                results.put((False, error))

        # 首个 token 前也可能长时间阻塞；主线程独立检查取消，退出时关闭自有服务。
        self.worker = threading.Thread(target=request, name='QwenSkillPromptHTTP', daemon=True)
        self.worker.start()
        while True:
            self.interrupt()
            try:
                succeeded, result = results.get(timeout=0.1)
            except queue.Empty:
                result_ready = False
            else:
                result_ready = True
            now = time.monotonic()
            if self.generated_characters and not first_output_reported:
                LOGGER.info('[Qwen提示词] %s：已开始输出，首段等待 %.1f 秒', phase, now - started)
                first_output_reported = True
            if now >= next_report:
                if self.generated_characters:
                    LOGGER.info('[Qwen提示词] %s：已接收 %d 个字符，已用时 %.1f 秒', phase, self.generated_characters, now - started)
                else:
                    LOGGER.info('[Qwen提示词] %s：正在处理输入，等待首段输出，已用时 %.1f 秒', phase, now - started)
                next_report = now + PROGRESS_INTERVAL
            if not result_ready:
                continue
            self.worker.join()
            if not succeeded:
                raise result
            text, usage = result
            LOGGER.info('[Qwen提示词] %s完成：%d 个字符，用时 %.1f 秒', phase, len(text), time.monotonic() - started)
            return result

    def _chat_request(self, messages: list[dict], max_tokens: int, seed: int, temperature: float) -> tuple[str, dict]:
        payload = {
            'model': 'qwen-skill-local', 'messages': messages,
            'max_tokens': max_tokens, 'seed': int(seed) % 0xFFFFFFFF,
            'temperature': temperature, 'top_p': 0.8, 'top_k': 20,
            'chat_template_kwargs': {'enable_thinking': False},
            'stream': True, 'stream_options': {'include_usage': True},
        }
        request = urllib.request.Request(
            self.base_url + '/v1/chat/completions',
            data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {self.api_key}'},
        )
        parts = []
        usage = {}
        finish_reason = None
        completed = False
        try:
            with LOCAL_HTTP.open(request, timeout=600) as response:
                for line in response:
                    line = line.decode('utf-8').strip()
                    if not line.startswith('data:'):
                        continue
                    data = line[5:].strip()
                    if data == '[DONE]':
                        completed = True
                        break
                    event = json.loads(data)
                    if 'error' in event:
                        raise RuntimeError(f'模型推理失败：{event["error"]}')
                    if event.get('usage'):
                        usage = event['usage']
                    for choice in event.get('choices', []):
                        content = choice.get('delta', {}).get('content')
                        if content:
                            parts.append(content)
                            self.generated_characters += len(content)
                        finish_reason = choice.get('finish_reason') or finish_reason
        except urllib.error.HTTPError as error:
            detail = error.read().decode('utf-8', errors='replace')
            raise RuntimeError(f'本地推理请求失败（HTTP {error.code}）：{detail}。上下文不足时请减少参考资料或增加上下文长度。') from error
        text = ''.join(parts).strip()
        if not completed or not finish_reason:
            raise RuntimeError('本地推理连接提前结束，请查看 llama-server 日志或减少上下文占用。')
        if not text:
            raise RuntimeError('模型未返回提示词，请检查模型聊天模板与生成长度。')
        if finish_reason == 'length':
            LOGGER.warning('生成达到 token 上限，提示词可能未完成；可调高最大生成长度。')
        return text, {**usage, 'finish_reason': finish_reason}

    def close(self):
        had_process = self.process is not None
        if had_process:
            LOGGER.info('[Qwen提示词] 正在释放本次模型与视觉投影')
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        if self.worker is not None:
            self.worker.join(timeout=2)
            if self.worker.is_alive():
                LOGGER.warning('本地服务已关闭，但 HTTP 读取线程尚未结束。')
        if self.log is not None:
            self.log.close()
            self.log = None
        if had_process:
            LOGGER.info('[Qwen提示词] 模型进程已关闭，模型内存与显存已释放')
