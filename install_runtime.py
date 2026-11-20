from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys
import time
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TAG = 'b12464'
PACKAGES = {
    'vulkan': (('llama-b12464-bin-win-vulkan-x64.zip', 757930056, 38354249, '839455639ced0f6ad50e971d37c89050e0e8b952c12e1c62a78823940fb93073'),),
    'cuda': (
        ('llama-b12464-bin-win-cuda-12.4-x64.zip', 757927357, 320173255, 'd3790fd98ce4765b645cb233aab57d359ebf182d5b6c9bbf6d03d9b8794dda85'),
        ('cudart-llama-bin-win-cuda-12.4-x64.zip', 757920248, 391443627, '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'),
    ),
}
USER_AGENT = 'ComfyUI-Qwen-Skill-Prompt-installer'


def download(archive: Path, asset_id: int, size: int):
    url = f'https://api.github.com/repos/ggml-org/llama.cpp/releases/assets/{asset_id}?nocache={time.time_ns()}'
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': 'application/octet-stream', 'Range': 'bytes=0-0'})
    with urllib.request.urlopen(request, timeout=30) as response:
        asset_url = response.geturl()
    partial = archive.with_suffix('.part')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise RuntimeError(f'下载临时文件大小错误，请删除后重试：{partial}')

    def read_chunk(start):
        end = min(start + 256 * 1024, size) - 1
        for attempt in range(3):
            try:
                req = urllib.request.Request(asset_url, headers={'User-Agent': USER_AGENT, 'Range': f'bytes={start}-{end}'})
                with urllib.request.urlopen(req, timeout=30) as response:
                    if response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise RuntimeError('官方资产服务器返回的下载范围不符。')
                    chunk = response.read()
                if len(chunk) != end - start + 1:
                    raise OSError('下载片段不完整。')
                return chunk
            except OSError:
                if attempt == 2:
                    raise

    # 小片段并行传输避开不稳定的大响应，磁盘始终只保存连续、已完成的部分以便续传。
    with partial.open('ab') as output, ThreadPoolExecutor(max_workers=8) as workers:
        reported = offset // (8 * 1024 * 1024)
        for chunk in workers.map(read_chunk, range(offset, size, 256 * 1024)):
            output.write(chunk)
            output.flush()
            offset += len(chunk)
            if offset // (8 * 1024 * 1024) > reported:
                reported = offset // (8 * 1024 * 1024)
                print(f'已下载 {offset // (1024 * 1024)} / {size // (1024 * 1024)} MiB', flush=True)
    partial.replace(archive)


def install(backend: str = 'vulkan'):
    if sys.platform != 'win32':
        raise RuntimeError('自动安装器面向 Windows x64。其他平台请自行安装 llama-server 并在节点中填写路径。')
    runtime = ROOT / 'runtime' / backend
    runtime.mkdir(parents=True, exist_ok=True)
    for name, asset_id, size, expected in PACKAGES[backend]:
        archive = runtime / name
        if not archive.is_file():
            print(f'正在下载官方运行时：{name}', flush=True)
            download(archive, asset_id, size)
        with archive.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != expected:
            raise RuntimeError(f'运行时校验失败，请删除后重试：{archive}')
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                path = (runtime / member.filename).resolve()
                if not path.is_relative_to(runtime.resolve()):
                    raise RuntimeError(f'压缩包包含越界路径：{member.filename}')
            bundle.extractall(runtime)
        print(f'已校验并解压：{name}', flush=True)
    if not (runtime / 'llama-server.exe').is_file():
        raise RuntimeError('运行时压缩包布局发生变化，未找到 llama-server.exe。')
    (ROOT / 'runtime' / 'active_backend.txt').write_text(backend, encoding='utf-8')
    print(f'{backend} 运行时安装完成；无需更改 ComfyUI 的 Python 依赖。', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='安装插件私有的官方 llama.cpp b12464 Windows 运行时。')
    parser.add_argument('--backend', choices=tuple(PACKAGES), default='vulkan')
    install(parser.parse_args().backend)
