import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import urllib.error

if os.name == 'nt':
    import _winapi


spec = importlib.util.spec_from_file_location('qwen_skill_runtime_tests', Path(__file__).resolve().parents[1] / 'runtime.py')
runtime = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runtime
spec.loader.exec_module(runtime)


def response(*events, done=True):
    data = ''.join('data: ' + json.dumps(event, ensure_ascii=False) + '\n\n' for event in events)
    if done:
        data += 'data: [DONE]\n\n'
    return io.BytesIO(data.encode('utf-8'))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.settings = runtime.ModelSettings(Path('model.gguf'), None, Path('llama-server.exe'))

    def test_model_containment_and_format(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'models'
            root.mkdir()
            (root / 'ok.gguf').touch()
            (Path(directory) / 'outside.gguf').touch()
            self.assertEqual(runtime.resolve_model(root, 'ok.gguf'), root / 'ok.gguf')
            for name in ('../outside.gguf', str(Path(directory) / 'outside.gguf'), 'missing.gguf'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    runtime.resolve_model(root, name)

    def make_symlink(self, source, target, directory=False):
        try:
            os.symlink(source, target, target_is_directory=directory)
        except OSError as error:
            if directory and os.name == 'nt':
                _winapi.CreateJunction(str(source), str(target))
                return
            self.skipTest(f'当前系统不允许创建测试符号链接：{error}')

    def test_linked_model_directory_is_scanned_and_loadable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'models'
            root.mkdir()
            external = Path(directory) / 'lm-studio' / 'linked'
            external.mkdir(parents=True)
            (external / 'external.gguf').touch()
            (external / 'mmproj-external.gguf').touch()
            self.make_symlink(external, root / 'linked', directory=True)
            listed = sorted(path.relative_to(root).as_posix() for path in runtime.iter_gguf_files(root))
            self.assertEqual(listed, ['linked/external.gguf', 'linked/mmproj-external.gguf'])
            self.assertEqual(runtime.resolve_model(root, 'linked/external.gguf'), root.resolve() / 'linked' / 'external.gguf')

    def test_linked_model_file_is_loadable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'models'
            root.mkdir()
            external = Path(directory) / 'external.gguf'
            external.touch()
            self.make_symlink(external, root / 'linked.gguf')
            self.assertEqual([path.name for path in runtime.iter_gguf_files(root)], ['linked.gguf'])
            self.assertEqual(runtime.resolve_model(root, 'linked.gguf'), root.resolve() / 'linked.gguf')

    def test_directory_link_cycle_is_scanned_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'models'
            nested = root / 'nested'
            nested.mkdir(parents=True)
            (nested / 'inner.gguf').touch()
            self.make_symlink(root, nested / 'loop', directory=True)
            listed = sorted(path.relative_to(root).as_posix() for path in runtime.iter_gguf_files(root))
            self.assertEqual(listed, ['nested/inner.gguf'])

    def test_default_executable_uses_vulkan_without_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / 'vulkan' / 'llama-server.exe'
            executable.parent.mkdir()
            executable.touch()
            with patch.object(runtime, 'RUNTIME_ROOT', root):
                self.assertEqual(runtime.resolve_executable(''), executable)

    def test_default_executable_follows_configured_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for backend in ('vulkan', 'cuda'):
                executable = root / backend / 'llama-server.exe'
                executable.parent.mkdir()
                executable.touch()
            (root / 'active_backend.txt').write_text('cuda\n', encoding='utf-8')
            with patch.object(runtime, 'RUNTIME_ROOT', root):
                self.assertEqual(runtime.resolve_executable(' '), root / 'cuda' / 'llama-server.exe')

    def test_backend_configuration_rejects_paths_and_unknown_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(runtime, 'RUNTIME_ROOT', root):
                for backend in ('../outside', 'cuda/../../outside', 'unknown', '', 'CUDA'):
                    with self.subTest(backend=backend):
                        (root / 'active_backend.txt').write_text(backend, encoding='utf-8')
                        with self.assertRaisesRegex(ValueError, '只支持 vulkan 或 cuda'):
                            runtime.resolve_executable('')

    def test_external_executable_ignores_private_backend_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'active_backend.txt').write_text('invalid', encoding='utf-8')
            executable = root / 'external' / 'llama-server.exe'
            executable.parent.mkdir()
            executable.touch()
            with patch.object(runtime, 'RUNTIME_ROOT', root):
                self.assertEqual(runtime.resolve_executable(str(executable)), executable)
                with self.assertRaisesRegex(FileNotFoundError, '未找到 llama-server'):
                    runtime.resolve_executable(str(root / 'missing' / 'llama-server.exe'))

    def test_stream_assembles_text_and_usage(self):
        stream = response(
            {'choices': [{'delta': {'reasoning_content': '不应输出'}, 'finish_reason': None}]},
            {'choices': [{'delta': {'content': '中文'}, 'finish_reason': None}]},
            {'choices': [{'delta': {'content': '提示词'}, 'finish_reason': 'stop'}]},
            {'choices': [], 'usage': {'total_tokens': 20}},
        )
        with patch.object(runtime.LOCAL_HTTP, 'open', return_value=stream) as opened:
            text, usage = runtime.LocalServer(self.settings).chat([], 128, 2**64 - 1)
        self.assertEqual(text, '中文提示词')
        self.assertEqual(usage, {'total_tokens': 20, 'finish_reason': 'stop'})
        payload = json.loads(opened.call_args.args[0].data)
        self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])
        self.assertLess(payload['seed'], 0xFFFFFFFF)

    def test_incomplete_stream_is_an_error(self):
        stream = response({'choices': [{'delta': {'content': '未完成'}, 'finish_reason': None}]}, done=False)
        with patch.object(runtime.LOCAL_HTTP, 'open', return_value=stream), self.assertRaisesRegex(RuntimeError, '提前结束'):
            runtime.LocalServer(self.settings).chat([], 128, 0)

    def test_http_error_preserves_context_detail(self):
        error = urllib.error.HTTPError('http://127.0.0.1', 400, 'bad request', {}, io.BytesIO(b'context exceeded'))
        with patch.object(runtime.LOCAL_HTTP, 'open', side_effect=error), self.assertRaisesRegex(RuntimeError, 'context exceeded'):
            runtime.LocalServer(self.settings).chat([], 128, 0)

    def test_waiting_for_first_content_emits_progress(self):
        entered = threading.Event()
        released = threading.Event()
        messages = []
        waiting_states = []

        def log(message, *args, **kwargs):
            text = message % args if args else message
            messages.append(text)
            if '正在处理输入，等待首段输出' in text:
                waiting_states.append(entered.is_set() and not released.is_set())
                released.set()

        def open_request(*args, **kwargs):
            entered.set()
            if not released.wait(timeout=3):
                raise TimeoutError('等待首段输出时没有进度日志')
            return response({'choices': [{'delta': {'content': '中文提示词'}, 'finish_reason': 'stop'}]})

        server = runtime.LocalServer(self.settings)
        with patch.object(runtime, 'PROGRESS_INTERVAL', 0.001), patch.object(runtime.LOGGER, 'info', side_effect=log), patch.object(runtime.LOCAL_HTTP, 'open', side_effect=open_request):
            text, _ = server.chat([], 128, 0, phase='测试提示词生成')
        self.assertEqual(text, '中文提示词')
        self.assertTrue(waiting_states)
        self.assertTrue(all(waiting_states))
        self.assertTrue(any('测试提示词生成' in message for message in messages))
        self.assertTrue(any('已开始输出' in message for message in messages))
        self.assertFalse(server.worker.is_alive())

    def test_blocked_stream_reports_characters_and_resets_each_request(self):
        blocked = threading.Event()
        released = threading.Event()
        first_output = threading.Event()
        progress_counts = []
        messages = []
        server = runtime.LocalServer(self.settings)

        class BlockingStream:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def __iter__(self):
                event = {'choices': [{'delta': {'content': '你好'}, 'finish_reason': None}]}
                yield ('data: ' + json.dumps(event) + '\n\n').encode('utf-8')
                blocked.set()
                if not released.wait(timeout=3):
                    raise TimeoutError('收到正文后没有进度日志')
                event = {'choices': [{'delta': {'content': '世界'}, 'finish_reason': 'stop'}]}
                yield ('data: ' + json.dumps(event) + '\n\n').encode('utf-8')
                yield b'data: [DONE]\n\n'

        def log(message, *args, **kwargs):
            text = message % args if args else message
            messages.append(text)
            if '已开始输出' in text:
                first_output.set()
            elif '字符' in text and first_output.is_set() and blocked.is_set() and not released.is_set():
                progress_counts.append(server.generated_characters)
                released.set()

        with patch.object(runtime, 'PROGRESS_INTERVAL', 0.001), patch.object(runtime.LOGGER, 'info', side_effect=log), patch.object(runtime.LOCAL_HTTP, 'open', return_value=BlockingStream()):
            text, _ = server.chat([], 128, 0)
        self.assertEqual(text, '你好世界')
        self.assertEqual(progress_counts, [2])
        self.assertEqual(server.generated_characters, 4)
        self.assertTrue(any('已开始输出' in message for message in messages))
        self.assertFalse(server.worker.is_alive())
        stream = response({'choices': [{'delta': {'reasoning_content': '不计入正文', 'content': '短'}, 'finish_reason': 'stop'}]})
        with patch.object(runtime.LOCAL_HTTP, 'open', return_value=stream):
            server.chat([], 128, 0)
        self.assertEqual(server.generated_characters, 1)

    def test_loading_emits_waiting_and_ready_progress(self):
        server = runtime.LocalServer(self.settings)
        process = Mock()
        process.poll.return_value = None
        ready = io.BytesIO()
        ready.status = 200
        with patch.object(runtime, 'PROGRESS_INTERVAL', 0.0), patch.object(runtime.subprocess, 'Popen', return_value=process), patch.object(runtime.LOCAL_HTTP, 'open', side_effect=[urllib.error.URLError('loading'), ready]), patch.object(runtime.time, 'sleep'), self.assertLogs(runtime.LOGGER, level='INFO') as captured:
            with server:
                pass
        self.assertTrue(any('模型仍在加载' in message for message in captured.output))
        self.assertTrue(any('模型加载完成' in message for message in captured.output))
        process.terminate.assert_called_once()
        process.wait.assert_called_once()

    def test_interrupt_closes_owned_server(self):
        server = runtime.LocalServer(self.settings, interrupt=Mock(side_effect=InterruptedError('用户取消')))
        server.process = Mock()
        server.process.poll.return_value = None
        with patch.object(server, 'start'), patch.object(runtime.LOCAL_HTTP, 'open', return_value=response({'choices': []})):
            with self.assertRaises(InterruptedError), server:
                server.chat([], 128, 0)
        server.process.terminate.assert_called_once()
        server.process.wait.assert_called_once()

    def test_cancel_during_http_connection_stops_process_and_worker(self):
        entered = threading.Event()
        stopped = threading.Event()
        interrupt_threads = []

        def open_request(*args, **kwargs):
            entered.set()
            if not stopped.wait(timeout=5):
                raise TimeoutError('测试请求没有被关闭')
            raise urllib.error.URLError('服务已停止')

        def interrupt():
            interrupt_threads.append(threading.current_thread())
            if entered.is_set():
                raise InterruptedError('用户取消')

        server = runtime.LocalServer(self.settings, interrupt=interrupt)
        server.process = Mock()
        server.process.poll.return_value = None
        server.process.terminate.side_effect = stopped.set
        started = time.monotonic()
        with patch.object(server, 'start'), patch.object(runtime.LOCAL_HTTP, 'open', side_effect=open_request):
            with self.assertRaisesRegex(InterruptedError, '用户取消'), server:
                server.chat([], 128, 0)
        self.assertLess(time.monotonic() - started, 2)
        server.process.terminate.assert_called_once()
        server.process.wait.assert_called_once()
        self.assertFalse(server.worker.is_alive())
        self.assertTrue(interrupt_threads)
        self.assertTrue(all(thread is threading.current_thread() for thread in interrupt_threads))

    def test_cancel_during_stream_read_stops_process_and_worker(self):
        reading = threading.Event()
        stopped = threading.Event()

        class BlockingStream:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def __iter__(self):
                event = {'choices': [{'delta': {'content': '首个词'}, 'finish_reason': None}]}
                yield ('data: ' + json.dumps(event) + '\n\n').encode('utf-8')
                reading.set()
                if not stopped.wait(timeout=5):
                    raise TimeoutError('测试流没有被关闭')

        def interrupt():
            if reading.is_set():
                raise InterruptedError('用户取消')

        server = runtime.LocalServer(self.settings, interrupt=interrupt)
        server.process = Mock()
        server.process.poll.return_value = None
        server.process.terminate.side_effect = stopped.set
        started = time.monotonic()
        with patch.object(server, 'start'), patch.object(runtime.LOCAL_HTTP, 'open', return_value=BlockingStream()):
            with self.assertRaisesRegex(InterruptedError, '用户取消'), server:
                server.chat([], 128, 0)
        self.assertLess(time.monotonic() - started, 2)
        server.process.terminate.assert_called_once()
        self.assertFalse(server.worker.is_alive())

    def test_start_failure_always_cleans_up(self):
        server = runtime.LocalServer(self.settings)
        with patch.object(server, 'start', side_effect=RuntimeError('启动失败')), patch.object(server, 'close') as close:
            with self.assertRaises(RuntimeError), server:
                pass
        close.assert_called_once()

    def test_stuck_process_is_killed(self):
        server = runtime.LocalServer(self.settings)
        server.process = Mock()
        server.process.poll.return_value = None
        server.process.wait.side_effect = [subprocess.TimeoutExpired('llama', 10), 0]
        server.close()
        server.process.kill.assert_called_once()


if __name__ == '__main__':
    unittest.main()
