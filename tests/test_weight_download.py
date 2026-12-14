"""用本地 HTTP 服务验证下载中断后的数据完整性，不访问模型站点。"""
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from scripts.download_pretrained_weights import download, verify


class WeightDownloadTest(unittest.TestCase):
    def test_redirect_and_interrupted_range_resume_preserve_checksum(self):
        prefix = b'0123456789abcdef' * (2 * 1024**2)
        data = prefix + b'last-range-check'
        ranges = []
        interrupted = [False]

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/redirect':
                    self.send_response(308)
                    self.send_header('Location', '/model')
                    self.end_headers()
                    return
                start, end = map(int, self.headers['Range'][6:].split('-'))
                ranges.append((start, end))
                body = data[start:end+1]
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {start}-{end}/{len(data)}')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                if not interrupted[0]:
                    interrupted[0] = True
                    body = body[:5]
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory, patch.dict(
                os.environ, {'no_proxy': '127.0.0.1', 'NO_PROXY': '127.0.0.1'}
            ):
                root = Path(directory)
                spec = dict(path='model.bin', size=len(data), sha256=sha256(data).hexdigest(),
                            urls=[f'http://127.0.0.1:{server.server_port}/redirect'])
                (root/'model.bin.part').write_bytes(prefix)
                self.assertEqual(download(spec, root, 2, None)['status'], 'verified_download')
                self.assertTrue(verify(root/'model.bin', spec))
                self.assertEqual(ranges, [(len(prefix), len(data)-1), (len(prefix)+5, len(data)-1)])
                self.assertFalse((root/'model.bin.part').exists())
                self.assertFalse((root/'model.bin.download.json').exists())
                self.assertEqual(download(spec, root, 2, None)['status'], 'verified_existing')
                self.assertEqual(len(ranges), 2)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_corrupt_existing_file_is_rejected_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'model.bin'
            path.write_bytes(b'bad')
            spec = dict(path='model.bin', size=3, sha256=sha256(b'new').hexdigest(), urls=[])
            with self.assertRaises(RuntimeError):
                download(spec, root, 1, None)
            self.assertEqual(path.read_bytes(), b'bad')


if __name__ == '__main__':
    unittest.main()
