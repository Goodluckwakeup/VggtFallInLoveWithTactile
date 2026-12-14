"""镜像优先下载固定版本权重；分段续传、完整 SHA256 验证，不安装模型依赖。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


class RedirectHandler(urllib.request.HTTPRedirectHandler):
    # Python 3.10 的 urllib 尚未内置 308 重定向，HF 镜像会使用此状态码。
    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, 307 if code == 308 else code,
                                        msg, headers, newurl)


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def verify(path, spec):
    if not path.is_file() or path.stat().st_size != spec['size']:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest() == spec['sha256']


def download(spec, root, workers, proxy):
    path = root / spec['path']
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not verify(path, spec):
            raise RuntimeError(f'Existing file failed verification: {path}')
        return dict(path=spec['path'], status='verified_existing', sha256=spec['sha256'], size=spec['size'])
    partial = path.with_name(path.name + '.part')
    state_path = path.with_name(path.name + '.download.json')
    chunk_size = 32 * 1024**2
    count = (spec['size'] + chunk_size - 1) // chunk_size
    identity = dict(sha256=spec['sha256'], size=spec['size'], chunk_size=chunk_size)
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if any(state.get(key) != value for key, value in identity.items()):
            raise ValueError(f'Download identity changed: {path}')
        if not partial.exists() or partial.stat().st_size != spec['size']:
            raise ValueError(f'Partial data missing or truncated: {path}')
    else:
        prefix = partial.stat().st_size if partial.exists() else 0
        if prefix > spec['size']:
            raise ValueError(f'Oversized partial file: {path}')
        if prefix == spec['size']:
            if not verify(partial, spec):
                raise ValueError(f'Complete partial file failed SHA256: {path}')
            partial.replace(path)
            return dict(path=spec['path'], status='verified_download', sha256=spec['sha256'], size=spec['size'])
        # 接管已有 curl 连续前缀，只保留完整块；先写状态，再扩展稀疏文件。
        state = dict(**identity, completed=list(range(prefix // chunk_size)), sources={})
        write_json(state_path, state)
        with partial.open('ab') as target:
            target.truncate(spec['size'])
    lock = threading.Lock()
    state.setdefault('partial_chunks', {})
    fd = os.open(partial, os.O_WRONLY)
    started = time.monotonic()
    previous = [started]

    def transfer(index):
        start = index * chunk_size
        end = min(spec['size'], start + chunk_size) - 1
        error = None
        received = state['partial_chunks'].get(str(index), 0)
        for attempt in range(9):
            # 先在镜像重试，再使用清单中的后备源；每次重试覆盖本块。
            url = spec['urls'][min(attempt // 3, len(spec['urls']) - 1)]
            request = urllib.request.Request(url, headers={
                'Range': f'bytes={start+received}-{end}', 'Accept-Encoding': 'identity',
                'User-Agent': 'vggt-tactile-weight-downloader/1.0'})
            handlers = [urllib.request.ProxyHandler({'http': proxy, 'https': proxy})] if proxy else []
            opener = urllib.request.build_opener(RedirectHandler(), *handlers)
            try:
                with opener.open(request, timeout=90) as response:
                    expected_range = f'bytes {start+received}-{end}/{spec["size"]}'
                    if count > 1 or received:
                        if response.status != 206 or response.headers.get('Content-Range') != expected_range:
                            raise ValueError('Server ignored or changed the requested byte range')
                    elif response.status not in (200, 206):
                        raise ValueError('Unexpected HTTP response')
                    while block := response.read(1024**2):
                        if received + len(block) > end - start + 1:
                            raise ValueError('Response exceeded the requested range')
                        view = memoryview(block)
                        offset = start + received
                        while view:
                            written = os.pwrite(fd, view, offset)
                            if written <= 0:
                                raise OSError('Short file write')
                            offset += written
                            view = view[written:]
                        received += len(block)
                    if received != end - start + 1:
                        raise ValueError('Incomplete byte range')
                with lock:
                    os.fsync(fd)
                    state['completed'].append(index)
                    state['partial_chunks'].pop(str(index), None)
                    state['sources'][str(index)] = url
                    write_json(state_path, state)
                    now = time.monotonic()
                    if now - previous[0] >= 20 or len(state['completed']) == count:
                        print(json.dumps(dict(path=spec['path'], completed_chunks=len(state['completed']),
                                              total_chunks=count, elapsed_seconds=round(now-started))), flush=True)
                        previous[0] = now
                return
            except (OSError, ValueError) as exc:
                # 仅记录异常类型，避免输出 CDN 签名重定向 URL。
                error = type(exc).__name__
                if received:
                    with lock:
                        os.fsync(fd)
                        state['partial_chunks'][str(index)] = received
                        write_json(state_path, state)
                if attempt in (0, 3, 6):
                    print(json.dumps(dict(path=spec['path'], chunk=index, retry=attempt+1,
                                          error=error, http_status=getattr(exc, 'code', None))), flush=True)
                time.sleep(min(attempt + 1, 5))
        raise RuntimeError(f'Range {index} failed for {spec["path"]}: {error}')

    try:
        todo = sorted(set(range(count)) - set(state['completed']))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(transfer, i) for i in todo]):
                future.result()
    finally:
        os.close(fd)
    if not verify(partial, spec):
        raise RuntimeError(f'Full SHA256 mismatch: {path}')
    partial.replace(path)
    state_path.unlink()
    return dict(path=spec['path'], status='verified_download', size=spec['size'],
                sha256=spec['sha256'], sources=sorted(set(state['sources'].values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'configs/pretrained_weights.json')
    parser.add_argument('--root', type=Path, default=ROOT/'weights')
    parser.add_argument('--only', nargs='+', help='Only these manifest-relative paths')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--proxy', help='Optional HTTP proxy; otherwise use environment settings')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    specs = json.loads(args.manifest.read_text())['files']
    if args.only:
        if set(args.only) - {s['path'] for s in specs}:
            parser.error('--only contains unknown manifest paths')
        specs = [s for s in specs if s['path'] in args.only]
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        if not (root/spec['path']).resolve().is_relative_to(root):
            raise ValueError('Manifest path escapes weight directory')
    if not args.verify_only:
        # 以实际已分配的磁盘块计算余额，兼容分段续传的稀疏 .part。
        remaining = 0
        for spec in specs:
            candidates = [root/spec['path'], root/(spec['path']+'.part')]
            allocated = max((p.stat().st_blocks*512 for p in candidates if p.exists()), default=0)
            remaining += max(0, spec['size']-allocated)
        if shutil.disk_usage(root).free < remaining + 2*1024**3:
            raise RuntimeError('Insufficient free disk space including a 2 GiB reserve')
    report = dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(), files=[])
    report_path = root/('verification_report.json' if args.verify_only else 'download_report.json')
    for spec in specs:
        if args.verify_only:
            result = dict(path=spec['path'], status='verified' if verify(root/spec['path'], spec) else 'missing_or_invalid',
                          size=spec['size'], sha256=spec['sha256'])
        else:
            result = download(spec, root, args.workers, args.proxy)
        result['provenance'] = spec.get('provenance')
        report['files'].append(result)
        write_json(report_path, report)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if any(r['status'] == 'missing_or_invalid' for r in report['files']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
