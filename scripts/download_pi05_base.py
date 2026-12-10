"""从官方 GCS 固定对象版本下载 π₀.₅，校验大小及 MD5/CRC32C。"""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import time
import shutil
from urllib.parse import quote

ROOT = Path('/ET3DLAB/revo_tactlie/vggt_tactile_vla/weights')
CHUNK_BYTES = 32 * 1024**2


def valid(path, entry):
    if not path.is_file() or path.stat().st_size != int(entry['size']):
        return False
    if 'md5Hash' in entry:
        digest = hashlib.md5()
        expected = entry['md5Hash']
    else:
        import google_crc32c
        digest = google_crc32c.Checksum()
        expected = entry['crc32c']
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode() == expected


def range_download(job):
    url, path, start, end = job
    expected = end - start + 1
    for attempt in range(10):
        have = path.stat().st_size if path.exists() else 0
        if have == expected:
            return
        if have > expected:
            raise RuntimeError(f'Range file too large: {path}')
        # 响应先存临时文件，再追加；显式范围避免重试时覆盖已下载部分。
        piece = path.with_suffix('.transfer')
        headers = path.with_suffix('.headers')
        result = subprocess.run(['curl', '--http1.1', '-L', '--fail', '--silent',
            '--show-error', '--connect-timeout', '25', '--max-time', '240',
            '--range', f'{start+have}-{end}', '-D', str(headers),
            '-o', str(piece), url])
        header = headers.read_text().lower() if headers.exists() else ''
        if piece.exists() and f'content-range: bytes {start+have}-' in header:
            if piece.stat().st_size > expected-have:
                raise RuntimeError('Server exceeded requested byte range')
            with path.open('ab') as output, piece.open('rb') as source:
                shutil.copyfileobj(source, output)
        piece.unlink(missing_ok=True)
        headers.unlink(missing_ok=True)
        if path.exists() and path.stat().st_size == expected:
            return
        time.sleep(2)
    raise RuntimeError(f'Range download incomplete: {path}')


def download(entry, range_pool):
    relative = entry['name'].removeprefix('checkpoints/pi05_base/')
    path = ROOT / 'pi05_base' / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if valid(path, entry):
        return dict(path=relative, status='verified_existing', bytes=int(entry['size']))
    if path.exists():
        raise RuntimeError(f'Invalid existing file: {path}')
    partial = path.with_name(path.name + '.part')
    if valid(partial, entry):
        partial.rename(path)
        chunks = path.with_name(path.name + '.chunks')
        if chunks.exists():
            shutil.rmtree(chunks)
        return dict(path=relative, status='downloaded_verified', bytes=int(entry['size']))
    url = ('https://storage.googleapis.com/openpi-assets/' + quote(entry['name'])
           + '?generation=' + entry['generation'])
    if int(entry['size']) > CHUNK_BYTES:
        chunks = path.with_name(path.name + '.chunks')
        chunks.mkdir(exist_ok=True)
        jobs = []
        have = partial.stat().st_size if partial.exists() else 0
        # 将已有完整前缀转为分块，保留旧下载进度。
        with partial.open('rb') if partial.exists() else open('/dev/null','rb') as existing:
            for index, start in enumerate(range(0, int(entry['size']), CHUNK_BYTES)):
                end = min(start+CHUNK_BYTES, int(entry['size']))-1
                part = chunks / f'{index:06d}'
                if not part.exists() and have > start:
                    existing.seek(start)
                    part.write_bytes(existing.read(min(end-start+1, have-start)))
                jobs.append((url, part, start, end))
        futures = [range_pool.submit(range_download, job) for job in jobs]
        for future in futures:
            future.result()
        with partial.open('wb') as output:
            for _, part, _, _ in jobs:
                with part.open('rb') as source:
                    shutil.copyfileobj(source, output)
        if not valid(partial, entry):
            raise RuntimeError(f'Assembled file checksum mismatch: {path}')
        partial.rename(path)
        shutil.rmtree(chunks)
        return dict(path=relative, status='downloaded_verified', bytes=int(entry['size']))
    for attempt in range(10):
        if valid(partial, entry):
            break
        result = subprocess.run(['curl', '--http1.1', '-L', '--fail', '--silent',
            '--show-error', '--connect-timeout', '25', '--max-time', '1800',
            '-C', '-', '-o', str(partial), url])
        if result.returncode == 0:
            break
        time.sleep(2)
    if not valid(partial, entry):
        raise RuntimeError(f'Size/MD5 mismatch or incomplete transfer: {path}')
    partial.rename(path)
    return dict(path=relative, status='downloaded_verified', bytes=int(entry['size']))


def main():
    entries = json.loads((ROOT / 'pi05_base_manifest.json').read_text())['items']
    results = []
    with ThreadPoolExecutor(max_workers=48) as ranges, ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(download, e, ranges): e for e in entries}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                result = dict(path=futures[future]['name'], status='failed', error=str(error))
            results.append(result)
            report = dict(source='gs://openpi-assets/checkpoints/pi05_base',
                          expected=len(entries), finished=len(results), results=results)
            (ROOT / 'pi05_download_report.json').write_text(json.dumps(report, indent=2))
            print(len(results), '/', len(entries), result, flush=True)
    if any(r['status'] == 'failed' for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
