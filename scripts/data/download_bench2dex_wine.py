"""按固定版本清单下载倒酒任务；断点续传并逐文件核对 SHA256。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from urllib.parse import quote


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    files = [entry for entry in manifest["files"] if entry["type"] == "file"]
    # 先取回放样本，尽早核实实际模态；完整运行仍下载两类记录。
    files.sort(key=lambda entry: ("replay-generalization" not in entry["path"], entry["path"]))
    if args.limit:
        files = files[:args.limit]
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for entry in files:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Manifest path escapes download root")
        if not entry.get("lfs", {}).get("oid"):
            raise ValueError("Expected SHA256 metadata for every dataset file")
    # 保守预留完整目标大小及 50 GiB，不挤占系统盘，也不清理其他数据。
    if shutil.disk_usage(root).free < sum(x["size"] for x in files) + 50 * 1024**3:
        raise RuntimeError("Insufficient space including 50 GiB reserve")
    repository, revision = manifest["repository"], manifest["revision"]

    def download(entry):
        path = root / entry["path"]
        expected = entry["lfs"]["oid"]
        if path.exists():
            if path.stat().st_size == entry["size"] and sha256(path) == expected:
                return {"path": entry["path"], "status": "verified_existing", "bytes": entry["size"]}
            raise RuntimeError("Existing final file failed checksum: " + entry["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        url = f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{quote(entry['path'])}?download=true"
        command = ["curl", "--http1.1", "--location", "--fail", "--silent", "--show-error",
                   "--connect-timeout", "25",
                   "--max-time", "1800", "--continue-at", "-", "--output", str(partial), url]
        # 独立调用重新计算续传偏移，避免 curl 内部重试回退本轮已写入的内容。
        # HTTP/1.1 避免当前代理反复取消 HTTP/2 大文件流。
        for attempt in range(7):
            if partial.exists() and partial.stat().st_size == entry["size"]:
                break
            result = subprocess.run(command, stdout=subprocess.DEVNULL)
            if result.returncode == 0:
                break
            if attempt == 6:
                raise subprocess.CalledProcessError(result.returncode, command)
            time.sleep(2)
        if partial.stat().st_size != entry["size"] or sha256(partial) != expected:
            raise RuntimeError("Downloaded file failed size/SHA256 check: " + entry["path"])
        partial.rename(path)
        return {"path": entry["path"], "status": "downloaded_verified", "bytes": entry["size"]}

    started = time.time()
    results = []
    report_path = root / ("download_sample_report.json" if args.limit else "download_report.json")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(download, entry): entry for entry in files}
        for future in as_completed(pending):
            entry = pending[future]
            try:
                result = future.result()
            except Exception as error:
                result = {"path": entry["path"], "status": "failed", "error": str(error)}
            results.append(result)
            report = dict(repository=repository, revision=revision, expected_files=len(files),
                          finished_files=len(results), elapsed_seconds=time.time() - started,
                          results=results)
            temporary = report_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(report, indent=2))
            temporary.replace(report_path)
            print(f"{len(results)}/{len(files)} {result['status']} {entry['path']}", flush=True)
    if any(item["status"] == "failed" for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
