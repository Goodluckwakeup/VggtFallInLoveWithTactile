"""校验仿真录屏，转成便于播放的 H.264，并导出均匀抽帧预览。"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, '/ET3DLAB/revo_tactlie/vggt_tactile_vla/runtime/python_deps')
import cv2
import imageio_ffmpeg
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError('录屏无法打开，不能报告为已生成可播放视频')
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if count < 2 or fps <= 0:
        raise RuntimeError('录屏长度无效')
    frames = []
    for index in np.linspace(0, count - 1, 6).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f'无法解码第 {index} 帧')
        frames.append(frame)
    cap.release()
    # 保留原始录屏，抽帧只用于检查；不剪掉失败或等待片段。
    preview = args.video.with_name(args.video.stem + '_preview.jpg')
    cv2.imwrite(str(preview), np.concatenate(frames, axis=0))
    output = args.video.with_name(args.video.stem + '_h264.mp4')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-i', str(args.video),
                    '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', str(output)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    metadata = dict(frames=count, fps=fps, duration_seconds=count/fps,
                    width=frames[0].shape[1], height=frames[0].shape[0],
                    source=str(args.video), video=str(output), preview=str(preview))
    args.video.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))

if __name__ == '__main__':
    main()
