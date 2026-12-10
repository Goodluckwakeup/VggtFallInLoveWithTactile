#!/usr/bin/env python3
"""从完整原始回合导出三视角审核视频，不修改训练图像，不加速播放。

用法（使用现有 Isaac 环境 Python）：
  python scripts/data/export_review_video.py /数据盘/回合/episode.h5
输出同目录 review.mp4：左 global、中 wrist、右 side，保持采样时间速度。
批量入口 generate_univtac.py 加 --review-videos，每个合格回合自动导出。
视频为有损预览；训练仍读取原始 episode.h5。人工审核通过前不批量生产。
"""
import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def export_video(episode,allow_incomplete=False,diagnostic_failure=False):
    episode=Path(episode);output=episode.parent/'review.mp4'
    temporary=episode.parent/'review.partial.mp4'
    with h5py.File(episode,'r') as f:
        complete=bool(f.attrs.get('complete',False))
        if not complete and not allow_incomplete:raise ValueError('Incomplete episode cannot be exported as a review trajectory')
        if not complete:
            output=episode.parent/'diagnostic_incomplete.mp4'
            temporary=episode.parent/'diagnostic_incomplete.partial.mp4'
        elif diagnostic_failure:
            output=episode.parent/'diagnostic_failed.mp4'
            temporary=episode.parent/'diagnostic_failed.partial.mp4'
        times=f['control/time_s'][:];dt=float(f.attrs['control_dt_s'])
        if len(times)<2 or not np.allclose(np.diff(times),dt):raise ValueError('Video requires uniform recorded control timestamps')
        names=('global','wrist','side')
        for name in names:
            if len(f[f'images/{name}/rgb'])!=len(times) or not np.allclose(f[f'images/{name}/capture_time_s'][:],times):
                raise ValueError('Camera frames/timestamps mismatch: '+name)
        writer=imageio.get_writer(str(temporary),format='FFMPEG',fps=1/dt,codec='libx264',quality=8,
                                 macro_block_size=2,ffmpeg_params=['-threads','2','-movflags','+faststart'])
        try:
            for i,t in enumerate(times):
                canvas=Image.new('RGB',(1440,390),(18,18,18));draw=ImageDraw.Draw(canvas)
                for j,name in enumerate(names):
                    im=ImageOps.contain(Image.fromarray(f[f'images/{name}/rgb'][i]),(480,360))
                    canvas.paste(im,(j*480+(480-im.width)//2,30+(360-im.height)//2))
                    label=f'{name} | t={t:.2f}s | frame {i+1}/{len(times)}'
                    if not complete:label+=' | INCOMPLETE / DIAGNOSTIC'
                    elif diagnostic_failure:label+=' | FAILED QUALITY / DIAGNOSTIC'
                    draw.text((j*480+10,9),label,fill='orange' if not complete or diagnostic_failure else 'white')
                writer.append_data(np.asarray(canvas))
        finally:writer.close()
        report={'episode':str(episode),'video':str(output),'frames':len(times),'fps':1/dt,
                'duration_s':len(times)*dt,'view_order':list(names),'resolution':[1440,390],
                'playback_speed':1.,'complete':complete,'diagnostic_failure':diagnostic_failure,'training_approved':False,
                'training_source':'original HDF5, not this compressed preview'}
    # 解码整段验证帧数，避免只写出了 MP4 文件头就当成成功。
    reader=imageio.get_reader(str(temporary),format='FFMPEG')
    try:
        decoded=0
        for frame in reader:
            if frame.shape!=(390,1440,3):raise ValueError('Unexpected video dimensions')
            decoded+=1
    finally:reader.close()
    if decoded!=report['frames']:raise ValueError(f'Video frame loss: {decoded} != {report["frames"]}')
    temporary.replace(output);report['decoded_frames_verified']=decoded
    report_name='diagnostic_incomplete_video.json' if not complete else ('diagnostic_failed_video.json' if diagnostic_failure else 'review_video.json')
    (episode.parent/report_name).write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode',type=Path)
    p.add_argument('--allow-incomplete',action='store_true',help='Export clearly labelled partial diagnostic; never mark as successful')
    p.add_argument('--diagnostic-failure',action='store_true',help='Label a physically completed but quality-rejected episode')
    a=p.parse_args();print(json.dumps(export_video(a.episode,a.allow_incomplete,a.diagnostic_failure)))
