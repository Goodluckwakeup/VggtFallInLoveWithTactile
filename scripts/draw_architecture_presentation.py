"""用确定性矢量与高清位图绘制汇报架构，不占用训练 GPU。"""
from pathlib import Path
from html import escape
from PIL import Image,ImageDraw,ImageFont
import math
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/figures';OUT.mkdir(exist_ok=True)
W,H,S=1920,1420,2
im=Image.new('RGB',(W*S,H*S),'#F5F7FB');draw=ImageDraw.Draw(im)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',f'<rect width="{W}" height="{H}" fill="#F5F7FB"/>']
def rect(x,y,w,h,fill,stroke='#CBD5E1',radius=16):
 draw.rounded_rectangle((x*S,y*S,(x+w)*S,(y+h)*S),radius*S,fill=fill,outline=stroke,width=2*S)
 svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
def text(x,y,t,size=22,color='#1E293B',bold=False):
 draw.text((x*S,y*S),t,font=ImageFont.truetype(font,size*S),fill=color)
 svg.append(f'<text x="{x}" y="{y+size*1.16}" font-family="Noto Sans CJK SC, sans-serif" font-size="{size}" fill="{color}">{escape(t)}</text>')
def box(x,y,w,h,title,lines,color='#FFFFFF',border='#CBD5E1'):
 rect(x,y,w,h,color,border)
 ts=25
 while ImageFont.truetype(font,ts*S).getlength(title)>(w-36)*S:ts-=1
 text(x+18,y+12,title,ts)
 for i,line in enumerate(lines):
  fs=20
  while ImageFont.truetype(font,fs*S).getlength(line)>(w-36)*S:fs-=1
  text(x+18,y+53+i*30,line,fs)
def arrow(points,color='#64748B',width=3):
 draw.line([(x*S,y*S) for x,y in points],fill=color,width=width*S)
 x,y=points[-1];px,py=points[-2];a=math.atan2(y-py,x-px)
 tri=[(x,y),(x-11*math.cos(a)+5*math.sin(a),y-11*math.sin(a)-5*math.cos(a)),(x-11*math.cos(a)-5*math.sin(a),y-11*math.sin(a)+5*math.cos(a))]
 draw.polygon([(u*S,v*S) for u,v in tri],fill=color)
 svg.append(f'<polyline points="{" ".join(f"{u},{v}" for u,v in points)}" fill="none" stroke="{color}" stroke-width="{width}"/>')
 svg.append(f'<polygon points="{" ".join(f"{u},{v}" for u,v in tri)}" fill="{color}"/>')
text(40,20,'触觉引导的局部几何读取 × π0.5 双手操作',40)
text(40,78,'核心思路：几何确定“看哪里”，触觉决定“读什么”，动作专家融合后生成动作。',25,'#475569')
text(42,126,'观测输入',21,'#64748B');text(390,126,'冻结主干与可训练交互模块',21,'#64748B');text(1430,126,'动作生成',21,'#64748B')
box(40,165,300,120,'原有策略观测',['固定＋左右腕部 RGB','语言指令＋当前关节状态'])
box(390,165,920,120,'π0.5 原有视觉语言分支  [冻结]',['三路 RGB → 视觉编码；语言＋当前状态 → 原生文本／状态前缀','保留完整 VLM 条件；不新增位姿／运动历史编码器'], '#E8EDF5')
arrow([(340,225),(390,225)])
arrow([(1310,225),(1645,225),(1645,350)],'#64748B')
text(1360,193,'原有前缀 tokens',19,'#64748B')
box(40,350,300,150,'双手触觉历史',['16 帧／20 Hz／跨度 0.75 s','每手 5 指，每指固定 32 点','固定几何标定＋信号归一化'])
box(390,350,280,150,'LingBot-Touch Small',['冻结；左右手分别编码','共享同一套主干权重','四层输出拼接：1536 维'],'#E8EDF5')
box(720,350,300,150,'可训练逐指读出',['5 个可学习手指 Query','仅池化同指地址 tokens','每手 5×256；加入手别编码'],'#E4F5EF','#68B89C')
box(1070,350,240,150,'触觉 Adapter',['LN＋Linear','256 → 1024','双手共 10 个 tokens'],'#E4F5EF','#68B89C')
for p in [[(340,420),(390,420)],[(670,420),(720,420)],[(1020,420),(1070,420)],[(1310,420),(1430,420)]]:arrow(p,'#329878')
text(735,518,'Q 仅由触觉摘要线性映射生成',20,'#238568')
arrow([(1020,465),(1045,465),(1045,650),(1070,650)],'#329878')
box(40,600,300,150,'同一组三路 RGB',['腕部鱼眼先转针孔图像','与 VLM 共用校正结果','各主干分别缩放／归一化'])
box(390,600,280,150,'VGGT  [冻结]',['三视角联合编码','首版 H23：每 patch 2048 维','仅 aggregator，不运行点云头'],'#E8EDF5')
box(720,600,300,180,'逐指局部视觉候选 K/V',['指尖投影 → 每视角 3×3 patch','每指：固定＋本手腕部视角','最多 18 个候选，投影至 256 维','加入视角身份＋相对二维位置'],'#E7F1FF','#75A9DA')
box(1070,600,240,150,'逐指 Cross-Attention',['Q：该手指触觉摘要','K/V：局部 VGGT 特征','每手 5×256 交互 tokens'],'#E7F1FF','#75A9DA')
for p in [[(340,670),(390,670)],[(670,670),(720,670)],[(1020,710),(1070,710)]]:arrow(p,'#447FB7')
box(40,830,300,150,'同一份当前关节状态',['策略输入：38 个主动关节','定位：完整关节＋URDF FK','相机内外参／腕部逐帧外参'])
box(390,830,280,150,'指尖几何定位',['指尖表面参考位置：基座系','转换到相机光学坐标系','投影与有效性 mask'])
arrow([(340,905),(390,905)])
arrow([(670,905),(695,905),(695,755),(720,755)],'#447FB7')
box(720,830,300,270,'关键机制与边界',['① 投影解决特征空间定位','② 触觉决定局部视觉的读取','③ 接触前后都提供条件','④ 单手五指融合，保留逐指输出','','不显式预测最佳抓持点','不计算点云—指尖三维距离'],'#FFF8E9','#DEC68B')
box(1070,810,240,120,'单层五指融合',['每手内部 Self-Attention','左右手复用同一层参数'],'#E7F1FF','#75A9DA')
arrow([(1190,750),(1190,810)],'#447FB7')
box(1070,980,240,120,'交互 Adapter',['256 → 1024','双手共 10 个 tokens'],'#E7F1FF','#75A9DA')
arrow([(1190,930),(1190,980)],'#447FB7')
box(1430,350,440,560,'π0.5 动作专家',['接收原有视觉／语言／状态前缀','','新增条件：','10 个触觉＋10 个交互 tokens','形状 [B, 20, 1024]','','同时接收：带噪动作＋流时间 t','','原生 flow-matching 动作监督','左右手的协调由动作专家完成','','Stage 1：冻结预训练专家','Stage 2：小学习率全量微调专家'],'#EEEAFE','#9D8BC8')
arrow([(1310,1040),(1370,1040),(1370,850),(1430,850)],'#447FB7')
box(1430,980,440,120,'动作输出',['预测 50×38 个主动关节绝对目标','执行前 5 步 → 获取新观测 → 再预测'],'#EEEAFE','#9D8BC8')
arrow([(1650,910),(1650,980)],'#8066AE')
text(40,1020,'共享参数 ≠ 混合左右手输入',23,'#475569')
text(40,1060,'两手分别编码／读出／五指融合；两类 Adapter 各自跨手共享。',20,'#475569')
rect(40,1145,1830,180,'#FFFFFF')
text(60,1158,'训练路线｜三个预训练主干始终冻结：VLM、LingBot-Touch、VGGT',25)
text(60,1205,'Stage 1 · 新增模块预热 · 2,000 步',24,'#238568')
text(60,1243,'训练读出、交互层、Adapters、身份／位置编码及新建 38 维动作投影。',20)
text(60,1274,'专家参数冻结，但梯度经过专家传回新增条件；保留完整 VLM 输入。',20)
text(1030,1205,'Stage 2 · 联合适配 · 第 15,000 步停止测试',24,'#8066AE')
text(1030,1243,'新增模块 lr 5e-5；预训练专家 lr 1e-5；非 LoRA。',20)
text(1030,1274,'原计划 30k 已改为 15k；比较验证最优与停止点权重。',20)
text(40,1350,'研究假设：触觉引导的局部几何读取，比无定位的全局融合更有助于接触操作。需消融和闭环评测验证。',22,'#475569')
svg.append('</svg>')
base=OUT/'architecture_teacher_2026-12-08'
base.with_suffix('.svg').write_text('\n'.join(svg))
im.save(base.with_suffix('.png'))
im.save(base.with_suffix('.pdf'),'PDF',resolution=180)
print(base)
