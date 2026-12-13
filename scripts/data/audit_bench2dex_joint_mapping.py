"""在 CPU 上审计十二种本体的关节、指尖祖先链和独立驱动候选；不改训练配置。"""
from pathlib import Path
import ast
import hashlib
import json
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path('/ET3DLAB/revo_tactlie/bench2dex/Bench2Dex')
ASSETS = Path('/ET3DLAB/revo_tactlie/bench2dex/dex2bench_dataset')
FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky']
LABELS = ['拇指', '食指', '中指', '无名指', '小指']
NAMES = ['IIWA7 + Sharpa', 'Jaka ZU7 + DexHand021', 'Panda + Allegro', 'Panda + Orca',
         'RM65 + Revo2', 'UR5 + RH56DFX', 'UR5 + RH5DG2', 'UR5 + Schunk',
         'UR5 + Shadow', 'UR5 + Wuji', 'xArm7 + Ability', 'xArm7 + LEAP']
ARM_DOF = [7, 6, 7, 7, 6, 6, 6, 6, 6, 6, 7, 7]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    registry = json.loads((ROOT / 'configs/bench2dex/embodiments.json').read_text())
    sample_path = Path('/ET3DLAB/revo_tactlie/bench2dex/metadata/full_dataset/samples_audit.json')
    samples = json.loads(sample_path.read_text()) if sample_path.exists() else {}
    result = {'date': '2026-12-12', 'code_revision': registry['revision'],
              'asset_revision': 'bf65215f844d1fca30750e4cc70d7266650abf0a',
              'status': 'structural_audit_not_training_ready_semantic_mapping', 'robots': {}}
    for (key, spec), title, arm_dof in zip(registry['robots'].items(), NAMES, ARM_DOF):
        path = ASSETS / spec['urdf']
        config = BENCH / 'robots' / (key + '.py')
        tree = ET.parse(path).getroot()
        joints = tree.findall('joint')
        norm = lambda name: spec['name_sanitize'].get(name, name)
        by_child = {j.find('child').get('link'): j for j in joints}
        links = {x.get('name') for x in tree.findall('link')}
        expressions = []
        # 使用 AST 读取正则表达式，不导入 Isaac，也不初始化 GPU。
        for node in ast.walk(ast.parse(config.read_text())):
            if isinstance(node, ast.keyword) and node.arg == 'joint_names_expr':
                expressions.extend(ast.literal_eval(node.value))
        memberships = {}
        chains = {}
        for hand, sites in zip(['left', 'right'], spec['sites']):
            hand_chains = {}
            for finger, site in zip(FINGERS, sites):
                if site is None:
                    hand_chains[finger] = []
                    continue
                link = site['body']
                assert link in links, (key, link)
                chain, visited = [], set()
                while link in by_child:
                    assert link not in visited, (key, link, 'cycle')
                    visited.add(link)
                    j = by_child[link]
                    if j.get('type') != 'fixed':
                        chain.append(norm(j.get('name')))
                    link = j.find('parent').get('link')
                chain.reverse()
                hand_chains[finger] = chain
            arm = next(c for c in hand_chains.values() if c)[:arm_dof]
            assert all(not c or c[:arm_dof] == arm for c in hand_chains.values())
            for i, name in enumerate(arm):
                memberships[name] = f'{hand}.arm.J{i+1}'
            hand_names = set(n for c in hand_chains.values() for n in c[arm_dof:])
            for name in hand_names:
                fs = [f for f, c in hand_chains.items() if name in c[arm_dof:]]
                if len(fs) > 1:
                    memberships[name] = f'{hand}.hand.common.{name}'
                else:
                    f = fs[0]
                    memberships[name] = f'{hand}.{f}.chain{hand_chains[f][arm_dof:].index(name)+1}'
            chains[hand] = {'arm': arm, 'fingers': {f: c[arm_dof:] for f, c in hand_chains.items()}}
        rows = []
        for j in joints:
            if j.get('type') == 'fixed':
                continue
            name = norm(j.get('name'))
            mimic = j.find('mimic')
            matched = any(re.fullmatch(expr, name) for expr in expressions)
            # “独立候选”只表示当前 URDF 非 mimic 且驱动正则覆盖，不冒充硬件或 USD 已验证。
            candidate = matched and mimic is None
            m = None if mimic is None else {'parent': norm(mimic.get('joint')),
                 'multiplier': float(mimic.get('multiplier', '1')), 'offset': float(mimic.get('offset', '0'))}
            row = dict(name=name, urdf_name=j.get('name'), structural_slot=memberships.get(name),
                       listed_active=name in spec['active_joint_names'], actuator_matched=matched,
                       independent_candidate=candidate, mimic=m,
                       axis=j.find('axis').get('xyz') if j.find('axis') is not None else '1 0 0',
                       origin=j.find('origin').attrib if j.find('origin') is not None else {},
                       limits=j.find('limit').attrib if j.find('limit') is not None else {},
                       semantic_sign=None)
            assert row['structural_slot'] is not None, (key, name, 'unassigned')
            rows.append(row)
        row_names = {r['name'] for r in rows}
        assert row_names == set(spec['full_joint_names']), key
        assert len(row_names) == len(rows)
        for row in rows:
            if row['mimic']:
                assert row['mimic']['parent'] in row_names
        candidates = {r['name'] for r in rows if r['independent_candidate']}
        assert len({r['structural_slot'] for r in rows}) == len(rows), key
        evidence = []
        for sample, v in samples.items():
            if v.get('robot_key') == key:
                evidence.append({'sample': sample, 'frames': v['frames'],
                    'action_shape': v['action_shape'],
                    'all_names_match': set(v['action_names']) == row_names,
                    'missing_candidates': sorted(candidates - set(v['action_names']))})
        result['robots'][key] = dict(title=title, arm_dof_per_side=arm_dof,
            listed_active_dim=spec['action_dim'], structural_candidate_dim=len(candidates),
            full_dim=len(rows), mimic_dim=sum(r['mimic'] is not None for r in rows),
            extra_candidates=sorted(candidates-set(spec['active_joint_names'])),
            listed_but_not_candidate=sorted(set(spec['active_joint_names'])-candidates),
            urdf=spec['urdf'], urdf_sha256=digest(path), config_sha256=digest(config),
            chains=chains, joints=rows, samples=evidence)
    return result


def render(data):
    out = ['# Bench2Dex 十二种本体：独立关节与统一动作槽位映射审计', '',
           '日期：2026-12-12。用途：下一轮架构讨论；本次没有修改动作头或启动训练。', '',
           '## 1. 结论与证据边界', '',
           '**十二种本体的 URDF 均已读取，全部非固定关节均已映射到左右臂、手指运动链或手部公共关节。** '
           '本文件给出可复查的原始名称、链位置、驱动覆盖、mimic 公式和 active 表差异。', '',
           '**这是结构映射审计，不是已经完成正方向标定的跨手解剖语义映射。** '
           '`chain1/2/...` 表示同一根手指从近端到远端的运动链次序，不能直接等同为 MCP/PIP/DIP；'
           '不同手的同一 chain 序号也不能直接共享一个语义槽位。URDF axis 是关节局部轴，不能仅凭 xyz 的正负认定屈曲方向。', '',
           '关键发现：', '',
           '- 五种本体的顶层 active 表与“当前 URDF 非固定、非 mimic、驱动正则覆盖”推导结果不一致。同一份官方 YAML 的 groups 分组 active_joint_names 并集也与顶层存在这五处差异。候选上限为 60，旧表上限为 56。两者都不能不经核查就作为最终监督维度。',
           '- Schunk 的 Finger_Spread 是共享驱动，能通过 mimic 影响其他手指；不能复制成几个独立侧摆监督。',
           '- 左右手必须从触觉 site 的真实 link 祖先链确定；原始文件可能先排右手。',
           '- Allegro 和 LEAP 各只有四条手指链，小指应缺失；Orca/Shadow 还有手内腕关节，不能误塞进机械臂或某根手指。',
           '- 本次样本元数据仅覆盖 Sharpa 与 RH5DG2；其余十种没有本次 HDF5 交叉验证。所有本体尚未做本次 USD 运行时、逐关节视觉运动和统一正方向验证。', '',
           '## 2. 数据来源和复现', '',
           f"- [官方源码固定版本](https://github.com/Bench2Dex/Bench2Dex/tree/{data['code_revision']})：`robots/active_dof_maps.yml`、`robots/<robot_key>.py`、`collector/tacmap_configs.py`。",
           f"- [官方资产固定版本](https://huggingface.co/datasets/Bench2Dex/Assets/tree/{data['asset_revision']})：每种本体 URDF。资产仅下载到数据盘。",
           '- 项目注册表：`configs/bench2dex/embodiments.json`。',
           '- 完整机器可读证据：[joint_mapping_audit.json](audits/bench2dex_joint_mapping_2026-12-12.json)，含每个关节的局部轴、限位、原点、mimic 和源文件 SHA256。',
           '- CPU 复现：`python3 scripts/data/audit_bench2dex_joint_mapping.py`。不依赖 Isaac 初始化。', '',
           '## 3. 十二种本体总览', '',
           '“候选”是静态推导的独立驱动集合；“旧表”是官方顶层 active 表。手部数量包含手内腕。', '',
           '| 本体 | 单侧臂 | 单侧手部候选 | 双侧旧表 | 双侧候选 | 全部非固定 | mimic | 一致性 |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in data['robots'].values():
        out.append(f"| {r['title']} | {r['arm_dof_per_side']} | {r['structural_candidate_dim']//2-r['arm_dof_per_side']} | {r['listed_active_dim']} | {r['structural_candidate_dim']} | {r['full_dim']} | {r['mimic_dim']} | {'有差异' if r['extra_candidates'] or r['listed_but_not_candidate'] else '静态一致'} |")
    out += ['', '```mermaid', 'flowchart LR', '  U[URDF 关节与 mimic] --> A[按指尖 link 反查运动链]',
            '  T[触觉 site 左右手及指身份] --> A', '  A --> B[左右臂 / 五指 / 手内腕 / 共享驱动]',
            '  C[驱动正则与 active 表] --> D[独立候选与差异审计]', '  B --> D',
            '  D --> E[动作名称与 USD 运行时核对]', '  E --> F[解剖语义与方向标定]',
            '  F --> G[最终统一槽位与 mask]', '```', '',
            '## 4. 建议的统一槽位规则（讨论稿）', '',
            '| 区域 | 槽位规则 | 当前证据状态 |', '|---|---|---|',
            '| 左右机械臂 | 每侧 J1–J7，按从基座到法兰的链顺序；六轴臂 J7 无效 | 链顺序已核对；不同臂的 Jn 不等价，保留本体身份 |',
            '| 拇指 | CMC 屈伸/侧摆、MCP 屈伸/侧摆、IP | 具名关节提供线索，数字关节和对掌轴需几何核对 |',
            '| 四长指 | MCP 屈伸/侧摆、PIP、DIP；小指可有掌弓 | 链身份已核对，不能强行把不同结构压成相同四轴 |',
            '| 手内腕 | 独立于机械臂的腕轴区域 | Orca 一轴、Shadow 两轴；跨本体轴语义待标定 |',
            '| 共享协同驱动 | 独立 hand.spread 等槽位 | Schunk Finger_Spread 必须保留一份监督 |',
            '| 从动关节 | 不给独立动作监督，按 mimic 拓扑恢复 | 本次已逐项提取公式 |',
            '| 存在但旧表排除的关节 | 标记 unresolved，不能假装物理不存在 | 等数据、USD 与控制接口核对后决定监督 mask |', '',
            '因此暂不锁定 64/80/94 维。先确定解剖槽位加共享驱动的容纳规则；最大原始动作维度不等于语义空间所需维度。', '',
            '```mermaid', 'flowchart TD', '  A[统一动作向量] --> L[左侧]', '  A --> R[右侧]',
            '  L --> B[机械臂 J1-J7]', '  L --> W[手内腕]', '  L --> F[拇指 食指 中指 无名指 小指]',
            '  L --> S[共享张开等协同驱动]', '  R --> Q[与左侧同一槽位定义]',
            '  F --> M[有独立控制且完成验证: mask=1]', '  F --> N[缺失或从动: mask=0]', '```', '',
            '状态输入和动作输出应采用同一语义顺序，归一化仍按机器人统计。缺失、从动与“未核实”须在配置中区分原因，不能仅靠数值 0 区分。', '',
            '## 5. 十二种本体逐项映射', '',
            '下面每项先列左右臂和五指链，再列每个非固定关节。`A`=旧表和静态候选一致；'
            '`Δ`=静态独立候选但旧表排除；`M`=URDF mimic；`P`=未被驱动覆盖。'
            '候选监督不是最终训练许可。局部 axis、限位和完整原点见 JSON。', '']
    for idx, (key, r) in enumerate(data['robots'].items(), 1):
        by_name = {x['name']: x for x in r['joints']}
        out += [f"### 5.{idx} {r['title']}", '', f"本体键：`{key}`。URDF：`{r['urdf']}`。", '',
                '| 部位 | 左侧原始名称（近端 → 远端） | 右侧原始名称（近端 → 远端） |', '|---|---|---|']
        fmt = lambda ns: ' → '.join('`'+n+'`' for n in ns) if ns else '缺失'
        out.append(f"| 机械臂 | {fmt(r['chains']['left']['arm'])} | {fmt(r['chains']['right']['arm'])} |")
        for f, label in zip(FINGERS, LABELS):
            out.append(f"| {label}祖先链（含手内公共关节） | {fmt(r['chains']['left']['fingers'][f])} | {fmt(r['chains']['right']['fingers'][f])} |")
        out += ['', f"旧表 {r['listed_active_dim']} 维；静态独立候选 {r['structural_candidate_dim']} 维；mimic {r['mimic_dim']} 维。", '']
        if r['extra_candidates']:
            out += ['**冲突关节：** '+', '.join('`'+n+'`' for n in r['extra_candidates'])+'。这些关节在本次 URDF 中不是 mimic，且被驱动配置覆盖；不能以旧表未列入为由判定为耦合。', '']
        if 'schunk' in key:
            out += ['**共享驱动：** `Finger_Spread` 虽位于小指祖先链，却通过 `index_spread`、`ring_spread` 的 mimic 控制食指和无名指。最终语义槽位应设为手级共享张开，而非小指独占侧摆。`Thumb_Opposition` 还通过 `j5` 影响其他链，应保留原控制自由度并记录耦合影响。', '']
        if 'shadow' in key:
            out += ['**不要照搬真实 Shadow 手的通用自由度说法：** 本次 Bench2Dex URDF 的手指关节没有 mimic 标签；是否存在 USD 层额外耦合需另外核对。', '']
        out += ['样本核对：'+ ('；'.join(f"`{s['sample']}`：{s['action_shape']}，名称集合一致={s['all_names_match']}" for s in r['samples']) if r['samples'] else '本次无该本体 HDF5 样本证据，仅完成静态核对。'), '',
                '| 原始关节（Isaac 名称） | 结构位置 | 状态 | 从动恢复公式 / 候选动作 |', '|---|---|---|---|']
        for j in r['joints']:
            m = j['mimic']
            tag = 'M' if m else ('A' if j['listed_active'] and j['independent_candidate'] else 'Δ' if j['independent_candidate'] else 'P')
            desc = f"q = {m['multiplier']:g} × `{m['parent']}` + ({m['offset']:g})" if m else '原生关节位置目标；统一正方向待核对'
            out.append(f"| `{j['name']}` | `{j['structural_slot']}` | {tag} | {desc} |")
        out.append('')
    out += ['## 6. 接入训练前仍要解决的三个问题', '',
            '1. **五处 active 表冲突。** 对照对应 HDF5 动作与 USD 的实际驱动/耦合定义；若数据记录了完整可控目标，不能按旧表静默丢列。即使某条演示的关节没有变化，也不能据此判为从动。',
            '2. **统一语义与正方向。** 对数字命名的轴及拇指特殊结构，用 FK 小幅扰动、关节局部坐标和图像核对，确定 FE/AA/对掌语义、零点与 sign；结果应写入显式映射，不由网络猜测。',
            '3. **训练和执行闭环一致。** 按 action_names 读取，mask 有效维度，反归一化和逆映射，再按拓扑恢复 mimic；检查原生→统一→原生往返，以及左右手不互换。', '',
            '本次没有将任何 `Δ` 自动加入或删除训练监督，也没有把结构 chain 编号作为已经验证的跨机器人共享语义。', '']
    return '\n'.join(out)


def main():
    data = audit()
    dst = ROOT / 'docs/audits/bench2dex_joint_mapping_2026-12-12.json'
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    md = ROOT / 'docs/bench2dex_joint_mapping_2026-12-12.md'
    md.write_text(render(data))
    print(md)
    print('robots', len(data['robots']), 'joints', sum(len(r['joints']) for r in data['robots'].values()),
          'conflicts', sum(bool(r['extra_candidates'] or r['listed_but_not_candidate']) for r in data['robots'].values()))

if __name__ == '__main__':
    main()
