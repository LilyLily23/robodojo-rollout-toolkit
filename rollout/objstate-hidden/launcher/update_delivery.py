#!/usr/bin/env python3
"""Update both delivery indexes after a source seal is confirmed on both receivers."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import NamedTemporaryFile


LOCAL = Path('/media/star/Work/Sim/delivery_20261201')
A100 = Path('/mnt/public/hhx/Sim/delivery_20261201')
WORK = LOCAL.parent / '.delivery-20261201-stage/probe-2round'
ROUNDS = ('round-03', 'round-04')
FILES = ('README.md', 'TAKEOVER_DATASETS.json', 'TAKEOVER_SHA256SUMS')
MARKER = '计划中的六轮新增自主采集已暂停。'
SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=9',
       '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2', 'dev113']


def digest(data):
    return sha256(data).hexdigest()


def read_local(root):
    if root.resolve(strict=True) != root:
        raise ValueError(f'Unexpected delivery root {root}')
    return {name: (root / name).read_bytes().decode() for name in FILES}


def install(root, update):
    for name, content in update.items():
        destination = root / name
        if destination.resolve(strict=True) != destination:
            raise ValueError(f'Invalid index path {destination}')
        if destination.read_text() == content:
            continue
        with NamedTemporaryFile(mode='w', encoding='utf-8', prefix=f'.{name}.', dir=root, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temp.chmod(destination.stat().st_mode & 0o777)
        temp.replace(destination)


def verify_reports(root, reports):
    for name, report in reports.items():
        if name not in ROUNDS or report['totals']['episodes'] != 1020 or report['round'] != name:
            raise ValueError(f'Unexpected round report {name}')
        inventory = root / 'raw' / name / '_integrity/inventory.json'
        if digest(inventory.read_bytes()) != report['seal']:
            raise ValueError(f'Round seal mismatch at {inventory}')


def updated(old, reports):
    doc = json.loads(old['TAKEOVER_DATASETS.json'])
    tasks = doc['raw_plan']['by_task_per_round']
    doc['raw_probe'] = {'checkpoint': 'RoboDojo-sim-arx_x5-joint-0/59999', 'autonomous': True,
                        'planned_rounds': ['round-03', 'round-04'], 'planned_episodes': 2040,
                        'published_rounds': len(reports), 'status': 'complete' if len(reports) == 2 else 'collecting',
                        'episodes_per_round': 1020, 'by_task_per_round': tasks,
                        'simulator': {'fold_clothes': 'Isaac Sim 5.1 on workstation 4090',
                                      'other_tasks': 'Isaac Sim 6.2 on Slurm 4090'},
                        'rounds': {name: {'path': f'raw/{name}', 'seal': report['seal'], 'totals': report['totals']}
                                   for name, report in reports.items()}}
    bullets = '\n'.join(f'- [{name}](raw/{name}/_integrity/inventory.json) 含 1,020 条，'
                        f'{report["totals"]["queries"]:,} 次策略查询。' for name, report in reports.items())
    section = ('## 新增 π0.5 探针轨迹\n\n' + bullets + '\n\n'
               '每条包括三路视频、动作、逐步物体状态，以及 `probe/alignment.jsonl` 和逐查询 hidden 数组。'
               '索引记录每次查询的三路录像帧、真实 RPC、执行区间和完整 50 步预测的对应关系。'
               '每次查询的 `probe/hidden/query-XXXXXX/arrays.npz` 可用 `numpy.load(..., allow_pickle=False)` 打开。'
               '下表四组张量用小端 `uint16` 保存原始 BF16 位模式，通过 `array.view(ml_dtypes.bfloat16)` 读取。\n\n'
               '| 数组 | 形状 | 各轴含义 |\n'
               '|---|---|---|\n'
               '| `vlm_pooled` | `[19,4,2048]` | 18 个 block 和最终归一化输出，头相机、左腕、右腕、有效文本，特征 |\n'
               '| `ae_pooled` | `[19,10,1024]` | 18 个 block 和最终归一化输出，10 个去噪步，特征 |\n'
               '| `ae_final_tokens` | `[10,50,1024]` | 去噪步，动作位置，最终归一化特征 |\n'
               '| `ae_selected_tokens` | `[3,2,50,1024]` | 第 6、12、16 个 block，第 1、10 个去噪步，动作位置，特征 |\n\n'
               '`denoise_t` 保存模型使用的去噪时刻。`token_ids` 和 `token_mask` 对应实际模型输入。'
               '指令和状态掩码仅在 `text_span_known` 为真时用于区间分析。`predicted_actions` 保留 float64 的 `[50,14]` 预测，'
               '执行前缀以对齐索引的半开区间为准。终局结果读取 `episode.json` 的 `real_verdict.verdict`。'
               '按同一 `task/selector/layout` 对两轮分组，可避免相同布局跨训练集和测试集。\n\n'
               '折衣使用本机 RTX 4090 和 Isaac Sim 5.1。其余任务使用 Slurm RTX 4090 和 Isaac Sim 6.2。'
               '倒液复用了原始碰撞网格和 6,072 粒子初始化，仿真版本差异仍可能影响物理轨迹和渲染。'
               '麻将的支持臂仍使用任务自带轨迹，cuRobo 改为按需初始化。\n\n')
    readme = old['README.md']
    footer = '[接管数据索引]'
    heading = '## 新增 π0.5 探针轨迹'
    end = readme.index(footer)
    if heading in readme:
        start = readme.index(heading)
    else:
        start = readme.index(MARKER) + len(MARKER) + len('\n\n')
    readme = readme[:start] + section + readme[end:]
    data = {'README.md': readme, 'TAKEOVER_DATASETS.json': json.dumps(doc, ensure_ascii=False, indent=2) + '\n'}
    manifest = old['TAKEOVER_SHA256SUMS']
    for name, text in data.items():
        pattern = rf'^[a-f0-9]{{64}}  {re.escape(name)}$'
        manifest, count = re.subn(pattern, f'{digest(text.encode())}  {name}', manifest, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f'Unexpected takeover manifest entry for {name}')
    data['TAKEOVER_SHA256SUMS'] = manifest
    return data


def main():
    if sys.argv[1:] == ['--remote']:
        payload = json.load(sys.stdin)
        verify_reports(A100, payload['reports'])
        old = read_local(A100)
        if updated(old, payload['reports']) != payload['update']:
            raise ValueError('A100 and local delivery index contents differ')
        install(A100, payload['update'])
        print(json.dumps({name: digest(value.encode()) for name, value in read_local(A100).items()}))
        return
    reports = {}
    for name in ROUNDS:
        receipt = WORK / f'{name}.published.json'
        if receipt.is_file():
            reports[name] = json.loads(receipt.read_bytes())
    if not reports:
        return
    verify_reports(LOCAL, reports)
    update = updated(read_local(LOCAL), reports)
    source = Path(__file__).read_text()
    remote_command = 'python3 -Bu -c ' + shlex.quote(source) + ' --remote'
    expected = {name: digest(text.encode()) for name, text in update.items()}
    payload = json.dumps(dict(reports=reports, update=update)).encode()
    actual = json.loads(subprocess.check_output([*SSH, remote_command], input=payload, timeout=45))
    if actual != expected:
        raise ValueError('A100 index hashes differ from the intended index')
    install(LOCAL, update)
    if {name: digest(text.encode()) for name, text in read_local(LOCAL).items()} != expected:
        raise ValueError('Local index hashes differ from the intended index')
    print(json.dumps({'published_rounds': list(reports), 'index_hashes': expected}))


if __name__ == '__main__':
    main()
