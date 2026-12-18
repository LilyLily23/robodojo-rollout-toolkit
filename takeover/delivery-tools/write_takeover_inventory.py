#!/usr/bin/env python3
"""Build the delivery index from the sealed accepted takeover trees."""

from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path


TASKS = {
    'build_tower': '搭塔',
    'fold_clothes': '折衣',
    'pour_liquid_into_cup': '倒水',
    'put_bottles_into_dustbin': '丢瓶',
    'stack_bowls': '叠碗',
    'make_kong': '麻将做杠',
}


def load(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def describe(vla, cap, human):
    counts = dict.fromkeys(TASKS, 0)
    return {
        'human': {'path': 'arm4/human', 'format': 'LeRobot v2.1', 'episodes': sum(human.values()),
                  'by_task': counts | human, 'outcome_by_task': {'put_bottles_into_dustbin': 'source labels successful',
                                                               'stack_bowls': 'unlabeled'}},
        'vla': {'path': 'arm4/vla', 'format': 'RoboDojo replay', 'episodes': vla['unique_vla_sources'],
                'by_task': counts | vla['by_task'], 'suffix_actions': vla['suffix_steps'],
                'by_expert': vla['by_expert']},
        'cap': {'path': 'arm4/cap', 'format': 'LeRobot v3.0', 'episodes': cap['cohort_size'],
                'by_task': counts | cap['by_task'], 'frames': cap['total_frames']},
    }


def write_readme(root, datasets):
    lines = ['# 接管与原始轨迹交付', '', '有效接管数据位于 `arm4/`。', '',
             '| 任务 | 人接管 | 强 VLA 接管 | CAP 接管 |', '|---|---:|---:|---:|']
    for task, label in TASKS.items():
        counts = [str(datasets[name]['by_task'][task]) for name in ('human', 'vla', 'cap')]
        lines.append(f'| {label} | ' + ' | '.join(counts) + ' |')
    totals = ' | '.join(str(datasets[name]['episodes']) for name in ('human', 'vla', 'cap'))
    lines.extend([f'| 合计 | {totals} |', '',
                  '人接管丢瓶记录有成功标注，叠碗记录有实际介入但没有结果标注。', '',
                  '自主采集覆盖六项任务和六个 round。每个已验收的 round 发布到 `raw/round-XX/`，并附独立文件清单。',
                  '原始轨迹保留自主策略的实际成功与失败结果。', '',
                  '[接管数据索引](TAKEOVER_DATASETS.json) · [接管校验清单](TAKEOVER_SHA256SUMS)', ''])
    (root / 'README.md').write_text('\n'.join(lines), encoding='utf-8')


def start():
    root = Path(__file__).resolve().parent.parent / 'bundle'
    arm = root / 'arm4'
    vla = load(arm / 'vla/SUMMARY.json')
    cap = load(arm / 'cap/CAP_REPLAY_DELIVERY.json')
    source = arm / 'human'
    human = Counter()
    human_frames = Counter()
    for metadata in sorted(source.glob('*/meta/info.json')):
        info = load(metadata)
        episodes = records(metadata.with_name('episodes.jsonl'))
        parent = metadata.parent.parent.name
        task = next(task for task in ('put_bottles_into_dustbin', 'stack_bowls')
                    if task in parent or task == 'put_bottles_into_dustbin' and 'bottle' in parent)
        assert info['total_episodes'] == len(episodes) and info['total_frames'] == sum(ep['length'] for ep in episodes)
        assert all(ep['takeover_intervals'] and ep['human_frame_count'] > 0 for ep in episodes)
        assert task == 'stack_bowls' or all(ep['success'] is True for ep in episodes)
        human[task] += len(episodes)
        human_frames[task] += info['total_frames']
    assert human == {'put_bottles_into_dustbin': 54, 'stack_bowls': 175}
    assert human_frames == {'put_bottles_into_dustbin': 27312, 'stack_bowls': 91807}
    assert vla['by_outcome'] == {'accepted': 684} and cap['outcomes'] == {'accepted': 522}
    datasets = describe(vla, cap, human)
    datasets['human']['frames'] = sum(human_frames.values())
    for category, item in datasets.items():
        directory = arm / category
        assert item['episodes'] == sum(item['by_task'].values())
        manifest = directory / 'SHA256SUMS'
        if manifest.is_file():
            item['sha256_manifest'] = digest(manifest)
    data = {'delivery': 'delivery_20261201', 'datasets': datasets,
            'raw_plan': {'path': 'raw', 'takeover': False, 'rounds': 6, 'episodes_per_round': 1020,
                         'by_task_per_round': {task: 195 if task == 'make_kong' else 165 for task in TASKS}}}
    (root / 'TAKEOVER_DATASETS.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_readme(root, datasets)


if __name__ == '__main__':
    start()
