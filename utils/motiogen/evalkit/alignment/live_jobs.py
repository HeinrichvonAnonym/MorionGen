"""Read experiment progress without importing or changing its implementation.

An output count is progress only. Complete receipts close a phase; neither a
running process nor a complete phase grants source admission or A qualification.
"""
from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path


def local_path(root, value):
    path = (Path(root) / value).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('Progress evidence is outside this worktree')
    return path


def process_is_running(process):
    """PID reuse must not make a stopped experiment appear to be running."""
    try:
        fields = Path(f'/proc/{int(process["pid"])}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[0] not in ('Z', 'X') and fields[19] == str(process['start_ticks'])
    except (OSError, ValueError, KeyError, IndexError):
        return False


def pipeline_job(reader, spec, running=None):
    phases = spec['phases']
    if not phases:
        raise ValueError('A pipeline needs registered phases')
    if running is None:
        running = process_is_running(spec['process'])
    completed_phases = 0
    last_link = None
    for phase in phases:
        receipt = local_path(reader.root, phase['receipt'])
        if receipt.exists():
            doc, last_link = reader.read(receipt)
            rows = doc[phase['receipt_rows']]
            if not isinstance(rows, list) or len(rows) != phase['total']:
                raise ValueError('Completed phase denominator differs: ' + phase['title'])
            completed_phases += 1
            continue
        count = 0
        if 'output_directory' in phase:
            directory = local_path(reader.root, phase['output_directory'])
            count = sum(p.is_file() for p in directory.glob(phase['output_glob']))
        elif 'log' in phase:
            log = local_path(reader.root, phase['log'])
            if log.exists():
                actors = set()
                for line in log.read_text().splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict) and 'actor' in row and 'validated_actions' in row:
                        actors.add(row['actor'])
                count = len(actors)
        if count > phase['total']:
            raise ValueError('Progress exceeds registered denominator')
        return {'title': spec['title'] + ' · ' + phase['title'],
                'state': 'running' if running else 'interrupted',
                'message': f'阶段回执 {completed_phases}/{len(phases)}；'
                           + ('输出数量自动读取，当前阶段尚无完成回执。' if running else '运行进程已结束，但阶段完成回执缺失，需核查日志。'),
                'completed': count, 'total': phase['total'], 'unit': phase['unit'],
                'updated_at': datetime.now(timezone.utc).isoformat(), 'A_qualified': False}
    return {'title': spec['title'] + ' · 全部阶段回执已生成', 'state': 'completed',
            'message': '实验已结束，结果仍需审阅；完成实验不代表 A 通过。',
            'completed': len(phases), 'total': len(phases), 'unit': '阶段',
            'evidence': last_link, 'updated_at': last_link['modified_at'], 'A_qualified': False}
