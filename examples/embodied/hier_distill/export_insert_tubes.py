"""Export Tracer v2 teacher trajectories; requires NumPy, OpenCV and Pillow."""
import argparse
import copy
import gzip
import json
import shutil
import tempfile
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def export(src, out, task_id=0, episode_id=0, horizon=10):
    src, out = src.resolve(), out.resolve()
    if out == src or src in out.parents:
        raise ValueError('Output must be outside the source episode')
    out.mkdir()
    def load(name):
        return json.loads((src / name).read_text())
    def logs(name):
        return [json.loads(line) for line in (src / name).read_text().splitlines() if line.strip()]
    meta, result, manifest = (load(n) for n in ('meta.json', 'result.json', 'sys1/manifest.json'))
    trace = logs('trace.jsonl')
    s2 = out / 'fast_rua'
    s2.mkdir()
    messages, samples = [], []
    episode = f"robodojo/{meta['suite']}/{meta['task']}/ep{episode_id:05d}"
    for msg in logs('transcript.jsonl'):
        reasoning = msg.pop('reasoning', None)
        if reasoning or msg.get('reasoning_content'):
            raise ValueError('Expected non-thinking transcript')
        if isinstance(msg['content'], list):
            for p in msg['content']:
                if p['type'] == 'image':
                    p['image'] = p.pop('frame')
        messages.append(msg)
        if msg['role'] != 'assistant':
            continue
        i = len(samples)
        msg['content'] = msg['content'] or ''
        call, = msg['tool_calls']
        fn = call['function']
        if isinstance(fn['arguments'], str):
            fn['arguments'] = json.loads(fn['arguments'])
        assert (fn['name'], fn['arguments']) == (trace[i]['tool'], trace[i]['arguments'])
        images = [p['image'] for t in messages if isinstance(t['content'], list)
                  for p in t['content'] if p['type'] == 'image']
        samples.append(dict(id=f'{episode}/t{i:03d}', tools=meta['tools'], images=images,
                            messages=copy.deepcopy(messages), meta=dict(benchmark='robodojo',
                            suite=meta['suite'], task=meta['task'], episode=episode, turn_index=i,
                            episode_success=result['success'])))
    assert len(samples) == len(trace) == result['llm_turns']
    for name in {p for row in samples for p in row['images']}:
        p = Path(name)
        if p.is_absolute() or '..' in p.parts or src not in (src / p).resolve().parents:
            raise ValueError(f'Invalid image reference: {p}')
        (s2 / p).parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src / p) as image:
            image.convert('RGB').load()
        shutil.copyfile(src / p, s2 / p)
    sft = s2 / 'decisions.jsonl'
    sft.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in samples))
    assert [json.loads(line) for line in sft.read_text().splitlines()] == samples

    with gzip.open(src / 'sys1' / manifest['steps_file'], 'rt') as stream:
        steps = [json.loads(line) for line in stream]
    assert len(steps) == result['steps'] == manifest['num_steps']
    assert all(s['step_idx'] == i for i, s in enumerate(steps))
    groups, links, end = [], [], 0
    for t in trace:
        a, b = t['sys1_span']
        assert a == end and a <= b <= len(steps)
        end = b
        assert all(s['source'] == t['tool'] and s['turn_idx'] == t['turn_idx'] for s in steps[a:b])
        if t['tool'] != 'vla_act':
            continue  # Retained as Sys2 targets/history, not Sys1 teacher actions.
        parts = [list(g) for _, g in groupby(steps[a:b], lambda s: (s['turn_idx'], s['rpc_chunk_id']))]
        assert len(parts) == t['result']['rpc_calls']
        assert all((s['turn_idx'], s['rpc_chunk_id']) == (t['turn_idx'], j)
                   for j, group in enumerate(parts) for s in group)
        links.append(dict(turn_idx=t['turn_idx'], step_span=[a, b], replay_span=[len(groups), len(groups) + len(parts)],
                          score_before=t['score_before'], score_after=t['score_after']))
        groups.extend(parts)
    assert end == len(steps)
    n = len(groups)
    anchors = [g[0]['step_idx'] for g in groups]
    wanted = set(anchors)
    executed = np.array([len(g) for g in groups], dtype=np.int64)
    assert n and executed.max() <= horizon
    actions = np.zeros((n, horizon, 14), dtype=np.float32)
    for i, group in enumerate(groups):
        a = np.asarray([s['action_q14'] for s in group], dtype=np.float32)
        assert a.shape == (len(group), 14) and np.isfinite(a).all()
        assert all(s['instruction'] == group[0]['instruction'] for s in group)
        actions[i, :len(group)] = a
    cols = dict(task_id=np.full(n, task_id, np.int64), episode_id=np.full(n, episode_id, np.int64),
                reset_state_id=np.full(n, meta['init_idx'], np.int64), chunk_index=np.arange(n, dtype=np.int64),
                success=np.full(n, result['success'], np.float32), executed=executed, actions=actions,
                state=np.asarray([g[0]['state_q14'] for g in groups], np.float32),
                prompt=np.asarray([g[0]['instruction'] for g in groups], dtype=np.str_))
    assert cols['state'].shape == (n, 14) and np.isfinite(cols['state']).all()
    for cam in ('head', 'left_wrist', 'right_wrist'):
        cap = cv2.VideoCapture(str(src / 'sys1' / f'cam_{cam}.mp4'))
        frames, j = [], 0
        try:
            assert cap.isOpened()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if j in wanted:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                j += 1
        finally:
            cap.release()
        assert j == len(steps) and len(frames) == n
        cols[f'{cam}_image'] = np.stack(frames)
    replay = out / 'loopengine_replay' / 'replay.npz'
    replay.parent.mkdir()
    np.savez_compressed(replay, **cols)
    with np.load(replay, allow_pickle=False) as saved:
        assert set(saved.files) == set(cols)
        for key, array in cols.items():
            np.testing.assert_array_equal(saved[key], array)
            assert saved[key].dtype == array.dtype
    report = dict(score=result['score'], success=result['success'], sys2_rows=len(samples),
                  sys2_image_counts=[len(s['images']) for s in samples], sys1_rows=n,
                  executed_histogram={str(k): int((executed == k).sum()) for k in set(executed.tolist())},
                  action_encoding='robodojo_abs_joint14', target_kind='executed_only',
                  padding='zeros outside executed; not original policy outputs',
                  task_id=task_id, episode_id=episode_id, anchors=anchors, handoffs=links,
                  columns={k: [list(v.shape), str(v.dtype)] for k, v in cols.items()})
    (out / 'conversion_report.json').write_text(json.dumps(report, indent=2) + '\n')


def batch(root, out, horizon, include_failed):
    root, out = root.resolve(), out.resolve()
    if out == root or root in out.parents:
        raise ValueError('Output must be outside the input tree')
    candidates = sorted(root.rglob('result.json'))
    out.mkdir()
    ids, entries = {}, []
    for episode_id, result_path in enumerate(candidates):
        src = result_path.parent
        if not (src / 'transcript.jsonl').is_file():
            continue
        result = json.loads(result_path.read_text())
        if not include_failed and not result['success']:
            continue
        task = (result['suite'], result['task'])
        task_id = ids.setdefault(task, len(ids))
        name = f'episode_{episode_id:05d}'
        entry = {'source': str(src), 'success': result['success']}
        try:
            with tempfile.TemporaryDirectory(dir=out) as scratch:
                dest = Path(scratch) / 'export'
                export(src, dest, task_id, episode_id, horizon)
                summary = json.loads((dest / 'conversion_report.json').read_text())
                dest.rename(out / name)
            entry.update(output=name, sys2_rows=summary['sys2_rows'], sys1_rows=summary['sys1_rows'])
        except Exception as exc:
            entry.update(error=f'{type(exc).__name__}: {exc}')
        entries.append(entry)
    (out / 'index.json').write_text(json.dumps(entries, indent=2) + '\n')
    print(f"Exported {sum('output' in e for e in entries)}/{len(entries)} episodes; see {out / 'index.json'}")
    if not any('output' in e for e in entries):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', action='store_true')
    parser.add_argument('--include-failed', action='store_true', help='Batch mode only; not a positive SFT recommendation')
    parser.add_argument('--horizon', type=int, default=10, help='Output chunk length, not the original policy horizon')
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error('--horizon must be positive')
    if args.batch:
        batch(args.source, args.output, args.horizon, args.include_failed)
    else:
        export(args.source, args.output, horizon=args.horizon)
