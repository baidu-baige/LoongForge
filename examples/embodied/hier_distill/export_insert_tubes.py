# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Export Tracer v2 decisions and images. Paired Sys1 replays also require NumPy and OpenCV."""
import argparse
import copy
import gzip
import json
import shutil
import tempfile
from itertools import groupby
from pathlib import Path

from PIL import Image


def export(src, out, task_id=0, episode_id=0, horizon=10, tool_only=False, *, decisions_only=False):
    src, out = src.resolve(), out.resolve()
    if out == src or src in out.parents:
        raise ValueError('Output must be outside the source episode')
    out.mkdir()
    def load(name):
        return json.loads((src / name).read_text())
    def logs(name):
        return [json.loads(line) for line in (src / name).read_text().splitlines() if line.strip()]
    meta, result = load('meta.json'), load('result.json')
    if not decisions_only:
        manifest = load('sys1/manifest.json')
    trace = logs('trace.jsonl')
    s2 = out / 'fast_rua'
    s2.mkdir()
    messages, samples, owners = [], [], []
    episode = f"robodojo/{meta['suite']}/{meta['task']}/ep{episode_id:05d}"
    for msg in logs('transcript.jsonl'):
        reasoning = msg.pop('reasoning', None)
        reasoning_content = msg.pop('reasoning_content', None)
        if not tool_only and (reasoning or reasoning_content):
            raise ValueError('Expected non-thinking transcript')
        if isinstance(msg['content'], list):
            for p in msg['content']:
                if p['type'] == 'image':
                    p['image'] = p.pop('frame')
        messages.append(msg)
        if msg['role'] != 'assistant':
            continue
        i = len(samples)
        # One assistant response can dispatch several tools before seeing any results.
        # Preserve it as a single CE target. The trace has one entry per tool.
        msg['content'] = '' if tool_only else (msg['content'] or '')
        calls = msg.get('tool_calls') or []
        if not calls or (not tool_only and len(calls) != 1):
            raise ValueError(f'Expected tool call(s) at assistant turn {i}')
        if sum(c['function']['name'] == 'vla_act' for c in calls) > 1:
            raise ValueError(f'Multiple VLA delegations in one decision at {i}')
        skip_sys2 = False
        for call in calls:
            fn = call['function']
            if isinstance(fn['arguments'], str):
                fn['arguments'] = json.loads(fn['arguments'])
            j = len(owners)
            if j >= len(trace) or (fn['name'], fn['arguments']) != (trace[j]['tool'], trace[j]['arguments']):
                raise ValueError(f'Tool call and trace mismatch: {src}')
            outcome = trace[j]['result']
            if outcome.get('error') or outcome.get('outcome') in (
                    'refused', 'policy_error', 'localization_failed'):
                skip_sys2 = True
            owners.append(i)
        images = [p['image'] for t in messages if isinstance(t['content'], list)
                  for p in t['content'] if p['type'] == 'image']
        samples.append(dict(id=f'{episode}/t{i:03d}', tools=meta['tools'], images=images,
                            messages=copy.deepcopy(messages), meta=dict(benchmark='robodojo',
                            suite=meta['suite'], task=meta['task'], episode=episode, turn_index=i,
                            episode_success=result['success'], skip_sys2=skip_sys2)))
    if not (len(samples) == result['llm_turns'] and len(owners) == len(trace)):
        raise ValueError(f'Inconsistent assistant/trace count: {src}')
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
    if [json.loads(line) for line in sft.read_text().splitlines()] != samples:
        raise ValueError(f'Decision round trip failed: {src}')

    def write_report(**details):
        report = dict(trace_rows=len(trace), tool_only=tool_only, score=result['score'], success=result['success'],
                      sys2_rows=len(samples), sys2_image_counts=[len(s['images']) for s in samples],
                      task_id=task_id, episode_id=episode_id, **details)
        (out / 'conversion_report.json').write_text(json.dumps(report, indent=2) + '\n')

    if decisions_only:
        if not samples:
            raise ValueError(f'No Sys2 decisions: {src}')
        write_report(sys1_rows=0, decisions_only=True)
        return

    import cv2
    import numpy as np

    with gzip.open(src / 'sys1' / manifest['steps_file'], 'rt') as stream:
        steps = [json.loads(line) for line in stream]
    if not (len(steps) == result['steps'] == manifest['num_steps']):
        raise ValueError(f'Inconsistent step count: {src}')
    if not all(s['step_idx'] == i for i, s in enumerate(steps)):
        raise ValueError(f'Noncontiguous step indices: {src}')
    groups, links, end = [], [], 0
    for decision_index, t in zip(owners, trace):
        a, b = t['sys1_span']
        if not (a == end and a <= b <= len(steps)):
            raise ValueError(f'Inconsistent turn span: {src}')
        end = b
        if not all(s['source'] == t['tool'] and s['turn_idx'] == t['turn_idx'] for s in steps[a:b]):
            raise ValueError(f'Step source or turn mismatch: {src}')
        if t['tool'] != 'vla_act':
            continue  # Retained as Sys2 targets/history, not Sys1 teacher actions.
        parts = [list(g) for _, g in groupby(steps[a:b], lambda s: (s['turn_idx'], s['rpc_chunk_id']))]
        # The executor counts attempts before client.predict(). A terminal policy
        # error can leave one final request without any executed command.
        result_info = t['result']
        outcome = result_info.get('outcome')
        if 'executed_steps' in result_info and result_info['executed_steps'] != b - a:
            raise ValueError(f'Executed steps disagree with trace at decision {decision_index}: {src}')
        if a == b and result_info.get('error') and 'rpc_calls' not in result_info:
            # Argument validation may fail before the first RPC. Retain the empty alignment.
            unexecuted = 0
        else:
            unexecuted = result_info['rpc_calls'] - len(parts)
        if unexecuted and not (unexecuted == 1 and outcome == 'policy_error'
                               and result_info.get('executed_steps') == b - a):
            raise ValueError(f'RPC count disagrees with trace at decision {decision_index}')
        if not (
            all((s['turn_idx'], s['rpc_chunk_id']) == (t['turn_idx'], j)
                   for j, group in enumerate(parts) for s in group)
        ):
            raise ValueError(f'Invalid RPC numbering: {src}')
        links.append(dict(decision_index=decision_index, turn_idx=t['turn_idx'], step_span=[a, b],
                          replay_span=[len(groups), len(groups) + len(parts)],
                          outcome=outcome, unexecuted_rpcs=unexecuted,
                          score_before=t['score_before'], score_after=t['score_after']))
        groups.extend(parts)
    if end != len(steps):
        raise ValueError(f'Incomplete step coverage: {src}')
    n = len(groups)
    anchors = [g[0]['step_idx'] for g in groups]
    wanted = set(anchors)
    executed = np.array([len(g) for g in groups], dtype=np.int64)
    if not (n and executed.max() <= horizon):
        raise ValueError(f'No RPCs or horizon too small: {src}')
    actions = np.zeros((n, horizon, 14), dtype=np.float32)
    for i, group in enumerate(groups):
        a = np.asarray([s['action_q14'] for s in group], dtype=np.float32)
        if not (a.shape == (len(group), 14) and np.isfinite(a).all()):
            raise ValueError(f'Invalid action values or shape: {src}')
        if not all(s['instruction'] == group[0]['instruction'] for s in group):
            raise ValueError(f'Instruction changed inside an RPC: {src}')
        actions[i, :len(group)] = a
    cols = dict(task_id=np.full(n, task_id, np.int64), episode_id=np.full(n, episode_id, np.int64),
                reset_state_id=np.full(n, meta['init_idx'], np.int64), chunk_index=np.arange(n, dtype=np.int64),
                success=np.full(n, result['success'], np.float32), executed=executed, actions=actions,
                state=np.asarray([g[0]['state_q14'] for g in groups], np.float32),
                prompt=np.asarray([g[0]['instruction'] for g in groups], dtype=np.str_))
    if not (cols['state'].shape == (n, 14) and np.isfinite(cols['state']).all()):
        raise ValueError(f'Invalid state values or shape: {src}')
    for cam in ('head', 'left_wrist', 'right_wrist'):
        cap = cv2.VideoCapture(str(src / 'sys1' / f'cam_{cam}.mp4'))
        frames, j = [], 0
        try:
            if not cap.isOpened():
                raise ValueError(f'Cannot open camera video: {src}')
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if j in wanted:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                j += 1
        finally:
            cap.release()
        if not (j == len(steps) and len(frames) == n):
            raise ValueError(f'Camera/step alignment mismatch: {src}')
        cols[f'{cam}_image'] = np.stack(frames)
    replay = out / 'loopengine_replay' / 'replay.npz'
    replay.parent.mkdir()
    np.savez_compressed(replay, **cols)
    with np.load(replay, allow_pickle=False) as saved:
        if set(saved.files) != set(cols):
            raise ValueError(f'Unexpected archive columns: {src}')
        for key, array in cols.items():
            np.testing.assert_array_equal(saved[key], array)
            if saved[key].dtype != array.dtype:
                raise ValueError(f'Archive dtype mismatch: {src}')
    write_report(sys1_rows=n,
                 executed_histogram={str(k): int((executed == k).sum()) for k in set(executed.tolist())},
                 action_encoding='robodojo_abs_joint14', target_kind='executed_only',
                 padding='zeros outside executed; not original policy outputs',
                 anchors=anchors, handoffs=links,
                 columns={k: [list(v.shape), str(v.dtype)] for k, v in cols.items()})


def batch(root, out, horizon, include_failed, tool_only=False, *, decisions_only=False):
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
                export(src, dest, task_id, episode_id, horizon, tool_only=tool_only, decisions_only=decisions_only)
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
    parser.add_argument('--decisions-only', action='store_true',
                        help='Stage 1 only: export Sys2 decisions and images, including direct-control episodes. '
                             'Skip Sys1 logs, videos and replay. Use --batch to generate an index for sys2.py.')
    parser.add_argument('--include-failed', action='store_true', help='Batch mode only; not a positive SFT recommendation')
    parser.add_argument('--horizon', type=int, default=10, help='Output chunk length, not the original policy horizon')
    parser.add_argument('--tool-only', action='store_true',
                        help='Omit assistant prose and reasoning, preserving ordered calls in each response')
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error('--horizon must be positive')
    if args.batch:
        batch(args.source, args.output, args.horizon, args.include_failed, args.tool_only,
              decisions_only=args.decisions_only)
    else:
        export(args.source, args.output, horizon=args.horizon, tool_only=args.tool_only, decisions_only=args.decisions_only)
