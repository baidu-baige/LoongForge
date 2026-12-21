# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Read the insert_tubes export through two CPU DataLoaders; no model weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer


def limit_observations(row, limit):
    """Keep the first observation and recent complete user-to-user interaction blocks."""
    if limit < 2:
        raise ValueError("At least two observation blocks are needed")
    messages = row["messages"]
    starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(starts) <= limit:
        return row
    paths = [p["image"] for m in messages if isinstance(m["content"], list)
             for p in m["content"] if p["type"] == "image"]
    if paths != row["images"]:
        raise ValueError(f"Malformed image sequence: {row['id']}")
    kept = messages[:starts[1]] + messages[starts[1-limit]:]
    images = [p["image"] for m in kept if isinstance(m["content"], list)
              for p in m["content"] if p["type"] == "image"]
    return dict(row, messages=kept, images=images)


class Decisions(Dataset):
    def __init__(self, path, history_observations=None):
        self.root = path.parent
        self.rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if history_observations is not None:
            self.rows = [limit_observations(row, history_observations) for row in self.rows]

    def supervised_indices(self):
        return [i for i, row in enumerate(self.rows) if not row.get("meta", {}).get("skip_sys2")]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        paths = [p['image'] for m in row['messages'] if isinstance(m['content'], list)
                 for p in m['content'] if p['type'] == 'image']
        if paths != row['images'] or row['messages'][-1]['role'] != 'assistant':
            raise ValueError(f"Malformed decision: {row['id']}")
        images = []
        for name in paths:
            with Image.open(self.root / name) as im:
                images.append(im.convert('RGB'))
        return row, images


def collate_decisions(examples, processor):
    ((row, images),) = examples  # This smoke does not batch variable-length vision/text.
    kwargs = dict(tools=row['tools'], tokenize=False, enable_thinking=False)
    messages = row['messages']
    pre = processor.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
    full = processor.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    if not full.startswith(pre):
        raise ValueError('Assistant prefix differs between prompt and full conversation')
    answer, end, tail = full[len(pre):].rpartition('<|im_end|>')
    if not end or tail.strip() or '<tool_call>' not in answer:
        raise ValueError('Expected one final rendered tool call')
    options = dict(images=images or None, return_tensors='pt', add_special_tokens=False)
    batch = processor(text=[full], **options)
    prefix_ids = processor(text=[pre], **options).input_ids
    target = processor.tokenizer.encode(answer + end, add_special_tokens=False)
    start = prefix_ids.shape[1]
    stop = start + len(target)
    if (not torch.equal(batch.input_ids[:, :start], prefix_ids)
            or batch.input_ids[0, start:stop].tolist() != target
            or batch.input_ids[0, stop:].tolist() != processor.tokenizer.encode(tail, add_special_tokens=False)):
        raise ValueError(f"Tokenized assistant supervision does not match the final answer: {row['id']}")
    batch['labels'] = torch.full_like(batch.input_ids, -100)
    batch.labels[:, start:stop] = batch.input_ids[:, start:stop]
    if len(batch.get('image_grid_thw', ())) != len(images):
        raise ValueError(f"Processed image count does not match the decision: {row['id']}")
    return batch


class Replay(Dataset):
    cameras = ('head_image', 'left_wrist_image', 'right_wrist_image')

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.columns = {k: data[k] for k in (*self.cameras, 'state', 'prompt', 'actions', 'executed')}
        n, horizon, dims = self.columns['actions'].shape
        assert dims == 14 and self.columns['state'].shape == (n, 14)
        assert all(len(v) == n for v in self.columns.values())
        assert np.all((self.columns['executed'] > 0) & (self.columns['executed'] <= horizon))

    def __len__(self):
        return len(self.columns['actions'])

    def __getitem__(self, index):
        return {key: value[index] for key, value in self.columns.items()}


def collate_replay(rows, tokenizer, vision):
    prompt = tokenizer([str(row['prompt']) for row in rows], padding='max_length',
                       max_length=200, truncation=True, return_tensors='pt')
    views = [vision([r[c] for r in rows], return_tensors='pt').pixel_values for c in Replay.cameras]
    actions = torch.from_numpy(np.stack([r['actions'] for r in rows]))
    state = torch.from_numpy(np.stack([r['state'] for r in rows]))
    executed = torch.tensor([int(r['executed']) for r in rows])
    return dict(images_list=views, state=state, actions=actions,
                action_valid=torch.arange(actions.shape[1])[None] < executed[:, None], **prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export_dir', type=Path)
    parser.add_argument('--sys2-processor', required=True)
    parser.add_argument('--sys1-processor', required=True)
    args = parser.parse_args()
    p = AutoProcessor.from_pretrained(args.sys2_processor, local_files_only=True)
    decisions = Decisions(args.export_dir / 'fast_rua/decisions.jsonl')
    if 1 not in decisions.supervised_indices():
        raise ValueError("The insert_tubes smoke test requires a supervised second decision")
    b2 = next(iter(DataLoader(decisions, batch_sampler=[[1]], collate_fn=lambda rows: collate_decisions(rows, p))))
    target = b2.labels[b2.labels != -100]
    answer = p.tokenizer.decode(target)
    assert len(b2.image_grid_thw) == 6 and 'vla_act' in answer and '180' in answer and '160' not in answer
    print('Sys2:', b2.input_ids.shape, b2.labels.shape, b2.pixel_values.shape, len(target), repr(answer))

    tok = AutoTokenizer.from_pretrained(args.sys1_processor, local_files_only=True)
    vis = AutoImageProcessor.from_pretrained(args.sys1_processor, local_files_only=True)
    replay = Replay(args.export_dir / 'loopengine_replay/replay.npz')
    b1 = next(iter(DataLoader(replay, batch_sampler=[[16, 30]], collate_fn=lambda rows: collate_replay(rows, tok, vis))))
    assert b1['action_valid'].sum(1).tolist() == [10, 5] and not b1['actions'][~b1['action_valid']].any()
    torch.testing.assert_close(b1['actions'][0], torch.from_numpy(replay[16]['actions']))
    print('Sys1:', b1['actions'].shape, b1['state'].shape, b1['input_ids'].shape,
          [list(x.shape) for x in b1['images_list']], b1['action_valid'].sum(1).tolist())


if __name__ == '__main__':
    main()
