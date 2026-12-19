"""AFM training on true ten-frame windows and closed-loop NS evaluation."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from afm.models.afm import build_model
from afm.data.normalization import normalization_from_state
from afm.training.schedules import build_optimizer_scheduler


HISTORY = 10
HORIZON = 10
FORMAT = 'afm-ns-10to1-v1'


def _synchronized_time(device):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


def training_timing(history):
    """Summarize completed training epochs, preserving missing legacy timings."""
    seconds = [row['epoch_time_seconds'] for row in history if row.get('epoch_time_seconds') is not None]
    measured = math.fsum(seconds) if seconds else None
    return {
        'completed_epochs': len(history),
        'timed_epochs': len(seconds),
        'measured_training_seconds': measured,
        'mean_epoch_time_seconds': measured / len(seconds) if seconds else None,
        'total_training_seconds': measured if len(seconds) == len(history) else None,
    }


def _check_frames(value, frames):
    if value.ndim != 4 or len(value) == 0 or value.shape[1] != frames:
        raise ValueError(f'Expected [batch,{frames},height,width]; received {tuple(value.shape)}')


def teacher_windows(trajectories):
    """Return physical windows and next frames, ordered by sample then start."""
    _check_frames(trajectories, HISTORY + HORIZON)
    # unfold adds the window dimension after the two spatial axes.
    histories = trajectories[:, :-1].unfold(1, HISTORY, 1).movedim(-1, 2)
    targets = trajectories[:, HISTORY:].unsqueeze(2)
    return histories.flatten(0, 1), targets.flatten(0, 1)


def _ratios(error, reference, dims):
    numerator = torch.linalg.vector_norm(error, dim=dims)
    denominator = torch.linalg.vector_norm(reference, dim=dims).clamp_min(1e-12)
    return numerator / denominator


def training_step(model, trajectories, normalizer, optimizer, scheduler, *, chunk_size, grad_clip):
    """All true windows in one trajectory batch contribute to one update."""
    if chunk_size < 1:
        raise ValueError('window_chunk_size must be positive')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    inputs, targets = teacher_windows(trajectories)
    sample_count = len(targets)
    total = targets.new_zeros(())
    forward = getattr(model, 'forward_checkpointed', model)
    try:
        for first in range(0, sample_count, chunk_size):
            chunk = slice(first, first + chunk_size)
            target = targets[chunk]
            prediction = normalizer.decode_target(forward(normalizer.encode_input(inputs[chunk])))
            if prediction.shape != target.shape:
                raise ValueError('AFM must output exactly one field for each input window')
            weighted_loss = _ratios(prediction - target, target, (1, 2, 3)).sum() / sample_count
            if not torch.isfinite(weighted_loss):
                raise FloatingPointError('Non-finite loss in a true-history window')
            weighted_loss.backward()
            total.add_(weighted_loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        raise
    return float(total)


def rollout(model, history):
    """Take ten steps using only the encoded initial window and model outputs."""
    _check_frames(history, HISTORY)
    predictions = []
    for _ in range(HORIZON):
        next_frame = model(history)
        if next_frame.shape != history[:, :1].shape:
            raise ValueError(f'Unexpected next-frame shape {tuple(next_frame.shape)}')
        predictions.append(next_frame)
        history = torch.cat((history[:, 1:], next_frame), dim=1)
    return torch.cat(predictions, dim=1)


def trajectory_errors(predictions, targets):
    """Physical-space joint and per-frame norms; retain the sample dimension."""
    _check_frames(targets, HORIZON)
    if predictions.shape != targets.shape:
        raise ValueError('Predicted and true spacetime fields must have identical shapes')
    difference = predictions - targets
    return _ratios(difference, targets, (1, 2, 3)), _ratios(difference, targets, (2, 3))


@torch.inference_mode()
def score_batch(model, trajectories, normalizer):
    _check_frames(trajectories, HISTORY + HORIZON)
    model.eval()
    history = normalizer.encode_input(trajectories[:, :HISTORY])
    predictions = normalizer.decode_target(rollout(model, history))
    return trajectory_errors(predictions, trajectories[:, HISTORY:])


def score_dataset(model, trajectories, normalizer, *, device, batch_size):
    _check_frames(trajectories, HISTORY + HORIZON)
    joint_rows, step_rows = [], []
    for batch in trajectories.split(batch_size):
        joint, per_step = score_batch(model, batch.to(device), normalizer)
        joint_rows.append(joint.cpu())
        step_rows.append(per_step.cpu())
    return torch.cat(joint_rows), torch.cat(step_rows)


def _atomic(path, writer):
    # On Windows the temporary file must be closed before replacement.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _text(path, content):
    _atomic(path, lambda tmp: tmp.write_bytes(content.encode('utf-8')))


def _json(path, value):
    _text(path, json.dumps(value, indent=2, allow_nan=False) + '\n')


def _rng_state(device):
    # Convert numpy's uint32 array to plain data for torch's weights-only loader.
    name, keys, pos, has_gaussian, cached_gaussian = np.random.get_state()
    return {
        'python': random.getstate(), 'numpy': (name, keys.tolist(), pos, has_gaussian, cached_gaussian),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    }


def _restore_rng(state, device):
    random.setstate(state['python'])
    name, keys, pos, has_gaussian, cached_gaussian = state['numpy']
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gaussian, cached_gaussian))
    torch.set_rng_state(state['torch'])
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)


def _prepare(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def _protocol_config(config):
    """Compare the settings for this run independently of its location and seed queue."""
    data = {key: value for key, value in config['data'].items() if key != 'file'}
    return {**{key: value for key, value in config.items() if key not in {'output_root', 'seeds'}}, 'data': data}


def _checkpoint(path, config, seed):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['format'] != FORMAT or _protocol_config(state['config']) != _protocol_config(config) or state['seed'] != seed:
        raise ValueError('Checkpoint protocol, configuration or seed does not match this run')
    batch_size = config['training']['batch_size']
    scheduled_steps = math.ceil(config['data']['train_samples'] / batch_size) * config['training']['epochs']
    if (state['scheduler']['total_steps'] != scheduled_steps
            or state['scheduler']['last_epoch'] != state['updates']
            or state['updates'] != state['epoch'] * math.ceil(state['train_count'] / batch_size)):
        raise ValueError('Checkpoint scheduler, epoch and optimizer update counts do not match the plan')
    return state


def _write_scores(config, seed, epoch, run_dir, model, test_data, normalizer, device, *,
                  history=None, checkpoint_name='last.pt', checkpoint_sha256=None):
    batch_size = int(config['training']['batch_size'])
    started = _synchronized_time(device)
    joint, per_step = score_dataset(model, test_data, normalizer, device=device, batch_size=batch_size)
    evaluation_seconds = _synchronized_time(device) - started
    if not (torch.isfinite(joint).all() and torch.isfinite(per_step).all()):
        raise FloatingPointError('Non-finite score during closed-loop evaluation')
    metrics = {
        'format': FORMAT, 'seed': seed, 'epoch': epoch, 'n_test': len(joint), 'checkpoint': checkpoint_name,
        'mean_joint_relative_l2': joint.double().mean().item(),
        'per_step_mean_relative_l2': per_step.double().mean(dim=0).tolist(),
        'evaluation_seconds': evaluation_seconds,
    }
    if 'ablation' in config:
        metrics.update(task=config['task'], variant=config['ablation']['variant'])
    if checkpoint_sha256 is not None:
        metrics['checkpoint_sha256'] = checkpoint_sha256
    if history is not None:
        metrics['training_timing'] = training_timing(history)
    rows = io.StringIO(newline='')
    writer = csv.writer(rows, lineterminator='\n')
    writer.writerow(['sample_id', 'joint_relative_l2', *[f'frame_{i}' for i in range(11, 21)]])
    first_id = config['data']['train_samples']
    for index, (value, steps) in enumerate(zip(joint.tolist(), per_step.tolist())):
        writer.writerow([first_id + index, value, *steps])
    _text(run_dir / 'per_sample.csv', rows.getvalue())
    _json(run_dir / 'metrics.json', metrics)
    print(f"seed {seed} epoch {epoch}: mean joint relative L2 {metrics['mean_joint_relative_l2']:.8f} "
          f"({len(joint)} samples), evaluation {evaluation_seconds:.3f}s", flush=True)
    return metrics


def evaluate(config, seed, device, run_dir, test_data, *, checkpoint=None, checkpoint_sha256=None):
    """Load frozen weights and checkpoint statistics before scoring."""
    _prepare(seed)
    run_dir, device = Path(run_dir), torch.device(device)
    checkpoint = run_dir / 'last.pt' if checkpoint is None else Path(checkpoint)
    state = _checkpoint(checkpoint, config, seed)
    if (state['epoch'] != config['training']['epochs'] or state['train_count'] != config['data']['train_samples']
            or state['updates'] != state['scheduler']['total_steps'] or len(test_data) != config['data']['test_samples']):
        raise ValueError('Official evaluation requires the complete data split and final optimizer update')
    model = build_model(config, seed=seed).to(device)
    model.load_state_dict(state['model'])
    normalizer = normalization_from_state(state['normalization'])
    return _write_scores(config, seed, state['epoch'], run_dir, model, test_data, normalizer, device,
                         history=state['history'], checkpoint_name=checkpoint.name, checkpoint_sha256=checkpoint_sha256)


def train(config, seed, device, run_dir, train_data, test_data, normalizer, *,
          resume=False, stop_after_epoch=None, evaluate_after=True):
    """Run from scratch or resume an atomically published epoch checkpoint."""
    _prepare(seed)
    device, run_dir = torch.device(device), Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / 'last.pt'
    if checkpoint.exists() and not resume:
        raise FileExistsError(f'{checkpoint} already exists; resume the seed instead')
    training = config['training']
    epochs, batch_size = int(training['epochs']), int(training['batch_size'])
    steps = math.ceil(len(train_data) / batch_size)
    scheduled_steps = math.ceil(config['data']['train_samples'] / batch_size)
    until = epochs if stop_after_epoch is None else int(stop_after_epoch)
    if not (1 <= until <= epochs):
        raise ValueError('stop_after_epoch must lie inside the fixed training schedule')
    if until == epochs and (len(train_data) != config['data']['train_samples'] or len(test_data) != config['data']['test_samples']):
        raise ValueError('A formal run requires the full training and test split')
    model = build_model(config, seed=seed).to(device)
    optimizer, scheduler, plan = build_optimizer_scheduler(model, config, scheduled_steps)
    history = []
    start_epoch = 1
    if resume:
        state = _checkpoint(checkpoint, config, seed)
        if state['train_count'] != len(train_data):
            raise ValueError('Training set size differs from the checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        normalizer = normalization_from_state(state['normalization'])
        _restore_rng(state['rng'], device)
        history = state['history']
        start_epoch = state['epoch'] + 1
        del state
    _json(run_dir / 'resolved_config.json', {'seed': seed, 'config': config, 'normalization': normalizer.state_dict(),
                                            'updates_per_epoch': steps, 'schedule_updates_per_epoch': scheduled_steps,
                                            'planned_updates': plan['total_steps']})
    for epoch in range(start_epoch, until + 1):
        started = _synchronized_time(device)
        # Epoch-local permutation is reproducible after a move or interrupted epoch.
        generator = torch.Generator().manual_seed(seed + 1_000_003 * epoch)
        permutation = torch.randperm(len(train_data), generator=generator)
        weighted_loss = 0.0
        for ids in permutation.split(batch_size):
            loss = training_step(model, train_data.index_select(0, ids).to(device), normalizer, optimizer, scheduler,
                                 chunk_size=int(training['window_chunk_size']), grad_clip=float(training['grad_clip']))
            weighted_loss += loss * len(ids)
        mean_loss = weighted_loss / len(train_data)
        epoch_seconds = _synchronized_time(device) - started
        history.append({'epoch': epoch, 'train_loss': mean_loss, 'updates': epoch * steps,
                        'learning_rate': optimizer.param_groups[0]['lr'], 'epoch_time_seconds': epoch_seconds})
        payload = {
            'format': FORMAT, 'config': config, 'seed': seed, 'epoch': epoch, 'updates': epoch * steps,
            'train_count': len(train_data), 'normalization': normalizer.state_dict(), 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'rng': _rng_state(device),
            'history': history,
        }
        _atomic(checkpoint, lambda tmp: torch.save(payload, tmp))
        _json(run_dir / 'history.json', history)
        print(f'seed {seed} epoch {epoch}/{epochs}: loss {mean_loss:.8f}, updates {epoch * steps}, '
              f'training {epoch_seconds:.3f}s', flush=True)
    if until == epochs and evaluate_after:
        return _write_scores(config, seed, epochs, run_dir, model, test_data, normalizer, device, history=history)
    return {'seed': seed, 'epoch': history[-1]['epoch'], 'updates': history[-1]['updates']}
