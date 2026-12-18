'''Episodic evaluation of a trained FSAR checkpoint on meta_test.

Loads ``best.pt`` (or any checkpoint produced by :mod:`meta_trainer`), reads
either pre-serialised episodes from ``data/episodes/meta_test/episodes.jsonl``
OR re-samples episodes with the saved config, then reports

- per-episode accuracies,
- mean ± 95% CI (Student-t),
- per-class confusion matrix.

Outputs land under ``outputs/results/<run_id>/`` as ``metrics.json`` plus a
confusion-matrix PNG. ``--speed-split beginner_to_expert`` (support from
p1–p31, query from p32–p55), ``expert_to_beginner`` or their same-level
counterparts ``beginner_to_beginner`` and ``expert_to_expert`` evaluate a skill
level scenario instead; its files get a ``_<mode>`` suffix, so they sit
next to the standard ones. ``--k-shot`` evaluates the checkpoint at another K
than its config (one supervised model, tested at K=1 and K=5); its files get a
``_<k>shot`` suffix. ``--head protonet`` scores the checkpoint's encoder with
the ProtoNet head instead of its own (supervised encoder + prototypes, which
isolates the training from the test-time classifier); its files get a
``_<head>`` suffix. ``--cl2n`` centres and L2-normalises the embeddings before
the ProtoNet head, as in SimpleShot; its files get a ``_cl2n`` suffix.

The encoder is frozen and the eval transform has no randomness, so each clip is
encoded once and every episode is scored on the stored embeddings.
'''
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.nn import functional as F

if __package__ in (None, ''):
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from src.data.episode_sampler import SPEED_MODES, EpisodeSampler  # noqa: E402
from src.data.loader import (  # noqa: E402
    ACTION_LABELS,
    PATH_COLUMNS,
    ThetisDataset,
    load_exclusions,
)
from src.models.base import EpisodicModel  # noqa: E402
from src.models.factory import METHODS, build_encoder, build_model  # noqa: E402
from src.training.meta_trainer import (  # noqa: E402
    EpisodeLoader,
    assemble_episode_tensors,
    build_eval_transform,
    select_device,
    set_global_seed,
)
from src.utils.metrics import accuracy_with_ci, per_class_confusion  # noqa: E402
from src.utils.viz import plot_confusion  # noqa: E402


def _iter_episodes_from_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _build_sampler(cfg: dict[str, Any], speed_split: str = 'none') -> EpisodeSampler:
    '''Meta_test sampler from the saved config.

    Falls back to ``n_way`` from ``episode.n_way`` when the config does not
    specify a test-time override.
    '''
    import pandas as pd  # noqa: PLC0415

    from src.data.episode_sampler import split_classes  # noqa: PLC0415

    seed = int(cfg['seed'])
    manifest_classes = sorted(
        pd.read_csv(Path(cfg['data']['manifest_path']).resolve(), usecols=['action_label'])['action_label'].unique()
    )
    universe = manifest_classes if manifest_classes else list(ACTION_LABELS)
    splits = split_classes(
        universe,
        train_n=int(cfg['data'].get('train_classes', 6)),
        val_n=int(cfg['data'].get('val_classes', 3)),
        test_n=int(cfg['data'].get('test_classes', 3)),
        seed=seed,
    )
    ep_cfg = cfg['episode']
    manifest_path = Path(cfg['data']['manifest_path']).resolve()
    modality = cfg['modalities'][0]
    return EpisodeSampler(
        manifest_path=manifest_path,
        n_way=int(ep_cfg.get('n_way_test', ep_cfg['n_way'])),
        k_shot=int(ep_cfg['k_shot']),
        q_query=int(ep_cfg['q_query']),
        splits=splits,
        seed=seed + 2,
        speed_split=speed_split,
        modality=modality,
        # same filter as training, so meta_test is not scored on blank clips or
        # on footage duplicated into both support and query
        exclude=load_exclusions(
            manifest_path, modality, enabled=bool(cfg['data'].get('exclude_defective', True))
        ),
        strict=False,
    )


def _iter_episodes_from_sampler(
    cfg: dict[str, Any],
    n_episodes: int,
    speed_split: str = 'none',
) -> tuple[list[dict[str, Any]], int]:
    '''Re-sample meta_test episodes using the saved config. Returns ``(episodes, n_way)``.'''
    sampler = _build_sampler(cfg, speed_split)
    eps = [sampler.sample_episode('meta_test', i) for i in range(n_episodes)]
    return eps, sampler.n_way


def encode_clips(
    model: EpisodicModel, loader: EpisodeLoader, sample_ids: Sequence[str], device: torch.device
) -> dict[str, torch.Tensor]:
    '''``sample_id → embedding``, encoding each clip once. Call under ``no_grad`` with the model in eval mode.'''
    # In eval() BatchNorm uses running stats, so the chunk size only bounds memory.
    chunk = model.encoder_batch_size or 16
    embeddings: dict[str, torch.Tensor] = {}
    for start in range(0, len(sample_ids), chunk):
        ids = sample_ids[start : start + chunk]
        embeddings.update(zip(ids, model.encoder(loader.load(ids).to(device)), strict=True))
    return embeddings


def center_and_normalize(
    embeddings: dict[str, torch.Tensor], center: torch.Tensor
) -> dict[str, torch.Tensor]:
    '''CL2N of SimpleShot (Wang et al. 2019): subtract the meta-train mean, then scale to unit L2 norm.'''
    return {sid: F.normalize(emb - center, dim=-1) for sid, emb in embeddings.items()}


def run_eval(
    checkpoint_path: str | Path,
    episodes_jsonl: str | Path | None,
    output_root: str | Path,
    n_episodes: int | None,
    device_arg: str | None,
    speed_split: str = 'none',
    k_shot: int | None = None,
    head: str | None = None,
    manifest_path: str | Path | None = None,
    dataset_root: str | Path | None = None,
    cl2n: bool = False,
) -> dict[str, Any]:
    '''Evaluate a checkpoint against ``meta_test`` episodes.

    ``k_shot`` overrides the config's K; ``head`` scores with another method's head,
    loading only the checkpoint's encoder (so the head must have no weights: protonet).
    ``manifest_path`` / ``dataset_root`` replace the paths saved in the checkpoint,
    which belong to the machine that trained it (``/kaggle/...``).
    ``cl2n`` applies :func:`center_and_normalize` before the ProtoNet head.
    '''
    ckpt_path = Path(checkpoint_path).resolve()
    blob = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg: dict[str, Any] = blob['config']
    for key, value in (('manifest_path', manifest_path), ('dataset_root', dataset_root)):
        if value is not None:
            cfg['data'][key] = str(value)
    if k_shot is not None:
        if episodes_jsonl is not None:
            raise ValueError('--k-shot re-samples the episodes; it cannot be combined with --episodes')
        cfg['episode']['k_shot'] = int(k_shot)
    if head is not None:
        cfg['method'] = head
        cfg.pop('model', None)  # the checkpoint head's kwargs don't apply to the new head
    if cl2n and cfg['method'] != 'protonet':
        raise ValueError(f"--cl2n needs the ProtoNet head (--head protonet); got method {cfg['method']!r}")
    modality = cfg['modalities'][0]
    if modality not in PATH_COLUMNS:
        raise ValueError(f'unknown modality {modality!r}')

    seed = int(cfg['seed'])
    set_global_seed(seed)
    device = select_device(device_arg)

    encoder_cfg = cfg.get('encoder', {})
    encoder = build_encoder(encoder_cfg, pretrained=False)
    model = build_model(cfg, encoder, encoder_batch_size=encoder_cfg.get('batch_size')).to(device)
    state = blob['model_state']
    if head is not None:  # strict load below fails loudly if the new head has weights of its own
        state = {k: v for k, v in state.items() if k.startswith('encoder.')}
    model.load_state_dict(state)
    model.eval()

    eval_transform = build_eval_transform(cfg['data'])
    dataset = ThetisDataset(
        manifest_path=Path(cfg['data']['manifest_path']).resolve(),
        modalities=[modality],
        dataset_root=Path(cfg['data']['dataset_root']).resolve(),
        transform=None,
        frame_count=int(cfg['data'].get('frame_count', 16)),
        return_tensors=True,
    )
    loader = EpisodeLoader(dataset, modality=modality, transform=eval_transform)

    if episodes_jsonl is not None:
        ep_path = Path(episodes_jsonl)
        episodes = list(_iter_episodes_from_jsonl(ep_path))
        if n_episodes is not None:
            episodes = episodes[:n_episodes]
        n_way = episodes[0]['n_way'] if episodes else int(cfg['episode'].get('n_way_test', cfg['episode']['n_way']))
    else:
        episodes, n_way = _iter_episodes_from_sampler(
            cfg,
            n_episodes if n_episodes is not None else int(cfg['episode'].get('episodes_meta_test', 1000)),
            speed_split,
        )

    accs: list[float] = []
    all_preds: list[int] = []
    all_labels: list[int] = []
    canonical_classes: list[str] = []

    with torch.no_grad():
        clip_ids = sorted({
            sid for ep in episodes for part in ('support', 'query') for ids in ep[part].values() for sid in ids
        })
        embeddings = encode_clips(model, loader, clip_ids, device)
        if cl2n:
            base = _build_sampler(cfg)  # for its clip pool: modality filter and exclusions, as in training
            base_ids = base.df.loc[base.df['action_label'].isin(base.splits['meta_train']), 'sample_id'].tolist()
            center = torch.stack(list(encode_clips(model, loader, base_ids, device).values())).mean(dim=0)
            embeddings = center_and_normalize(embeddings, center)
        # assemble_episode_tensors only calls .load(ids); here it returns embeddings instead of frames
        stored = SimpleNamespace(load=lambda ids: torch.stack([embeddings[sid] for sid in ids]))

        for ep in episodes:
            tensors = assemble_episode_tensors(stored, ep, device)
            out = model.score(
                tensors['support'],
                tensors['query'],
                tensors['support_labels'],
                tensors['query_labels'],
                n_way=int(ep.get('n_way', n_way)),
                class_names=tensors['classes'],
            )
            accs.append(out['accuracy'])
            # Map local (episode) class indices back to canonical class labels
            # for a global confusion matrix.
            classes_sorted: list[str] = list(ep['classes'])
            for cls in classes_sorted:
                if cls not in canonical_classes:
                    canonical_classes.append(cls)
            local_preds = out['preds'].detach().cpu().tolist()
            local_labels = tensors['query_labels'].detach().cpu().tolist()
            for p, l in zip(local_preds, local_labels, strict=True):
                pred_cls = classes_sorted[int(p)]
                true_cls = classes_sorted[int(l)]
                all_preds.append(canonical_classes.index(pred_cls))
                all_labels.append(canonical_classes.index(true_cls))

    mean, ci = accuracy_with_ci(accs)
    confusion = per_class_confusion(all_preds, all_labels, canonical_classes)

    run_id = cfg.get('run_id') or ckpt_path.parent.name
    results_dir = Path(output_root) / 'results' / run_id
    results_dir.mkdir(parents=True, exist_ok=True)
    parts = [
        None if k_shot is None else f'{k_shot}shot',
        head,
        'cl2n' if cl2n else None,
        None if speed_split == 'none' else speed_split,
    ]
    suffix = ''.join(f'_{part}' for part in parts if part)
    metrics_path = results_dir / f'metrics{suffix}.json'
    confusion_csv = results_dir / f'confusion{suffix}.csv'
    confusion_png = results_dir / f'confusion{suffix}.png'

    payload = {
        'run_id': run_id,
        'checkpoint': str(ckpt_path),
        'evaluated_at': _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds'),
        'method': cfg['method'],
        'cl2n': cl2n,
        'n_episodes': len(accs),
        'speed_split': speed_split,
        'n_way': int(n_way),
        'k_shot': int(cfg['episode']['k_shot']),
        'q_query': int(cfg['episode']['q_query']),
        'mean_accuracy': mean,
        'ci95_half_width': ci,
        'per_episode_accuracies': accs,
        'classes': canonical_classes,
    }
    metrics_path.write_text(json.dumps(payload, indent=2))
    confusion.to_csv(confusion_csv)
    if confusion.shape[0] >= 2:
        try:
            plot_confusion(confusion, confusion_png, normalize=True)
        except Exception as exc:  # noqa: BLE001 — plotting failure shouldn't kill the eval
            print(f'warning: failed to render confusion PNG: {exc}')

    print(f'meta_test{suffix}  acc = {mean:.4f}  ±  {ci:.4f}  (95% CI, n={len(accs)} episodes)')
    print(f'metrics → {metrics_path}')
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Evaluate a trained FSAR checkpoint on meta_test.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument(
        '--episodes',
        type=Path,
        default=None,
        help='Optional JSONL of pre-sampled episodes (e.g. data/episodes/meta_test/episodes.jsonl). '
        'If omitted, episodes are re-sampled deterministically from the saved config.',
    )
    parser.add_argument('--output-root', type=Path, default=Path('outputs'))
    parser.add_argument('--n-episodes', type=int, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument(
        '--manifest',
        type=Path,
        default=None,
        help="Manifest CSV, overriding the path saved in the checkpoint (needed when it was trained on "
        'another machine, e.g. Kaggle).',
    )
    parser.add_argument(
        '--dataset-root',
        type=Path,
        default=None,
        help='Dataset root, overriding the path saved in the checkpoint.',
    )
    parser.add_argument(
        '--k-shot',
        type=int,
        default=None,
        help="Support examples per class, overriding the checkpoint config's k_shot (files get a _<k>shot suffix).",
    )
    parser.add_argument(
        '--head',
        choices=sorted(METHODS),
        default=None,
        help="Score with this method's head, keeping only the checkpoint's encoder (e.g. protonet on a "
        'supervised encoder); the head must have no weights of its own. Files get a _<head> suffix.',
    )
    parser.add_argument(
        '--speed-split',
        choices=[mode for mode in SPEED_MODES if mode != 'both'],
        default='none',
        help='Skill-level scenario: which level the support comes from, and which the query comes from.',
    )
    parser.add_argument(
        '--cl2n',
        action='store_true',
        help='Centre the embeddings on the meta-train mean and L2-normalise them before the ProtoNet head '
        '(SimpleShot). Needs the protonet head. Files get a _cl2n suffix.',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    run_eval(
        checkpoint_path=args.checkpoint,
        episodes_jsonl=args.episodes,
        output_root=args.output_root,
        n_episodes=args.n_episodes,
        device_arg=args.device,
        speed_split=args.speed_split,
        k_shot=args.k_shot,
        head=args.head,
        manifest_path=args.manifest,
        dataset_root=args.dataset_root,
        cl2n=args.cl2n,
    )
    return 0


__all__ = ['main', 'run_eval']


if __name__ == '__main__':
    raise SystemExit(main())
