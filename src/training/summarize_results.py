'''Gather every meta-test evaluation into one CSV (accuracy, CI and per-class F1).

Reads the ``metrics*.json`` / ``confusion*.csv`` pairs that ``eval_episodic.py`` leaves
in ``outputs/results/<run_id>/`` and writes one row per evaluation. ``outputs/`` is
git-ignored, so this CSV is the versioned record of the reported numbers; rerun it
whenever a run is retrained or re-evaluated.

    python src/training/summarize_results.py
'''
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ''):
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from src.utils.metrics import per_class_f1  # noqa: E402

_RUN_ID = re.compile(r'^(?P<method>.+)_(?P<modality>rgb|depth|mask|skeleton2d|skeleton3d)(_5w\ds)?(_kaggle)?$')
KEY = ['method', 'modality', 'k_shot', 'speed_split']


def summarize(results_dir: Path) -> pd.DataFrame:
    rows = []
    for metrics_path in sorted(results_dir.glob('*/metrics*.json')):
        metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
        confusion = pd.read_csv(metrics_path.with_name(metrics_path.name.replace('metrics', 'confusion', 1)).with_suffix('.csv'), index_col=0)
        # a confusion.csv left over from an older evaluation would give F1 for the wrong model
        hit_rate = confusion.to_numpy().trace() / confusion.to_numpy().sum()
        if abs(hit_rate - metrics['mean_accuracy']) > 1e-6:
            raise ValueError(f'{metrics_path}: confusion matrix does not match mean_accuracy')

        run = _RUN_ID.match(metrics_path.parent.name)
        if run is None:
            raise ValueError(f'unrecognised run id: {metrics_path.parent.name}')
        method = run['method']
        if method == 'supervised':  # one checkpoint, scored with two heads
            method += '_protonet' if '_protonet' in metrics_path.stem else '_linear'
        if '_cl2n' in metrics_path.stem:
            method += '_cl2n'

        f1 = per_class_f1(confusion)
        row = {
            'method': method,
            'modality': run['modality'],
            'k_shot': metrics['k_shot'],
            'speed_split': metrics.get('speed_split', 'none'),  # files older than the flag are the standard scenario
            'run_id': metrics['run_id'],
            'metrics_file': str(metrics_path.relative_to(results_dir)),
            'n_episodes': metrics['n_episodes'],
            # Kaggle decodes with decord, a local run with OpenCV
            'evaluated_on': 'kaggle' if metrics['checkpoint'].startswith('/kaggle') else 'local',
            'accuracy': metrics['mean_accuracy'],
            'ci95': metrics['ci95_half_width'],
            'f1_macro': f1['f1'].mean(),
        }
        for stat in ('f1', 'precision', 'recall'):
            row.update({f'{stat}_{name}': value for name, value in f1[stat].items()})
        rows.append(row)

    table = pd.DataFrame(rows).sort_values(KEY, ignore_index=True)
    if table.duplicated(KEY).any():
        raise ValueError(f'more than one evaluation for:\n{table[table.duplicated(KEY, keep=False)][KEY]}')
    return table.round(4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--results-dir', type=Path, default=Path('outputs/results'))
    parser.add_argument('--output', type=Path, default=Path('experiments/results.csv'))
    args = parser.parse_args()
    table = summarize(args.results_dir)
    table.to_csv(args.output, index=False)
    print(f'{len(table)} evaluations -> {args.output}')


if __name__ == '__main__':
    main()
