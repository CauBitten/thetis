'''Build the tables and figures of the article's Results section.

Reads ``experiments/results.csv`` (written by ``summarize_results.py``) and, for the
paired differences and the confusion matrices, the per-evaluation files in
``outputs/results``. Writes LaTeX tabulars to ``<output>/tables`` and PDF figures to
``<output>/figures``; ``main.tex`` pulls them in with ``\\input`` / ``\\includegraphics``.

    python src/training/summarize_results.py && python src/training/article_results.py
'''
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

if __package__ in (None, ''):
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from src.utils.metrics import accuracy_with_ci  # noqa: E402

KEY = ['method', 'modality', 'k_shot', 'speed_split']
K_SHOTS = (1, 5)
MODALITIES = {'rgb': 'RGB', 'depth': 'Profundidade', 'mask': 'Silhueta', 'skeleton2d': 'Esqueleto 2D', 'skeleton3d': 'Esqueleto 3D'}
METHODS = {
    'protonet': 'ProtoNet',
    'trx': 'TRX',
    'mvp_shot': 'MVP-Shot',
    'safsar': 'SAFSAR',
    'supervised_protonet': 'Sup. + protótipo',
    'supervised_linear': 'Sup. + linear',
}
CLASSES = {  # THETIS label: (LaTeX column header, figure tick label)
    'backhand2hands': ('\\textit{Backhand} com duas mãos', 'Backhand\n2 mãos'),
    'forehand_volley': ('Voleio de \\textit{forehand}', 'Voleio de\nforehand'),
    'slice_service': ('Saque com \\textit{slice}', 'Saque\nslice'),
}

INK, MUTED, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
# Small multiples put any two series side by side, and only three hues of the palette stay
# distinguishable that way (colour-blind readers included). So MVP-Shot and SAFSAR, the two
# methods that use text, share a hue and differ by marker and dash; the supervised reference
# takes the text ink. Marker, dash and fill keep every series apart in greyscale print too.
SERIES = {  # method: (colour, marker, dashes, filled marker)
    'protonet': ('#257de0', 'o', '-', True),
    'trx': ('#f47230', '^', '-', True),
    'mvp_shot': ('#00b894', 's', '-', True),
    'safsar': ('#00b894', 'D', (0, (3, 1.5)), True),
    'supervised_protonet': (INK, 'v', '-', True),
    'supervised_linear': (INK, 'v', (0, (3, 1.5)), False),
}


def series_style(method: str) -> dict:
    colour, marker, dashes, filled = SERIES[method]
    return {
        'color': colour, 'linestyle': dashes, 'linewidth': 1.6, 'marker': marker, 'markersize': 6.5,
        # a filled marker gets a ring in the surface colour so it stays legible where it crosses a line
        'markerfacecolor': colour if filled else 'white',
        'markeredgecolor': 'white' if filled else colour,
        'markeredgewidth': 0.9 if filled else 1.3,
    }
BLUES = LinearSegmentedColormap.from_list(
    'blues', ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
)


def pct(value: float, signed: bool = False) -> str:
    '''0.9131 -> "91,3". ``signed`` adds a typographic plus or minus, for differences.'''
    points = round(100 * value, 1)
    text = f'{abs(points):.1f}'.replace('.', ',')
    if not signed or points == 0:
        return text
    return ('$-$' if points < 0 else '$+$') + text


def write_table(path: Path, header: list[str], blocks: dict[str, dict[str, list[str]]]) -> None:
    '''booktabs tabular with one titled block of rows per entry of ``blocks``.'''
    width = len(header)
    lines = [
        '% Gerado por src/training/article_results.py; não editar à mão.',
        f'\\begin{{tabular}}{{@{{}}l{"c" * (width - 1)}@{{}}}}',
        '\\toprule',
        ' & '.join(header) + ' \\\\',
    ]
    for title, rows in blocks.items():
        lines += ['\\midrule', f'\\multicolumn{{{width}}}{{@{{}}l}}{{{title}}} \\\\']
        lines += [' & '.join([label, *cells]) + ' \\\\' for label, cells in rows.items()]
    lines += ['\\bottomrule', '\\end{tabular}', '']
    path.write_text('\n'.join(lines), encoding='utf-8')


def episodes(t: pd.DataFrame, results_dir: Path, method: str, modality: str, k: int) -> np.ndarray:
    '''Per-episode accuracies of one evaluation in the standard scenario.'''
    metrics = json.loads((results_dir / t.loc[(method, modality, k, 'none')].metrics_file).read_text(encoding='utf-8'))
    return np.asarray(metrics['per_episode_accuracies'])


def accuracy_blocks(t: pd.DataFrame, results_dir: Path) -> dict[str, dict[str, list[str]]]:
    '''Accuracy ± CI in the standard scenario; bold marks the best of each column and its ties.

    A tie is a configuration whose per-episode difference to the best has a 95% CI that
    includes zero: every configuration is scored on the same episodes, so the paired
    difference is the test the text uses for every comparison.
    '''
    blocks = {}
    for k in K_SHOTS:
        rows: dict[str, list[str]] = {name: [] for name in METHODS.values()}
        for modality in MODALITIES:
            column = {method: t.loc[(method, modality, k, 'none')] for method in METHODS}
            best = max(column, key=lambda method: column[method].accuracy)
            best_episodes = episodes(t, results_dir, best, modality, k)
            for method, row in column.items():
                value = pct(row.accuracy)
                mean, half_width = accuracy_with_ci(best_episodes - episodes(t, results_dir, method, modality, k))
                if mean <= half_width:  # the best itself has a zero difference
                    value = f'\\textbf{{{value}}}'
                rows[METHODS[method]].append(f'{value} $\\pm$ {pct(row.ci95)}')
        blocks[f'$K = {k}$'] = rows
    return blocks


def paired_blocks(t: pd.DataFrame, results_dir: Path) -> dict[str, dict[str, list[str]]]:
    '''Controlled comparison: mean per-episode difference, with its own 95% CI.

    The two configurations of a pair are scored on the same 1,000 episodes, so the
    difference is taken episode by episode before averaging.
    '''

    pairs = {
        'Treinamento episódico: ProtoNet $-$ Sup. + protótipo': ('protonet', 'supervised_protonet'),
        'Classificador: Sup. + protótipo $-$ Sup. + linear': ('supervised_protonet', 'supervised_linear'),
        'Normalização: Sup. + protótipo com CL2N $-$ Sup. + protótipo': ('supervised_protonet_cl2n', 'supervised_protonet'),
        'Treinamento episódico: ProtoNet $-$ Sup. + protótipo com CL2N': ('protonet', 'supervised_protonet_cl2n'),
    }
    blocks = {}
    for title, (first, second) in pairs.items():
        rows = {}
        for k in K_SHOTS:
            cells = []
            for modality in MODALITIES:
                mean, half_width = accuracy_with_ci(
                    episodes(t, results_dir, first, modality, k) - episodes(t, results_dir, second, modality, k)
                )
                cells.append(f'{pct(mean, signed=True)} $\\pm$ {pct(half_width)}')
            rows[f'$K = {k}$'] = cells
        blocks[title] = rows
    return blocks


def f1_blocks(t: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    '''F1 per class and macro F1 in the standard scenario, averaged over the five modalities.'''
    columns = [f'f1_{name}' for name in CLASSES] + ['f1_macro']
    mean = t.xs('none', level='speed_split').groupby(['k_shot', 'method'])[columns].mean()
    return {
        f'$K = {k}$': {METHODS[method]: [pct(value) for value in mean.loc[(k, method)]] for method in METHODS}
        for k in K_SHOTS
    }


def level_blocks(t: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    '''Accuracy change against the standard scenario: beginner→expert / expert→beginner.'''
    blocks = {}
    for k in K_SHOTS:
        rows = {}
        for method, name in METHODS.items():
            cells = []
            for modality in MODALITIES:
                standard = t.loc[(method, modality, k, 'none')].accuracy
                change = [t.loc[(method, modality, k, split)].accuracy - standard for split in ('beginner_to_expert', 'expert_to_beginner')]
                cells.append(' / '.join(pct(value, signed=True) for value in change))
            rows[name] = cells
        blocks[f'$K = {k}$'] = rows
    return blocks


SCENARIOS = {  # speed_split: column header (support→query)
    'none': 'Padrão',
    'beginner_to_beginner': 'I$\\rightarrow$I',
    'expert_to_beginner': 'E$\\rightarrow$I',
    'beginner_to_expert': 'I$\\rightarrow$E',
    'expert_to_expert': 'E$\\rightarrow$E',
}


def scenario_blocks(t: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    '''Accuracy in each level scenario, averaged over the five modalities.'''
    mean = t.groupby(['k_shot', 'method', 'speed_split']).accuracy.mean()
    return {
        f'$K = {k}$': {name: [pct(mean.loc[(k, method, split)]) for split in SCENARIOS] for method, name in METHODS.items()}
        for k in K_SHOTS
    }


def style_axes(ax: plt.Axes) -> None:
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)


def plot_accuracy_curve(t: pd.DataFrame, path: Path) -> None:
    '''Accuracy against the number of support examples per class, one panel per modality.'''
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.3), sharey=True, layout='constrained')
    # Close results would hide each other's markers, so each series sits slightly off its K.
    dodge = np.linspace(-0.3, 0.3, len(SERIES))
    for ax, (modality, title) in zip(axes.flat, MODALITIES.items(), strict=False):
        for offset, method in zip(dodge, SERIES, strict=True):
            ax.plot(
                [k + offset for k in K_SHOTS],
                [100 * t.loc[(method, modality, k, 'none')].accuracy for k in K_SHOTS],
                solid_capstyle='round', clip_on=False, **series_style(method),
            )
        ax.set_title(title, loc='left', color=INK, fontsize=8.5)
        ax.set_xlim(0.3, 5.7)
        ax.set_xticks(K_SHOTS)
        ax.set_ylim(50, 100)
        ax.set_yticks(range(50, 101, 10))
        ax.grid(axis='y', color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        style_axes(ax)

    legend_ax = axes.flat[-1]
    legend_ax.axis('off')

    def handles(methods: list[str]) -> list[Line2D]:
        return [Line2D([], [], **series_style(m)) for m in methods]

    names = {**METHODS, 'supervised_protonet': 'Classificador de protótipo', 'supervised_linear': 'Classificador linear'}
    for anchor, title, methods in (
        (1.0, 'Métodos de FSAR', ['protonet', 'trx', 'mvp_shot', 'safsar']),
        (0.38, 'Modelo supervisionado', ['supervised_protonet', 'supervised_linear']),
    ):
        legend = legend_ax.legend(
            handles(methods), [names[m] for m in methods], title=title, loc='upper left', bbox_to_anchor=(0.0, anchor),
            frameon=False, alignment='left', handlelength=3.2, labelcolor=INK, borderaxespad=0,
        )
        legend.get_title().set_color(MUTED)
        legend_ax.add_artist(legend)

    fig.supxlabel('Exemplos de suporte por classe ($K$)', color=MUTED, fontsize=8)
    fig.supylabel('Acurácia (%)', color=MUTED, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_supervised_curves(logs_dir: Path, path: Path) -> None:
    '''Training and validation accuracy of the supervised model per epoch, one panel per modality.'''
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.3), sharex=True, sharey=True, layout='constrained')
    train_style = {'color': MUTED, 'linewidth': 1.2}
    val_style = {'color': INK, 'linewidth': 1.6, 'marker': 'o', 'markersize': 4,
                 'markeredgecolor': 'white', 'markeredgewidth': 0.7}
    best_style = {'linestyle': 'none', 'marker': 'o', 'markersize': 7.5, 'color': SERIES['trx'][0],
                  'markeredgecolor': 'white', 'markeredgewidth': 1.0}
    for ax, (modality, title) in zip(axes.flat, MODALITIES.items(), strict=False):
        log = json.loads((logs_dir / f'supervised_{modality}_kaggle' / 'training.json').read_text(encoding='utf-8'))
        epochs = log['epochs']
        val = [(e['epoch'], 100 * e['val_acc']) for e in epochs if 'val_acc' in e]
        ax.plot([e['epoch'] for e in epochs], [100 * e['train_acc'] for e in epochs], **train_style)
        ax.plot(*zip(*val, strict=True), clip_on=False, **val_style)
        ax.plot(log['best_epoch'], 100 * log['best_val_acc'], clip_on=False, zorder=3, **best_style)
        ax.set_title(title, loc='left', color=INK, fontsize=8.5)
        ax.set_xlim(0, 50)
        ax.set_xticks(range(0, 51, 10))
        ax.set_ylim(40, 100)
        ax.set_yticks(range(40, 101, 10))
        ax.grid(axis='y', color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        style_axes(ax)

    legend_ax = axes.flat[-1]
    legend_ax.axis('off')
    legend_ax.legend(
        [Line2D([], [], **train_style), Line2D([], [], **val_style), Line2D([], [], **best_style)],
        ['Treinamento (6 classes)', 'Meta-validação (3-$way$ 5-$shot$)', 'Ponto usado no teste'],
        loc='upper left', frameon=False, handlelength=3.2, labelcolor=INK, borderaxespad=0,
    )
    fig.supxlabel('Época', color=MUTED, fontsize=8)
    fig.supylabel('Acurácia (%)', color=MUTED, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_grid(t: pd.DataFrame, results_dir: Path, path: Path, k: int = 1) -> None:
    '''Row-normalised confusion matrices in the standard scenario, summed over the modalities.'''
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.5), sharex=True, sharey=True, layout='constrained')
    ticks = [label for _, label in CLASSES.values()]
    names = {**METHODS, 'supervised_protonet': 'Supervisionado + protótipo', 'supervised_linear': 'Supervisionado + linear'}
    for ax, method in zip(axes.flat, METHODS, strict=True):
        counts = sum(
            pd.read_csv(
                results_dir / t.loc[(method, modality, k, 'none')].metrics_file.replace('metrics', 'confusion', 1).replace('.json', '.csv'),
                index_col=0,
            ).loc[list(CLASSES), list(CLASSES)]
            for modality in MODALITIES
        )
        share = 100 * counts.div(counts.sum(axis=1), axis=0).to_numpy()
        ax.pcolormesh(share, cmap=BLUES, vmin=0, vmax=100, edgecolors='white', linewidth=1.5)
        for (row, col), value in np.ndenumerate(share):
            ax.text(col + 0.5, row + 0.5, f'{value:.1f}'.replace('.', ','), ha='center', va='center',
                    color='white' if value >= 55 else INK, fontsize=8)
        ax.set_title(names[method], loc='left', color=INK, fontsize=8.5)
        ax.set_xticks(np.arange(3) + 0.5, ticks)
        ax.set_yticks(np.arange(3) + 0.5, ticks)
        ax.set_aspect('equal')
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
    axes[0, 0].invert_yaxis()  # shared axis: first class on the top row, as in a printed matrix
    fig.supxlabel('Classe prevista', color=MUTED, fontsize=8)
    fig.supylabel('Classe real', color=MUTED, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--results-csv', type=Path, default=Path('experiments/results.csv'))
    parser.add_argument('--results-dir', type=Path, default=Path('outputs/results'))
    parser.add_argument('--logs-dir', type=Path, default=Path('experiments/logs'))
    parser.add_argument('--output', type=Path, default=Path('docs/article'))
    args = parser.parse_args()

    t = pd.read_csv(args.results_csv).set_index(KEY).sort_index()
    expected = pd.MultiIndex.from_product([METHODS, MODALITIES, K_SHOTS, SCENARIOS]).append(
        pd.MultiIndex.from_product([['supervised_protonet_cl2n'], MODALITIES, K_SHOTS, ['none']])
    )
    missing = expected.difference(t.index)
    if len(missing) or (t.n_episodes != 1000).any():
        raise SystemExit(f'incomplete results: {len(missing)} missing evaluations {list(missing)[:5]}, or n_episodes != 1000')

    tables, figures = args.output / 'tables', args.output / 'figures'
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 8, 'pdf.fonttype': 42})

    modality_header = list(MODALITIES.values())
    write_table(tables / 'resultados.tex', ['Método', *modality_header], accuracy_blocks(t, args.results_dir))
    write_table(tables / 'controlada.tex', ['Diferença', *modality_header], paired_blocks(t, args.results_dir))
    write_table(tables / 'f1.tex', ['Método', *(header for header, _ in CLASSES.values()), 'F1 macro'], f1_blocks(t))
    write_table(tables / 'nivel.tex', ['Método', *modality_header], level_blocks(t))
    write_table(tables / 'cenarios.tex', ['Método', *SCENARIOS.values()], scenario_blocks(t))
    plot_accuracy_curve(t, figures / 'curva.pdf')
    plot_confusion_grid(t, args.results_dir, figures / 'confusao.pdf')
    plot_supervised_curves(args.logs_dir, figures / 'supervisionado.pdf')
    print(f'5 tables -> {tables}, 3 figures -> {figures}')


if __name__ == '__main__':
    main()
