"""Combine annual adoption, reduction and outlet loads from 30 reference runs.

Run: python -m revision_experiments.figure3_combined --output-dir PATH
"""
import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revision_experiments.config import POLICIES, SEEDS
from revision_experiments import journal_style
from revision_experiments.make_manuscript_figure_final import annual_metric
from revision_experiments.run_matrix import load_pickle

ROOT = Path(__file__).resolve().parent / 'outputs'
COLORS = {'BAU': '#0072b2', 'Cap_Trade': '#d55e00', 'Hybrid': '#009e73'}
LABELS = {'BAU': 'BAU', 'Cap_Trade': 'C&T', 'Hybrid': 'HYB'}
MARKERS = {'BAU': 's', 'Cap_Trade': '^', 'Hybrid': 'D'}
YEARS = np.arange(1, 13)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    root = parser.parse_args().output_dir.resolve()
    dest = root / 'revision_figures'
    dest.mkdir(parents=True, exist_ok=True)
    trajectories = pd.read_csv(root / 'tables' / 'annual_trajectories.csv')
    annuals = {}
    for policy in POLICIES:
        series = []
        for seed in SEEDS:
            f = root / f'reference_{policy}' / f'seed_{seed}' / 'annual.csv'
            df = pd.read_csv(f)
            if df.year.tolist() != list(range(2010, 2022)):
                raise ValueError(f'Expected years 2010 to 2021: {f}')
            series.append(df)
        annuals[policy] = series
    baseline = annuals['BAU'][0].baseline_tn_mg.to_numpy(float)
    for series in annuals.values():
        if not all(np.allclose(x.baseline_tn_mg, baseline) for x in series):
            raise ValueError('Counterfactual baseline differs among runs')
    baseline_dc = load_pickle(root / 'baseline.pkl.gz')
    outlet_2009 = float(np.asarray(baseline_dc.Nit_Y['Sb6_2'])[4])
    cap = outlet_2009 * (1 - .26 * YEARS / 12)

    journal_style.apply_style()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(journal_style.FULL_PAGE, 7.4), sharex=True)
    fig.subplots_adjust(left=.12, right=.87, bottom=.09, top=.91, hspace=.17)
    twin = top.twinx()
    for i, policy in enumerate(POLICIES):
        color = COLORS[policy]
        adopt, low, high = annual_metric(trajectories, f'reference_{policy}', 'adoption_rate', band='pct')
        x = YEARS + (i - 1) * .24
        top.bar(x, adopt*100, width=.24, color=color, alpha=.42, edgecolor=color, linewidth=.6)
        top.errorbar(x, adopt*100, yerr=[(adopt-low)*100, (high-adopt)*100],
                     fmt='none', ecolor='#444444', elinewidth=.8, capsize=2, zorder=4)
        red, low, high = annual_metric(trajectories, f'reference_{policy}', 'tn_reduction_pct', band='pct')
        twin.fill_between(YEARS, low, high, color=color, alpha=.14, linewidth=0)
        twin.plot(YEARS, red, color=color, marker=MARKERS[policy], linewidth=2, markersize=5)
        loads = np.stack([frame.policy_tn_mg.to_numpy(float) for frame in annuals[policy]])
        mean = loads.mean(axis=0)
        lo, hi = np.percentile(loads, [5,95], axis=0)
        bottom.fill_between(YEARS, lo, hi, color=color, alpha=.16, linewidth=0)
        bottom.plot(YEARS, mean, color=color, linewidth=2,
                    linestyle='-.' if policy == 'BAU' else '-')
    bottom.plot(YEARS, baseline, color='black', linewidth=1.8, linestyle='--')
    bottom.plot(YEARS, cap, color='purple', linewidth=1.8, linestyle=':')
    top.set_ylim(0, 110)
    twin.set_ylim(bottom=0)
    top.set_ylabel('BMP adoption rate (%)')
    twin.set_ylabel('TN reduction (%)')
    bottom.set_ylabel('Outlet TN load (Mg/yr)')
    bottom.set_xlabel('Simulation year')
    bottom.set_xticks(YEARS)
    bottom.set_xlim(.5, 12.5)
    for ax in (top, bottom):
        ax.grid(True, color='#dddddd', linestyle='--', linewidth=.6)
        ax.set_axisbelow(True)
    for ax, label in ((top, '(a)'), (bottom, '(b)')):
        ax.text(.012, .97, label, transform=ax.transAxes, ha='left', va='top',
                fontsize=13, fontweight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=.7, pad=2))
    handles = [Line2D([0],[0],color=COLORS[p],marker=MARKERS[p],linewidth=2,label=LABELS[p]) for p in POLICIES]
    handles += [Patch(facecolor='#999999',alpha=.3,label='5th–95th percentile'),
                Patch(facecolor='#888888',alpha=.45,label='Bars: adoption'),
                Line2D([0],[0],color='#444444',linewidth=2,label='Lines: TN reduction')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.995), ncol=3,
               frameon=False, columnspacing=1.3, handlelength=2.0, fontsize=9)
    bottom.legend(handles=[
        Line2D([0],[0],color='#444444',linewidth=2,label='Policy TN load'),
        Line2D([0],[0],color='black',linestyle='--',linewidth=1.8,label='No-new-BMP baseline'),
        Line2D([0],[0],color='purple',linestyle=':',linewidth=1.8,label='2009-based outlet cap'),
    ], loc='upper right', frameon=True, facecolor='white', framealpha=.95, fontsize=9)
    journal_style.save(fig, dest / 'Fig3_a_b')
    print(dest / 'Fig3_a_b.png')
    print(dest / 'Fig3_a_b.pdf')

if __name__ == '__main__':
    main()
