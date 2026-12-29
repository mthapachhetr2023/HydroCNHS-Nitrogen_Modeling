"""Compare compliance categories by 30-run mean MAC. Run as a module:
python -m revision_experiments.mac_tier_actions [--output-dir PATH]
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .config import POLICIES, SEEDS
from .make_manuscript_figure_final import reference_agent_records

ROOT = Path(__file__).resolve().parent / 'outputs'
TIERS = ('Low', 'Medium', 'High')
ACTIONS = ('Adopt', 'Buy', 'Penalty', 'Sold/compliant; BAU non-adoption')
COLORS = ('#2ca02c', '#258cbe', '#e63f35', '#929292')
LABELS = {'BAU': 'BAU', 'Cap_Trade': 'C&T', 'Hybrid': 'HYB'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    output = parser.parse_args().output_dir.resolve()
    dest = output / 'revision_figures'
    spatial = pd.read_csv(dest / 'FigS1_spatial_inputs.csv').sort_values('agent_id')
    if list(spatial.agent_id) != list(range(1, 331)):
        raise ValueError('Spatial input must contain unique agent IDs 1 through 330')
    mac = spatial.mac_usd_per_mg_mean.to_numpy(float)
    if not np.isfinite(mac).all() or (mac < 0).any():
        raise ValueError('MAC values must be finite and nonnegative')
    tier = np.where(mac < 5000, 'Low', np.where(mac <= 11860, 'Medium', 'High'))
    statuses = reference_agent_records(output)
    rows = []
    for name in TIERS:
        mask = tier == name
        n = int(mask.sum())
        if not n:
            raise ValueError(f'Empty tier: {name}')
        for policy in POLICIES:
            data = statuses[policy][:, mask, :]
            if data.shape != (len(SEEDS), n, 12):
                raise ValueError(f'Unexpected dimensions: {name}, {policy}')
            valid = ('Abate', '') if policy == 'BAU' else ('Abate', 'Buy', 'Penalty', 'Sell')
            if not np.isin(data, valid).all():
                raise ValueError(f'Unexpected categories: {name}, {policy}: {np.unique(data)}')
            keys = ('Abate', 'Buy', 'Penalty', '' if policy == 'BAU' else 'Sell')
            counts = np.stack([(data == key).sum(axis=(1, 2)) for key in keys], axis=1)
            if not (counts.sum(axis=1) == n * 12).all():
                raise ValueError('Categories do not partition agent-years')
            for i, seed in enumerate(SEEDS):
                for j, action in enumerate(ACTIONS):
                    rows.append(dict(tier=name, policy=LABELS[policy], seed=seed,
                                     n_agents=n, category=action, agent_years=int(counts[i, j]),
                                     share_percent=100 * counts[i, j] / (n * 12)))
    runs = pd.DataFrame(rows)
    summary = (runs.groupby(['tier', 'policy', 'n_agents', 'category'], sort=False)
               .share_percent.agg(mean_percent='mean', p05_percent=lambda x: x.quantile(.05),
                                  p95_percent=lambda x: x.quantile(.95), n_runs='size').reset_index())
    dest.mkdir(parents=True, exist_ok=True)
    runs.to_csv(dest / 'MAC_tier_actions_by_run.csv', index=False)
    summary.to_csv(dest / 'MAC_tier_actions_summary.csv', index=False)
    spatial.assign(mac_tier=tier).to_csv(dest / 'MAC_tier_agent_assignments.csv', index=False)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 11, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True, layout='constrained')
    for ax, name, subtitle in zip(axes, TIERS, ('< $5,000/Mg', '\\$5,000 to \\$11,860/Mg', '> $11,860/Mg')):
        bottom = np.zeros(3)
        for action, color in zip(ACTIONS, COLORS):
            values = np.array([summary.loc[(summary.tier == name) & (summary.policy == label)
                                      & (summary.category == action), 'mean_percent'].iloc[0]
                               for label in LABELS.values()])
            ax.bar(range(3), values, bottom=bottom, color=color, width=.67, label=action)
            bottom += values
        if not np.allclose(bottom, 100):
            raise ValueError('Shares do not sum to 100 percent')
        ax.set_title(f'{name} MAC (n = {int((tier == name).sum())})\n{subtitle}', fontsize=11, fontweight='bold')
        ax.set_xticks(range(3), list(LABELS.values()))
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Share of agent-years (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False, fontsize=10)
    fig.savefig(dest / 'FigS_MAC_tier_actions.png', dpi=300, facecolor='white')
    fig.savefig(dest / 'FigS_MAC_tier_actions.pdf', facecolor='white')
    plt.close(fig)
    print(summary.to_string(index=False))
    print(f'Outputs: {dest}')

if __name__ == '__main__':
    main()
