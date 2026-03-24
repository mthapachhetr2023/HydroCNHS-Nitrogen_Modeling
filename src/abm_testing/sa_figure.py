import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# Set publication style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.dpi': 300,
    #'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Load data
results_dir = "/Users/madanthapachhetri/Lehigh University Dropbox/Madan Thapa Chhetri/Project1/PhD Research/HydroCNHS/src/abm_testing/sensitivity_results"
combined = pd.read_csv(results_dir + '/Combined' + '/combined_sobol_summary.csv')

# Filter for nitrogen reduction only
nit_data = combined[combined['Output'] == 'nitrogen_reduction_pct'].copy()

# Create figure
fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=False)

# Color palette - professional
colors = {
    'a': '#2E86AB',                    # Deep blue (social)
    'final_target_reduction': '#A23B72',  # Magenta (policy)
    'epsilon': '#F18F01',              # Orange (RL)
    'learning_rate': '#C73E1D',        # Red (RL)
    'discount_factor': '#3B1F2B',      # Dark (RL)
    'subsidy_rate': '#28A745',         # Green (economic)
    'penalty_multiplier': '#FFC300',   # Gold (economic)
}

# Prettier parameter names
param_labels = {
    'a': 'Social Influence (α)',
    'final_target_reduction': 'Reduction Target',
    'epsilon': 'Exploration Rate (ε)',
    'learning_rate': 'Learning Rate',
    'discount_factor': 'Discount Factor',
    'subsidy_rate': 'Subsidy Rate',
    'penalty_multiplier': 'Penalty Multiplier'
}

scenarios = ['BAU', 'Cap_Trade', 'Hybrid']
scenario_titles = ['BAU\n(Voluntary Program)', 'Cap-and-Trade\n(Market Mechanism)', 'Hybrid\n(Social + Market)']

for idx, (scenario, title) in enumerate(zip(scenarios, scenario_titles)):
    ax = axes[idx]
    scenario_data = nit_data[nit_data['Scenario'] == scenario].copy()
    
    # Sort by ST value descending (largest on top)
    scenario_data = scenario_data.sort_values('ST', ascending=True)
    
    params = scenario_data['Parameter'].values
    st_vals = scenario_data['ST'].values
    st_conf = scenario_data['ST_conf'].values
    s1_vals = scenario_data['S1'].values
    
    # Debug print
    print(f'{scenario}: {list(zip(params, st_vals))}')
    
    y_pos = np.arange(len(params))
    
    bar_colors = [colors.get(p, 'gray') for p in params]
    labels = [param_labels.get(p, p) for p in params]
    
    # Total-order bars
    bars = ax.barh(y_pos, st_vals, height=0.6, color=bar_colors, alpha=0.85, 
                   xerr=st_conf, capsize=4, error_kw={'elinewidth': 1.5, 'capthick': 1.5})
    
    # First-order markers (show direct vs interaction effects)
    ax.scatter(s1_vals, y_pos, color='white', edgecolor='black', s=80, zorder=5, 
               marker='D', linewidth=1.5, label='First-order (S₁)' if idx == 0 else '')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Sobol Total-Order Index (Sₜ)')
    ax.set_title(title, fontweight='bold', pad=10)
    ax.set_xlim(-0.05, 1.15)
    ax.axvline(0, color='gray', linewidth=0.5, linestyle='--')
    ax.grid(True, axis='x', alpha=0.3, linestyle=':')

axes[0].set_ylabel('Model Parameter')

# Legend
legend_elements = [
    mpatches.Patch(facecolor=colors['a'], label='Social Influence', alpha=0.85),
    mpatches.Patch(facecolor=colors['final_target_reduction'], label='Reduction Target', alpha=0.85),
    #mpatches.Patch(facecolor=colors['subsidy_rate'], label='Subsidy Rate', alpha=0.85),
    mpatches.Patch(facecolor=colors['epsilon'], label='Exploration Rate', alpha=0.85),
    #mpatches.Patch(facecolor=colors['learning_rate'], label='RL: Learning Rate', alpha=0.85),
    #mpatches.Patch(facecolor=colors['discount_factor'], label='RL: Discount Factor', alpha=0.85),
    #mpatches.Patch(facecolor=colors['penalty_multiplier'], label='Penalty Multiplier', alpha=0.85),
    plt.Line2D([0], [0], marker='D', color='white', markeredgecolor='black', 
               markersize=8, label='First-order (S₁)', linewidth=0),
]

fig.legend(handles=legend_elements, loc='upper center', ncol=6, 
           bbox_to_anchor=(0.5, 1.02), frameon=False)

plt.suptitle('Global Sensitivity Analysis: Parameter Importance for Total Nitrogen Reduction', 
             fontsize=14, fontweight='bold', y=1.08)

plt.tight_layout()
plt.savefig(results_dir + '/Combined/sensitivity_story_figure.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print('Figure saved!')