"""
Step 3: Risk-Averse Energy Procurement via Static CVaR Linear Programming
Project: Risk-Aware Energy Procurement for a Multi-Utility
"""

import pandas as pd
import numpy as np
import cvxpy as cp
import scipy.stats as stats
import matplotlib.pyplot as plt

# 1. Load Dataset
df = pd.read_csv('dataset_completo_nord_2023_2026.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['hour'] = df['timestamp'].dt.hour
df['year'] = df['timestamp'].dt.year

# 2. Split Training Set (2023-2025, N = 1096 days)
train_df = df[df['year'] < 2026].copy()

# 3. Market Parameters (Section 4.5)
c_DA = 117.00       # €/MWh
c_short = 200.23    # €/MWh
c_surplus = 60.49   # €/MWh

c_u = c_short - c_DA      # 83.23 €/MWh (Underage cost)
c_o = c_DA - c_surplus    # 56.51 €/MWh (Overage cost)

alpha = 0.95              # Confidence level for CVaR (95%)

# Function to solve Static CVaR LP for a given demand series Dh and lambda
def solve_cvar_lp(Dh, c_u, c_o, alpha, lam):
    N = len(Dh)
    q = cp.Variable(nonneg=True, name="q")
    zeta = cp.Variable(name="zeta")
    v = cp.Variable(N, nonneg=True, name="v")
    w = cp.Variable(N, nonneg=True, name="w")
    u = cp.Variable(N, nonneg=True, name="u")
    
    constraints = [
        v >= Dh - q,
        w >= q - Dh,
        u >= c_u * v + c_o * w - zeta
    ]
    
    exp_loss = (1.0 / N) * cp.sum(c_u * v + c_o * w)
    cvar_term = zeta + (1.0 / ((1.0 - alpha) * N)) * cp.sum(u)
    
    objective = cp.Minimize((1.0 - lam) * exp_loss + lam * cvar_term)
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL)
    
    q_val = q.value.item()
    zeta_val = zeta.value.item()
    
    # In-sample realized losses
    losses = c_u * np.maximum(0, Dh - q_val) + c_o * np.maximum(0, q_val - Dh)
    expected_loss = np.mean(losses)
    var_95 = np.quantile(losses, alpha)
    cvar_95 = np.mean(losses[losses >= var_95])
    
    return q_val, zeta_val, expected_loss, cvar_95

# 4. Pareto Efficient Frontier for Hour 12:00
Dh_12 = train_df[train_df['hour'] == 12]['demand_multiutility_MWh'].values
lambda_grid = np.linspace(0.0, 1.0, 11)

pareto_records = []
for lam in lambda_grid:
    q_opt, zeta_opt, exp_l, cvar_l = solve_cvar_lp(Dh_12, c_u, c_o, alpha, lam)
    pareto_records.append({
        'lambda': lam,
        'q_star': q_opt,
        'VaR_zeta': zeta_opt,
        'Expected_Loss': exp_l,
        'CVaR_95': cvar_l
    })

pareto_df = pd.DataFrame(pareto_records)
print("=== PARETO EFFICIENT FRONTIER: HOUR 12:00 (CVaR alpha = 0.95) ===")
print(pareto_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# Compute Marginal Trade-off (Insurance Premium vs. Tail Reduction)
base_exp = pareto_df.loc[pareto_df['lambda'] == 0.0, 'Expected_Loss'].values[0]
base_cvar = pareto_df.loc[pareto_df['lambda'] == 0.0, 'CVaR_95'].values[0]

mid_exp = pareto_df.loc[np.isclose(pareto_df['lambda'], 0.5), 'Expected_Loss'].values[0]
mid_cvar = pareto_df.loc[np.isclose(pareto_df['lambda'], 0.5), 'CVaR_95'].values[0]

print(f"\n--- Trade-off Analysis at lambda = 0.5 (Hour 12) ---")
print(f"Risk-Neutral (lambda=0): Expected Cost = € {base_exp:.2f}, CVaR_0.95 = € {base_cvar:.2f}")
print(f"Balanced (lambda=0.5):   Expected Cost = € {mid_exp:.2f}, CVaR_0.95 = € {mid_cvar:.2f}")
print(f"Cost increase (Insurance Premium): +€ {mid_exp - base_exp:.2f} (+{(mid_exp - base_exp)/base_exp * 100:.2f}%)")
print(f"Tail risk reduction:               -€ {base_cvar - mid_cvar:.2f} (-{(base_cvar - mid_cvar)/base_cvar * 100:.2f}%)")

# 5. Full 24-Hour Bids for lambda in {0.0, 0.5, 1.0}
print("\nSolving 24-Hour CVaR Profiles for lambda in {0.0, 0.5, 1.0}...")
q_profiles = {0.0: [], 0.5: [], 1.0: []}

for h in range(24):
    Dh = train_df[train_df['hour'] == h]['demand_multiutility_MWh'].values
    for lam in [0.0, 0.5, 1.0]:
        q_opt, _, _, _ = solve_cvar_lp(Dh, c_u, c_o, alpha, lam)
        q_profiles[lam].append(q_opt)

# Extract Actual Demand for Dec 3, 2025
target_day_df = df[df['timestamp'].dt.strftime('%Y-%m-%d') == '2025-12-03'].sort_values('hour')
d_actual = target_day_df['demand_multiutility_MWh'].values

profile_df = pd.DataFrame({
    'Hour': range(24),
    'Actual_Dec03': d_actual,
    'q_lambda_0.0': q_profiles[0.0],
    'q_lambda_0.5': q_profiles[0.5],
    'q_lambda_1.0': q_profiles[1.0]
})
print("\n--- 24-Hour Procurement Profiles (Selected Hours) ---")
print(profile_df.iloc[[0, 6, 8, 12, 18, 22]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# 6. Generate Publication-Quality Two-Panel Visualization in English
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

# (a) Pareto Efficient Frontier (Hour 12)
ax1.plot(pareto_df['Expected_Loss'], pareto_df['CVaR_95'], 'o-', color='#1f77b4', lw=2.2, markersize=6.5, label='Pareto Frontier')

# Annotate points
for _, row in pareto_df.iterrows():
    lam_val = row['lambda']
    if lam_val in [0.0, 0.2, 0.5, 0.8, 1.0]:
        ax1.annotate(f"$\\lambda={lam_val:.1f}$\n($q^*={row['q_star']:.1f}$)",
                     xy=(row['Expected_Loss'], row['CVaR_95']),
                     xytext=(6, -14 if lam_val > 0.5 else 8),
                     textcoords='offset points',
                     fontsize=8.5,
                     fontweight='semibold',
                     color='#333333',
                     arrowprops=dict(arrowstyle='->', color='gray', lw=0.8, alpha=0.7))

# Highlight balanced lambda = 0.5
row_mid = pareto_df[np.isclose(pareto_df['lambda'], 0.5)].iloc[0]
ax1.plot(row_mid['Expected_Loss'], row_mid['CVaR_95'], 'r*', markersize=14, label='Balanced Choice ($\\lambda=0.5$)')

ax1.set_title('(a) Pareto Efficient Frontier at Hour 12:00\n(Expected Imbalance Loss vs. Tail Risk $\\text{CVaR}_{0.95}$)', 
              fontsize=11.5, fontweight='bold', pad=10)
ax1.set_xlabel('Expected Hourly Imbalance Loss $\\mathbb{E}[L(q, D)]$ [€]', fontsize=10.5)
ax1.set_ylabel('Tail Risk $\\text{CVaR}_{0.95}[L(q, D)]$ [€]', fontsize=10.5)
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend(loc='upper right', frameon=True, fontsize=9.5)

# (b) 24-Hour Procurement Profiles across Risk Aversion Levels
hours = np.arange(24)
ax2.plot(hours, q_profiles[0.0], 'b--', lw=2.0, marker='o', markersize=4, label='Risk-Neutral SAA ($\\lambda=0.0$)')
ax2.plot(hours, q_profiles[0.5], color='#2ca02c', lw=2.2, marker='s', markersize=4, label='Risk-Averse CVaR ($\\lambda=0.5$)')
ax2.plot(hours, q_profiles[1.0], color='#d62728', lw=2.0, linestyle='-.', marker='^', markersize=4, label='Max Tail Protection ($\\lambda=1.0$)')
ax2.plot(hours, d_actual, color='black', lw=1.6, linestyle=':', alpha=0.6, label='Actual Demand Dec 3, 2025')

ax2.set_title('(b) 24-Hour Procurement Profiles by Risk Aversion $\\lambda$\n(Rockafellar-Uryasev SAA CVaR Linear Programs)', 
              fontsize=11.5, fontweight='bold', pad=10)
ax2.set_xlabel('Delivery Hour of the Day (CET)', fontsize=10.5)
ax2.set_ylabel('Day-Ahead Contracted Quantity $q_h^*$ [MWh]', fontsize=10.5)
ax2.set_xticks(hours)
ax2.set_xticklabels([f'{h:02d}:00' for h in hours], rotation=45, fontsize=8.5)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.legend(loc='upper left', frameon=True, fontsize=9.5)

plt.tight_layout()
plt.savefig('fig_cvar_pareto_profiles.png', bbox_inches='tight')
print("\nVisualization saved successfully as 'fig_cvar_pareto_profiles.png'.")
