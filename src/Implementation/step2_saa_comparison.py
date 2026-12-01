"""
Step 2: Sample Average Approximation (SAA) via Linear Programming (CVXPY)
and Empirical Comparison for December 3, 2025
Project: Risk-Aware Energy Procurement for a Multi-Utility
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
import cvxpy as cp
import matplotlib.pyplot as plt

# 1. Load Dataset
df = pd.read_csv('dataset_completo_nord_2023_2026.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['hour'] = df['timestamp'].dt.hour
df['year'] = df['timestamp'].dt.year

# 2. Split Training Set (2023-2025) for SAA scenarios and Gaussian parameters
train_df = df[df['year'] < 2026].copy()

# 3. Market Parameters (Section 4.5)
c_DA = 117.00       # €/MWh (Day-Ahead price)
c_short = 200.23    # €/MWh (Shortage penalty)
c_surplus = 60.49   # €/MWh (Surplus salvage)

c_u = c_short - c_DA      # 83.23 €/MWh (Underage cost)
c_o = c_DA - c_surplus    # 56.51 €/MWh (Overage cost)

rho_star = c_u / (c_u + c_o)      # ~ 0.5956
z_star = stats.norm.ppf(rho_star)  # ~ +0.2420

# 4. Compute 24 Gaussian Newsvendor Bids
hourly_stats = train_df.groupby('hour')['demand_multiutility_MWh'].agg(['mean', 'std']).reset_index()
mu = hourly_stats['mean'].values
sigma = hourly_stats['std'].values
q_gauss = mu + z_star * sigma

# 5. Solve SAA Linear Program for each hour h in {0, ..., 23}
# min (1/N) sum (c_u * v_i + c_o * w_i)
# s.t. v_i >= D_i - q,  w_i >= q - D_i,  q >= 0, v >= 0, w >= 0
q_saa = []
for h in range(24):
    Dh = train_df[train_df['hour'] == h]['demand_multiutility_MWh'].values
    N = len(Dh)
    
    q_var = cp.Variable(nonneg=True, name=f"q_{h}")
    v_var = cp.Variable(N, nonneg=True, name=f"v_{h}")
    w_var = cp.Variable(N, nonneg=True, name=f"w_{h}")
    
    constraints = [
        v_var >= Dh - q_var,
        w_var >= q_var - Dh
    ]
    objective = cp.Minimize((1.0 / N) * cp.sum(c_u * v_var + c_o * w_var))
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.CLARABEL)
    
    q_saa.append(q_var.value.item())

q_saa = np.array(q_saa)

# 6. Extract Actual Demand for target day: December 3, 2025 (Winter Wednesday)
target_date_str = '2025-12-03'
target_day_df = df[df['timestamp'].dt.strftime('%Y-%m-%d') == target_date_str].sort_values('hour')
d_actual = target_day_df['demand_multiutility_MWh'].values
hours = target_day_df['hour'].values

# Compute Imbalance Losses for December 3, 2025: L(q, D) = c_o * [q - D]+ + c_u * [D - q]+
def compute_loss(q, d):
    shortfall = np.maximum(0, d - q)
    surplus = np.maximum(0, q - d)
    return c_u * shortfall + c_o * surplus

loss_gauss = compute_loss(q_gauss, d_actual)
loss_saa = compute_loss(q_saa, d_actual)
loss_mean = compute_loss(mu, d_actual)

total_loss_gauss = np.sum(loss_gauss)
total_loss_saa = np.sum(loss_saa)
total_loss_mean = np.sum(loss_mean)

# Summary DataFrame
comparison_table = pd.DataFrame({
    'Hour': hours,
    'Actual_Demand': d_actual,
    'Mean_Demand': mu,
    'q_star_Gauss': q_gauss,
    'q_star_SAA': q_saa,
    'SAA_minus_Gauss': q_saa - q_gauss,
    'Loss_Gauss_EUR': loss_gauss,
    'Loss_SAA_EUR': loss_saa
})

print(f"=== SUMMARY FOR {target_date_str} (Winter Weekday) ===")
print(comparison_table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print(f"\n--- Total Daily Imbalance Costs for {target_date_str} ---")
print(f"Unconditional Mean Bidding (q = mu):   € {total_loss_mean:,.2f}")
print(f"Gaussian Newsvendor (q* = mu + z*sigma): € {total_loss_gauss:,.2f}")
print(f"SAA Linear Program (q* = quantile):     € {total_loss_saa:,.2f}")
print(f"SAA Cost Reduction over Gaussian:       € {total_loss_gauss - total_loss_saa:,.2f} "
      f"({(total_loss_gauss - total_loss_saa)/total_loss_gauss * 100:.2f}%)")

# 7. Generate Comparison Plot (in English)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), dpi=300, gridspec_kw={'height_ratios': [2.2, 1]})

# Top Subplot: Hourly Procurement Comparison
ax1.plot(hours, d_actual, color='#111111', lw=2.8, marker='o', markersize=4, label='Actual Demand ($D_t$)')
ax1.plot(hours, mu, color='#7f7f7f', lw=1.8, linestyle=':', label='Unconditional Mean ($\\mu_h$)')
ax1.plot(hours, q_gauss, color='#d62728', lw=2.2, linestyle='--', marker='s', markersize=4, label='Gaussian Newsvendor ($q_h^{*\\text{Gauss}}$)')
ax1.plot(hours, q_saa, color='#1f77b4', lw=2.2, linestyle='-', marker='^', markersize=4.5, label='SAA Linear Program ($q_h^{*\\text{SAA}}$)')

ax1.set_title(f'Wholesale Energy Procurement Comparison: December 3, 2025\n'
              f'(Actual Demand vs. Historical Mean, Gaussian Newsvendor, and SAA LP)', 
              fontsize=13, fontweight='bold', pad=12)
ax1.set_ylabel('Energy Quantity [MWh]', fontsize=11)
ax1.set_xticks(range(24))
ax1.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45)
ax1.legend(loc='upper left', frameon=True, fontsize=10, ncol=2)
ax1.grid(True, linestyle='--', alpha=0.5)

# Bottom Subplot: Shortfall / Imbalance Deficit (D_t - q_t)
ax2.plot(hours, d_actual - q_gauss, color='#d62728', lw=1.8, linestyle='--', marker='s', markersize=3.5, label='Gaussian Shortfall ($D_t - q_h^{*\\text{Gauss}}$)')
ax2.plot(hours, d_actual - q_saa, color='#1f77b4', lw=1.8, linestyle='-', marker='^', markersize=3.5, label='SAA Shortfall ($D_t - q_h^{*\\text{SAA}}$)')
ax2.axhline(0, color='black', lw=1.0, linestyle='-')
ax2.set_title('Hourly Real-Time Shortfall / Deficit [MWh] (Values > 0 imply Shortage Penalties at $c_{\\text{short}}$)', 
              fontsize=10.5, fontweight='bold')
ax2.set_xlabel('Delivery Hour of the Day (CET)', fontsize=11)
ax2.set_ylabel('Shortfall [MWh]', fontsize=10)
ax2.set_xticks(range(24))
ax2.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45)
ax2.legend(loc='upper right', frameon=True, fontsize=9)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('fig_comparison_saa_gauss_20251203.png', bbox_inches='tight')
print("\nPlot successfully saved as 'fig_comparison_saa_gauss_20251203.png'.")
