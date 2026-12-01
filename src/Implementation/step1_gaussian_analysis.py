"""
Step 1: Hourly Demand Analysis and Verification of Gaussian Assumption
Project: Risk-Aware Energy Procurement for a Multi-Utility
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv('dataset_completo_nord_2023_2026.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['hour'] = df['timestamp'].dt.hour
df['year'] = df['timestamp'].dt.year
df['weekday'] = df['timestamp'].dt.weekday  # 0=Mon, ..., 6=Sun

# 2. Split Training Set (2023-2025) for parameter estimation
train_df = df[df['year'] < 2026].copy()

# 3. Calibrated Market Parameters from Section 4.5
c_DA = 117.00       # €/MWh (Day-Ahead baseload price / PUN)
c_short = 200.23    # €/MWh (Upward balancing / Shortage penalty)
c_surplus = 60.49   # €/MWh (Downward balancing / Surplus salvage)

c_u = c_short - c_DA      # 83.23 €/MWh (Underage cost)
c_o = c_DA - c_surplus    # 56.51 €/MWh (Overage cost)

rho_star = c_u / (c_u + c_o)            # ~ 0.5956 (59.56%)
z_star = stats.norm.ppf(rho_star)        # ~ +0.2420

print(f"Calibrated Market Parameters (Section 4.5):")
print(f"c_u = {c_u:.2f} €/MWh, c_o = {c_o:.2f} €/MWh")
print(f"Critical Fractile rho* = {rho_star:.4f} ({rho_star*100:.2f}%)")
print(f"Safety factor z* = {z_star:.4f}\n")

# 4. Compute 24 hourly empirical means and variances
hourly_summary = train_df.groupby('hour')['demand_multiutility_MWh'].agg(
    mu='mean',
    var='var',
    sigma='std',
    skew=stats.skew,
    kurt=stats.kurtosis
).reset_index()

hourly_summary['q_star_gauss'] = hourly_summary['mu'] + z_star * hourly_summary['sigma']
hourly_summary['safety_buffer'] = z_star * hourly_summary['sigma']

print("--- 24-HOUR STATISTICAL SUMMARY (TRAINING SET 2023-2025) ---")
print(hourly_summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# 5. Statistical diagnostics for Hour 12:00
h12 = train_df[train_df['hour'] == 12]
y12 = h12['demand_multiutility_MWh']
weekdays = h12[h12['weekday'] < 5]['demand_multiutility_MWh']
weekends = h12[h12['weekday'] >= 5]['demand_multiutility_MWh']

mu_12 = y12.mean()
sigma_12 = y12.std()
var_12 = y12.var()

jb_stat, jb_p = stats.jarque_bera(y12)
dag_stat, dag_p = stats.normaltest(y12)

print("\n--- STATISTICAL DIAGNOSTICS FOR HOUR 12:00 ---")
print(f"Observations (N): {len(y12)}")
print(f"Mean mu_12: {mu_12:.2f} MWh")
print(f"Std dev sigma_12: {sigma_12:.2f} MWh (Variance: {var_12:.2f} MWh^2)")
print(f"Weekdays Mean (Mon-Fri): {weekdays.mean():.2f} MWh (N={len(weekdays)})")
print(f"Weekends Mean (Sat-Sun): {weekends.mean():.2f} MWh (N={len(weekends)})")
print(f"Skewness: {stats.skew(y12):.3f}")
print(f"Excess Kurtosis: {stats.kurtosis(y12):.3f} (platykurtic / bimodal)")
print(f"Jarque-Bera Test: stat={jb_stat:.2f}, p-value={jb_p:.4e}")
print(f"D'Agostino-Pearson Test: stat={dag_stat:.2f}, p-value={dag_p:.4e}")

# 6. Generate Publication-Quality Diagnostic Plot in English
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5), dpi=300)

# (a) Empirical Histogram vs Gaussian Density
ax1.hist(y12, bins=30, density=True, alpha=0.5, color='#1f77b4', edgecolor='black', label=f'Empirical data (N={len(y12)})')
x = np.linspace(y12.min() - 20, y12.max() + 20, 300)
ax1.plot(x, stats.norm.pdf(x, mu_12, sigma_12), 'r-', lw=2.5, label=f'Fitted Gaussian $\\mathcal{{N}}({mu_12:.1f}, {sigma_12:.1f}^2)$')
kde_glob = stats.gaussian_kde(y12)
ax1.plot(x, kde_glob(x), 'g--', lw=2, label='Empirical KDE')
ax1.axvline(mu_12, color='red', linestyle=':', lw=1.5, label=f'Mean $\\mu = {mu_12:.1f}$ MWh')
ax1.set_title('(a) Unconditional Demand Distribution (Hour 12:00)', fontsize=11, fontweight='bold')
ax1.set_xlabel('Electricity Demand [MWh]', fontsize=10)
ax1.set_ylabel('Probability Density', fontsize=10)
ax1.legend(loc='upper left', fontsize=8.5)
ax1.grid(True, linestyle='--', alpha=0.5)

# (b) Decomposition: Weekdays vs Weekends
ax2.hist(weekdays, bins=25, density=True, alpha=0.55, color='#ff7f0e', edgecolor='black', label=f'Weekdays Mon–Fri ($\\mu={weekdays.mean():.1f}$ MWh)')
ax2.hist(weekends, bins=20, density=True, alpha=0.55, color='#2ca02c', edgecolor='black', label=f'Weekends Sat–Sun ($\\mu={weekends.mean():.1f}$ MWh)')
ax2.plot(x, kde_glob(x), color='gray', linestyle=':', lw=1.5, label='Unconditional KDE')
ax2.set_title('(b) Intra-Week Bimodality: Weekdays vs. Weekends', fontsize=11, fontweight='bold')
ax2.set_xlabel('Electricity Demand [MWh]', fontsize=10)
ax2.set_ylabel('Probability Density', fontsize=10)
ax2.legend(loc='upper right', fontsize=8.5)
ax2.grid(True, linestyle='--', alpha=0.5)

# (c) Normal Q-Q Plot
stats.probplot(y12, dist='norm', plot=ax3)
ax3.get_lines()[0].set_markerfacecolor('#1f77b4')
ax3.get_lines()[0].set_markeredgecolor('none')
ax3.get_lines()[0].set_markersize(4.5)
ax3.get_lines()[0].set_alpha(0.7)
ax3.get_lines()[1].set_color('red')
ax3.get_lines()[1].set_linewidth(2.0)
ax3.set_title('(c) Normal Q-Q Plot (Hour 12:00)', fontsize=11, fontweight='bold')
ax3.set_xlabel('Theoretical Normal Quantiles', fontsize=10)
ax3.set_ylabel('Ordered Sample Quantiles [MWh]', fontsize=10)
ax3.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('fig_diagnostica_ora12.png', bbox_inches='tight')
print("\nPlot successfully saved as 'fig_diagnostica_ora12.png'.")
