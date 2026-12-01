"""
Step 4: Predict-then-Optimize Framework: Ridge Demand Forecasting and Out-of-Sample Evaluation (2026)
Project: Risk-Aware Energy Procurement for a Multi-Utility
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
import cvxpy as cp
import holidays
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# 1. Load Dataset
df = pd.read_csv('dataset_completo_nord_2023_2026.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['date'] = df['timestamp'].dt.date
df['hour'] = df['timestamp'].dt.hour
df['dayofweek'] = df['timestamp'].dt.dayofweek
df['month'] = df['timestamp'].dt.month
df['year'] = df['timestamp'].dt.year

# 2. Feature Engineering (Section 3.5, Eq. 21)
# Causal autoregressive lags (strictly excluding lag 24 due to 12:00 D-1 gate closure)
df['lag_48'] = df['demand_multiutility_MWh'].shift(48)
df['lag_168'] = df['demand_multiutility_MWh'].shift(168)

# Thermal piecewise-linear response: Heating & Cooling Degree Days
df['HDD'] = np.maximum(0, 18.0 - df['temperature_C'])
df['CDD'] = np.maximum(0, df['temperature_C'] - 24.0)

# Italian National Holidays
it_holidays = holidays.IT(years=[2023, 2024, 2025, 2026])
df['is_holiday'] = df['timestamp'].dt.date.apply(lambda d: 1 if d in it_holidays else 0)

# Calendar Dummies (hour, day of week, month)
df_reg = pd.get_dummies(df, columns=['hour', 'dayofweek', 'month'], drop_first=True)

# 3. Train/Test Chronological Split
train_mask = (df_reg['year'] < 2026) & df_reg['lag_168'].notna()
test_mask = (df_reg['year'] == 2026)

feature_cols = ['HDD', 'CDD', 'lag_48', 'lag_168', 'is_holiday'] + [
    c for c in df_reg.columns if c.startswith(('hour_', 'dayofweek_', 'month_'))
]

X_train = df_reg.loc[train_mask, feature_cols]
y_train = df_reg.loc[train_mask, 'demand_multiutility_MWh']

X_test = df_reg.loc[test_mask, feature_cols]
y_test = df_reg.loc[test_mask, 'demand_multiutility_MWh']

# 4. Fit Ridge Regression Model with 5-Fold Cross-Validation
ridge_cv = RidgeCV(alphas=[0.1, 1.0, 5.0, 10.0, 20.0], cv=5)
ridge_cv.fit(X_train, y_train)
best_gamma = ridge_cv.alpha_

y_train_pred = ridge_cv.predict(X_train)
y_test_pred = ridge_cv.predict(X_test)

in_sample_residuals = y_train - y_train_pred
sigma_eps = in_sample_residuals.std()
out_residuals = y_test - y_test_pred

# Forecast Accuracy Metrics
r2_train = r2_score(y_train, y_train_pred)
mae_train = mean_absolute_error(y_train, y_train_pred)
rmse_train = np.sqrt(mean_squared_error(y_train, y_train_pred))

r2_test = r2_score(y_test, y_test_pred)
mae_test = mean_absolute_error(y_test, y_test_pred)
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))

print("=== RIDGE REGRESSION PERFORMANCE ===")
print(f"Optimal Regularization gamma: {best_gamma}")
print(f"In-Sample  (Train 2023-2025): R2 = {r2_train*100:.2f}%, MAE = {mae_train:.2f} MWh, RMSE = {rmse_train:.2f} MWh, sigma_eps = {sigma_eps:.2f} MWh")
print(f"Out-Sample (Test 2026):       R2 = {r2_test*100:.2f}%, MAE = {mae_test:.2f} MWh, RMSE = {rmse_test:.2f} MWh")

# Key regression coefficients
print("\n--- Key Regression Coefficients ---")
print(f"Intercept beta_0:               {ridge_cv.intercept_:.2f}")
print(f"Heating Degree Days (beta_heat): {ridge_cv.coef_[feature_cols.index('HDD')]:.3f} MWh/°C")
print(f"Cooling Degree Days (beta_cool): {ridge_cv.coef_[feature_cols.index('CDD')]:.3f} MWh/°C")
print(f"48-hour lag (beta_48):          {ridge_cv.coef_[feature_cols.index('lag_48')]:.3f}")
print(f"168-hour lag (beta_168):        {ridge_cv.coef_[feature_cols.index('lag_168')]:.3f}")
print(f"National Holiday (beta_hol):    {ridge_cv.coef_[feature_cols.index('is_holiday')]:.3f} MWh")

# 5. Economic Parameters and Downstream Policies
c_DA = 117.00
c_short = 200.23
c_surplus = 60.49
c_u = c_short - c_DA      # 83.23 €/MWh
c_o = c_DA - c_surplus    # 56.51 €/MWh
rho_star = c_u / (c_u + c_o)  # ~ 0.5956
z_star = stats.norm.ppf(rho_star)  # ~ 0.2420

# Historical 24-hour static parameters from training set
hourly_stats = df[df['year'] < 2026].groupby('hour')['demand_multiutility_MWh'].agg(['mean', 'std'])
mu_h = hourly_stats['mean'].to_dict()
sigma_h = hourly_stats['std'].to_dict()

# Solve for Dynamic CVaR buffer k* over training residuals via SAA LP (lambda = 0.5, alpha = 0.95)
print("\nSolving SAA LP for Dynamic CVaR safety buffer k* (lambda=0.5, alpha=0.95)...")
N_res = len(in_sample_residuals)
res_arr = in_sample_residuals.values
alpha_cvar = 0.95
lam_cvar = 0.5

k_var = cp.Variable(name='k')
zeta_var = cp.Variable(name='zeta')
v_var = cp.Variable(N_res, nonneg=True)
w_var = cp.Variable(N_res, nonneg=True)
u_var = cp.Variable(N_res, nonneg=True)

constraints = [
    v_var >= res_arr - k_var,
    w_var >= k_var - res_arr,
    u_var >= c_u * v_var + c_o * w_var - zeta_var
]
obj = cp.Minimize((1.0 - lam_cvar) * (1.0 / N_res) * cp.sum(c_u * v_var + c_o * w_var) +
                  lam_cvar * (zeta_var + (1.0 / ((1.0 - alpha_cvar) * N_res)) * cp.sum(u_var)))
prob = cp.Problem(obj, constraints)
prob.solve(solver=cp.CLARABEL)
k_star = k_var.value.item()
print(f"Optimal Dynamic CVaR buffer k*: +{k_star:.2f} MWh (vs Gaussian buffer z*sigma_eps = +{z_star * sigma_eps:.2f} MWh)")

# 6. Apply Policies to 2026 Out-of-Sample Test Set
test_df = df[test_mask].copy()
test_df['D_pred'] = y_test_pred
test_df['mu_static'] = test_df['hour'].map(mu_h)
test_df['sigma_static'] = test_df['hour'].map(sigma_h)

# The 4 Procurement Strategies
test_df['q_mean'] = test_df['mu_static']
test_df['q_static_nv'] = test_df['mu_static'] + z_star * test_df['sigma_static']
test_df['q_dyn_nv'] = test_df['D_pred'] + z_star * sigma_eps
test_df['q_dyn_cvar'] = test_df['D_pred'] + k_star

def loss_func(q, d):
    return c_u * np.maximum(0, d - q) + c_o * np.maximum(0, q - d)

def total_cost_func(q, d):
    return c_DA * q + c_short * np.maximum(0, d - q) - c_surplus * np.maximum(0, q - d)

for strat in ['mean', 'static_nv', 'dyn_nv', 'dyn_cvar']:
    test_df['loss_' + strat] = loss_func(test_df['q_' + strat], test_df['demand_multiutility_MWh'])
    test_df['cost_' + strat] = total_cost_func(test_df['q_' + strat], test_df['demand_multiutility_MWh'])

# Monthly Table
months_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct']
monthly_summary = pd.DataFrame(index=months_labels)

for m_num, m_name in enumerate(months_labels, start=1):
    sub = test_df[test_df['month'] == m_num]
    for strat in ['mean', 'static_nv', 'dyn_nv', 'dyn_cvar']:
        monthly_summary.loc[m_name, f'Cost_{strat}'] = sub[f'cost_{strat}'].sum()
        monthly_summary.loc[m_name, f'Loss_{strat}'] = sub[f'loss_{strat}'].sum()

# Add TOTAL row
total_row = monthly_summary.sum(axis=0)
total_row.name = 'TOTAL (10M)'
monthly_summary = pd.concat([monthly_summary, pd.DataFrame([total_row])])

# Compute Savings of Dynamic NV over Static NV
monthly_summary['Savings_Dyn_EUR'] = monthly_summary['Cost_static_nv'] - monthly_summary['Cost_dyn_nv']
monthly_summary['Savings_Dyn_Pct'] = (monthly_summary['Savings_Dyn_EUR'] / monthly_summary['Loss_static_nv']) * 100

print("\n=== OUT-OF-SAMPLE MONTHLY PROCUREMENT COMPARISON (2026) ===")
disp_cols = ['Cost_mean', 'Cost_static_nv', 'Cost_dyn_nv', 'Cost_dyn_cvar', 'Savings_Dyn_EUR']
print(monthly_summary[disp_cols].to_string(float_format=lambda x: f"€ {x:,.0f}"))

print("\n=== OUT-OF-SAMPLE IMBALANCE LOSS (PENALTY COST ONLY) ===")
loss_cols = ['Loss_mean', 'Loss_static_nv', 'Loss_dyn_nv', 'Loss_dyn_cvar']
print(monthly_summary[loss_cols].to_string(float_format=lambda x: f"€ {x:,.0f}"))

# 7. Visualization 1: October 2026 Time Series (Actual vs Predicted)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
oct_df = test_df[test_df['month'] == 10].sort_values('timestamp')

fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(15, 8.5), dpi=300, gridspec_kw={'height_ratios': [1.2, 1]})

# Full October 2026
ax_full.plot(oct_df['timestamp'], oct_df['demand_multiutility_MWh'], color='#111111', lw=1.6, label='Actual Demand ($D_t$)')
ax_full.plot(oct_df['timestamp'], oct_df['D_pred'], color='#1f77b4', lw=1.6, linestyle='--', label='Ridge Regression Forecast ($\\hat{D}_t$)')
ax_full.set_title('Out-of-Sample Dynamic Demand Forecasting: October 2026 (Northern Italy SME Multi-utility)', 
                  fontsize=12.5, fontweight='bold', pad=10)
ax_full.set_ylabel('Electricity Demand [MWh]', fontsize=11)
ax_full.legend(loc='upper right', frameon=True, fontsize=10)
ax_full.grid(True, linestyle='--', alpha=0.5)

# Weekly Zoom (October 12 to October 18, 2026: 1 full week Mon-Sun)
oct_week = oct_df[(oct_df['timestamp'] >= '2026-10-12') & (oct_df['timestamp'] <= '2026-10-18 23:00:00')]
ax_zoom.plot(oct_week['timestamp'], oct_week['demand_multiutility_MWh'], color='#111111', lw=2.2, marker='o', markersize=3, label='Actual Demand ($D_t$)')
ax_zoom.plot(oct_week['timestamp'], oct_week['D_pred'], color='#1f77b4', lw=2.0, linestyle='--', marker='s', markersize=3, label='Ridge Forecast ($\\hat{D}_t$)')
ax_zoom.plot(oct_week['timestamp'], oct_week['q_dyn_nv'], color='#2ca02c', lw=1.8, linestyle=':', label='Dynamic Newsvendor ($q_t^* = \\hat{D}_t + z^*\\sigma_\\varepsilon$)')
ax_zoom.plot(oct_week['timestamp'], oct_week['q_static_nv'], color='#d62728', lw=1.5, linestyle='-.', alpha=0.7, label='Static Newsvendor ($q_h^* = \\mu_h + z^*\\sigma_h$)')

ax_zoom.set_title('Representative One-Week Operational Window (Mon Oct 12 – Sun Oct 18, 2026)', 
                  fontsize=11.5, fontweight='bold', pad=10)
ax_zoom.set_xlabel('Timestamp (CET)', fontsize=11)
ax_zoom.set_ylabel('Electricity Demand [MWh]', fontsize=11)
ax_zoom.legend(loc='lower left', frameon=True, fontsize=9.5, ncol=2)
ax_zoom.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('fig_october_2026_forecast.png', bbox_inches='tight')
print("\nFigure 1 successfully saved as 'fig_october_2026_forecast.png'.")

# 8. Visualization 2: Cumulative Savings and Residual Diagnostics
fig2, (ax_cum, ax_dist, ax_box) = plt.subplots(1, 3, figsize=(18, 5.2), dpi=300)

# (a) Cumulative Imbalance Loss over 2026
daily_df = test_df.groupby('date')[['loss_mean', 'loss_static_nv', 'loss_dyn_nv', 'loss_dyn_cvar']].sum()
cum_loss = daily_df.cumsum() / 1e6  # in Millions of EUR
days_idx = pd.to_datetime(cum_loss.index)

ax_cum.plot(days_idx, cum_loss['loss_mean'], color='gray', lw=1.8, linestyle=':', label='Mean Bidding')
ax_cum.plot(days_idx, cum_loss['loss_static_nv'], color='#d62728', lw=2.0, linestyle='-.', label='Static Newsvendor')
ax_cum.plot(days_idx, cum_loss['loss_dyn_nv'], color='#1f77b4', lw=2.4, label='Dynamic Newsvendor (Ridge)')
ax_cum.plot(days_idx, cum_loss['loss_dyn_cvar'], color='#2ca02c', lw=2.0, linestyle='--', label='Dynamic CVaR ($\\lambda=0.5$)')

ax_cum.set_title('(a) Cumulative Imbalance Penalties (2026)', fontsize=11, fontweight='bold')
ax_cum.set_xlabel('Delivery Date', fontsize=10)
ax_cum.set_ylabel('Cumulative Loss [Million €]', fontsize=10)
ax_cum.legend(loc='upper left', frameon=True, fontsize=9)
ax_cum.grid(True, linestyle='--', alpha=0.5)

# (b) Residual Distribution: Unconditional vs Ridge Forecast Error
unconditional_errors = test_df['demand_multiutility_MWh'] - test_df['mu_static']
ridge_errors = out_residuals

x_axis = np.linspace(-150, 150, 300)
kde_uncond = stats.gaussian_kde(unconditional_errors)
kde_ridge = stats.gaussian_kde(ridge_errors)

ax_dist.plot(x_axis, kde_uncond(x_axis), color='#d62728', lw=2.2, linestyle='--', label=f'Static Forecast Error ($\\sigma={unconditional_errors.std():.1f}$ MWh)')
ax_dist.plot(x_axis, kde_ridge(x_axis), color='#1f77b4', lw=2.5, label=f'Ridge Forecast Residual ($\\sigma_\\varepsilon={ridge_errors.std():.1f}$ MWh)')
ax_dist.fill_between(x_axis, kde_ridge(x_axis), color='#1f77b4', alpha=0.2)
ax_dist.axvline(0, color='black', lw=1.0, linestyle=':')
ax_dist.set_title('(b) Error Dispersion: Static vs. Dynamic Model', fontsize=11, fontweight='bold')
ax_dist.set_xlabel('Forecast Error $D_t - \\hat{D}_t$ [MWh]', fontsize=10)
ax_dist.set_ylabel('Probability Density', fontsize=10)
ax_dist.legend(loc='upper right', frameon=True, fontsize=8.5)
ax_dist.grid(True, linestyle='--', alpha=0.5)

# (c) Boxplot of Daily Imbalance Losses
data_box = [daily_df['loss_mean']/1000, daily_df['loss_static_nv']/1000, daily_df['loss_dyn_nv']/1000, daily_df['loss_dyn_cvar']/1000]
bp = ax_box.boxplot(data_box, patch_artist=True, tick_labels=['Mean', 'Static NV', 'Dynamic NV', 'Dyn CVaR'], widths=0.5)
colors = ['#d3d3d3', '#ff9896', '#aec7e8', '#98df8a']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
for median in bp['medians']:
    median.set(color='black', linewidth=1.8)

ax_box.set_title('(c) Daily Loss Distributions & Outlier Tails', fontsize=11, fontweight='bold')
ax_box.set_ylabel('Daily Imbalance Loss [Thousand €]', fontsize=10)
ax_box.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('fig_performance_and_residuals.png', bbox_inches='tight')
print("\nFigure 2 successfully saved as 'fig_performance_and_residuals.png'.")
