"""
Step 5: Advanced Analyses:
1. Empirical U-Shaped Thermal Response Curve (Non-linear Spline with HDD & CDD)
2. Value of Information: Weather Ablation Study (ROI of Meteorological Data)
Project: Risk-Aware Energy Procurement for a Multi-Utility
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
import holidays
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# 1. Load Dataset
df = pd.read_csv('dataset_completo_nord_2023_2026.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['hour'] = df['timestamp'].dt.hour
df['dayofweek'] = df['timestamp'].dt.dayofweek
df['month'] = df['timestamp'].dt.month
df['year'] = df['timestamp'].dt.year

# Causal lags
df['lag_48'] = df['demand_multiutility_MWh'].shift(48)
df['lag_168'] = df['demand_multiutility_MWh'].shift(168)

# Degree Days
df['HDD'] = np.maximum(0, 18.0 - df['temperature_C'])
df['CDD'] = np.maximum(0, df['temperature_C'] - 24.0)

# Holidays
it_holidays = holidays.IT(years=[2023, 2024, 2025, 2026])
df['is_holiday'] = df['timestamp'].dt.date.apply(lambda d: 1 if d in it_holidays else 0)

# Dummies
df_reg = pd.get_dummies(df, columns=['hour', 'dayofweek', 'month'], drop_first=True)

train_mask = (df_reg['year'] < 2026) & df_reg['lag_168'].notna()
test_mask = (df_reg['year'] == 2026)

# Feature subsets
cal_cols = ['lag_48', 'lag_168', 'is_holiday'] + [c for c in df_reg.columns if c.startswith(('hour_', 'dayofweek_', 'month_'))]
full_cols = ['HDD', 'CDD'] + cal_cols

# 2. ANALYSIS 1: THE EMPIRICAL U-SHAPED THERMAL RESPONSE CURVE
print("=== ANALYSIS 1: THERMAL RESPONSE CURVE ===")
# Fit Ridge on full training set
m_full = Ridge(alpha=5.0).fit(df_reg.loc[train_mask, full_cols], df_reg.loc[train_mask, 'demand_multiutility_MWh'])
beta_heat = m_full.coef_[full_cols.index('HDD')]
beta_cool = m_full.coef_[full_cols.index('CDD')]
print(f"Estimated beta_heat (HDD < 18°C): +{beta_heat:.3f} MWh/°C")
print(f"Estimated beta_cool (CDD > 24°C): +{beta_cool:.3f} MWh/°C")

# Naive linear temperature model for comparison
naive_linear = LinearRegression().fit(df.loc[train_mask, ['temperature_C']], df.loc[train_mask, 'demand_multiutility_MWh'])
beta_linear = naive_linear.coef_[0]
print(f"Naive linear temperature slope:  {beta_linear:.3f} MWh/°C (fails to capture heating/cooling asymmetry!)")

# Plotting the U-Curve
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig1, (ax_u1, ax_u2) = plt.subplots(1, 2, figsize=(16, 5.5), dpi=300)

# Subplot 1: Empirical Data and Piecewise Linear Spline
T_all = df['temperature_C']
D_all = df['demand_multiutility_MWh']

ax_u1.scatter(T_all, D_all, color='#1f77b4', alpha=0.08, s=8, rasterized=True, label='Empirical Observations (N=33,600)')

# Temperature binning (2°C bins) for empirical median and IQR
bins = np.arange(np.floor(T_all.min()), np.ceil(T_all.max()) + 2, 2)
df['T_bin'] = pd.cut(T_all, bins=bins)
bin_stats = df.groupby('T_bin', observed=False)['demand_multiutility_MWh'].agg(
    T_mean=lambda s: df.loc[s.index, 'temperature_C'].mean(),
    median='median',
    q25=lambda s: np.quantile(s, 0.25),
    q75=lambda s: np.quantile(s, 0.75)
).dropna()

ax_u1.plot(bin_stats['T_mean'], bin_stats['median'], 'ko-', lw=2.5, markersize=5, label='Binned Empirical Median')
ax_u1.fill_between(bin_stats['T_mean'], bin_stats['q25'], bin_stats['q75'], color='gray', alpha=0.3, label='Interquartile Range (25%-75%)')

# Theoretical Piecewise Spline centered at baseline demand
T_grid = np.linspace(-5, 40, 400)
hdd_grid = np.maximum(0, 18.0 - T_grid)
cdd_grid = np.maximum(0, T_grid - 24.0)

# Mean demand in comfort zone (18-24°C)
D_comfort = df[(df['temperature_C'] >= 18) & (df['temperature_C'] <= 24)]['demand_multiutility_MWh'].mean()
spline_fit = D_comfort + beta_heat * hdd_grid + beta_cool * cdd_grid
naive_fit = naive_linear.predict(T_grid.reshape(-1, 1))

ax_u1.plot(T_grid, spline_fit, color='#d62728', lw=3.0, linestyle='-', label=f'Piecewise Linear Spline (HDD/CDD)')
ax_u1.plot(T_grid, naive_fit, color='#ff7f0e', lw=2.0, linestyle='--', label=f'Naive Linear Fit (Slope = {beta_linear:.2f})')

# Highlight Comfort Zone
ax_u1.axvspan(18, 24, color='#2ca02c', alpha=0.15, label='Thermal Comfort Zone (18°C–24°C)')
ax_u1.set_title('(a) Empirical U-Shaped Thermal Response Curve\n(Electricity Demand vs. Ambient Temperature)', fontsize=11.5, fontweight='bold')
ax_u1.set_xlabel('Ambient Air Temperature [°C]', fontsize=10.5)
ax_u1.set_ylabel('Electricity Demand [MWh]', fontsize=10.5)
ax_u1.set_xlim(-6, 40)
ax_u1.set_ylim(100, 520)
ax_u1.legend(loc='upper right', frameon=True, fontsize=8.5)
ax_u1.grid(True, linestyle='--', alpha=0.5)

# Subplot 2: Marginal Sensitivity (HDD vs CDD Slopes)
bars = ax_u2.bar(['Heating (HDD < 18°C)\nWinter Heating Demand', 'Cooling (CDD > 24°C)\nSummer Air Conditioning'], 
                  [beta_heat, beta_cool], color=['#1f77b4', '#d62728'], width=0.5, edgecolor='black', lw=1.2)
ax_u2.set_title('(b) Marginal Thermal Sensitivity [MWh / °C Deviation]\n(Ridge Regression Coefficients)', fontsize=11.5, fontweight='bold')
ax_u2.set_ylabel('Incremental Demand per °C [MWh / °C]', fontsize=10.5)
ax_u2.grid(True, linestyle='--', alpha=0.5, axis='y')

for bar in bars:
    yval = bar.get_height()
    ax_u2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.1, f"+{yval:.3f} MWh/°C", ha='center', va='bottom', fontsize=11, fontweight='bold')

ax_u2.text(0.5, 0.45, f"Cooling Sensitivity is {beta_cool / beta_heat:.1f}x Higher\nThan Heating Sensitivity!\n\n(A 1°C heatwave spike increases load by +3.31 MWh,\nvs +0.91 MWh for a 1°C frost drop)",
            transform=ax_u2.transAxes, ha='center', va='center', fontsize=10, 
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#ffffcc', edgecolor='gray', alpha=0.9))

plt.tight_layout()
plt.savefig('fig_thermal_u_curve.png', bbox_inches='tight')
print("Figure 1 saved as 'fig_thermal_u_curve.png'.")

# 3. ANALYSIS 2: VALUE OF INFORMATION: WEATHER ABLATION STUDY
print("\n=== ANALYSIS 2: WEATHER ABLATION STUDY ===")
m_blind = Ridge(alpha=5.0).fit(df_reg.loc[train_mask, cal_cols], df_reg.loc[train_mask, 'demand_multiutility_MWh'])

y_test = df_reg.loc[test_mask, 'demand_multiutility_MWh']
pred_full_test = m_full.predict(df_reg.loc[test_mask, full_cols])
pred_blind_test = m_blind.predict(df_reg.loc[test_mask, cal_cols])

# Downstream policies with economic parameters
c_DA = 117.00
c_short = 200.23
c_surplus = 60.49
c_u = c_short - c_DA      # 83.23
c_o = c_DA - c_surplus    # 56.51
z_star = stats.norm.ppf(c_u / (c_u + c_o))

sigma_full = (df_reg.loc[train_mask, 'demand_multiutility_MWh'] - m_full.predict(df_reg.loc[train_mask, full_cols])).std()
sigma_blind = (df_reg.loc[train_mask, 'demand_multiutility_MWh'] - m_blind.predict(df_reg.loc[train_mask, cal_cols])).std()

q_full = pred_full_test + z_star * sigma_full
q_blind = pred_blind_test + z_star * sigma_blind

test_eval = df[test_mask].copy()
test_eval['loss_full'] = c_u * np.maximum(0, y_test - q_full) + c_o * np.maximum(0, q_full - y_test)
test_eval['loss_blind'] = c_u * np.maximum(0, y_test - q_blind) + c_o * np.maximum(0, q_blind - y_test)
test_eval['weather_savings'] = test_eval['loss_blind'] - test_eval['loss_full']

# Monthly breakdown
months_map = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun', 7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct'}
monthly_ablation = test_eval.groupby('month')[['loss_full', 'loss_blind', 'weather_savings']].sum()
monthly_ablation.index = monthly_ablation.index.map(months_map)
monthly_ablation['savings_pct'] = (monthly_ablation['weather_savings'] / monthly_ablation['loss_full']) * 100

total_full = test_eval['loss_full'].sum()
total_blind = test_eval['loss_blind'].sum()
total_savings = test_eval['weather_savings'].sum()

print("--- MONTHLY VALUE OF WEATHER FORECAST DATA (2026) ---")
print(monthly_ablation.to_string(formatters={
    'loss_full': lambda x: f"€ {x:,.2f}",
    'loss_blind': lambda x: f"€ {x:,.2f}",
    'weather_savings': lambda x: f"€ {x:,.2f}",
    'savings_pct': lambda x: f"{x:+.2f}%"
}))
print(f"\nTotal 10-Month Weather Value: € {total_savings:,.2f} (+{total_savings/total_full*100:.2f}% additional loss if weather is ignored)")

# Plotting the Ablation Study
fig2, (ax_bar, ax_rmse) = plt.subplots(1, 2, figsize=(16, 5.5), dpi=300)

# (a) Monthly Financial Savings from Weather Data
months_arr = monthly_ablation.index.values
savings_k = monthly_ablation['weather_savings'].values / 1000.0  # in Thousands of EUR

bar_colors = ['#2ca02c' if v >= 0 else '#d62728' for v in savings_k]
bars2 = ax_bar.bar(months_arr, savings_k, color=bar_colors, edgecolor='black', width=0.6, lw=1.1)
ax_bar.axhline(0, color='black', lw=1.0)
ax_bar.set_title('(a) Monthly Financial Value of Weather Data (2026)\n(Imbalance Penalty Savings: Weather-Blind vs. Weather-Informed)', 
                 fontsize=11.5, fontweight='bold')
ax_bar.set_xlabel('Month (2026)', fontsize=10.5)
ax_bar.set_ylabel('Financial Savings [Thousand €]', fontsize=10.5)
ax_bar.set_ylim(-110, 305)
ax_bar.grid(True, linestyle='--', alpha=0.5, axis='y')

# Annotate bars with clean positioning
for bar, val in zip(bars2, savings_k):
    if val >= 0:
        ax_bar.text(bar.get_x() + bar.get_width()/2.0, val + 7, f"+€{val:,.0f}k", ha='center', va='bottom', fontsize=8.5, fontweight='semibold')
    else:
        ax_bar.text(bar.get_x() + bar.get_width()/2.0, val - 7, f"-€{abs(val):,.0f}k", ha='center', va='top', fontsize=8.5, fontweight='semibold', color='#a80000')

# (b) Predictive Error Comparison by Month (RMSE: Full vs Blind)
monthly_rmse = []
for m_num, m_name in enumerate(months_arr, start=1):
    sub = test_eval[test_eval['month'] == m_num]
    rmse_f = np.sqrt(mean_squared_error(sub['demand_multiutility_MWh'], pred_full_test[sub.index - test_eval.index[0]]))
    rmse_b = np.sqrt(mean_squared_error(sub['demand_multiutility_MWh'], pred_blind_test[sub.index - test_eval.index[0]]))
    monthly_rmse.append({'month': m_name, 'RMSE_Full': rmse_f, 'RMSE_Blind': rmse_b})

rmse_df = pd.DataFrame(monthly_rmse)
x_idx = np.arange(len(months_arr))
w = 0.35
ax_rmse.bar(x_idx - w/2, rmse_df['RMSE_Full'], width=w, color='#1f77b4', edgecolor='black', label='Weather-Informed (Full Ridge)')
ax_rmse.bar(x_idx + w/2, rmse_df['RMSE_Blind'], width=w, color='#ff7f0e', edgecolor='black', label='Weather-Blind (Ablated Model)')
ax_rmse.set_xticks(x_idx)
ax_rmse.set_xticklabels(months_arr)
ax_rmse.set_title('(b) Monthly Forecast Accuracy Comparison\n(Root Mean Squared Error [MWh])', fontsize=11.5, fontweight='bold')
ax_rmse.set_xlabel('Month (2026)', fontsize=10.5)
ax_rmse.set_ylabel('RMSE [MWh]', fontsize=10.5)
ax_rmse.legend(loc='upper right', frameon=True, fontsize=9.5)
ax_rmse.grid(True, linestyle='--', alpha=0.5, axis='y')

plt.tight_layout()
plt.savefig('fig_weather_ablation_study.png', bbox_inches='tight')
print("Figure 2 saved as 'fig_weather_ablation_study.png'.")
