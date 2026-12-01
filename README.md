# Risk-Aware Energy Procurement for a Multi-Utility

**From the Classical Newsvendor to Dynamic CVaR Stochastic Optimization**

---

## Objective

This repository implements an end-to-end stochastic optimization and machine learning pipeline for Day-Ahead wholesale electricity procurement from the perspective of an SME multi-utility in Northern Italy (`BZN|IT-North`, scaled to a 1.5% market share).

Given the strict **12:00 CET gate closure** on day $D-1$ and asymmetric real-time balancing settlement prices ($c_{\text{short}} = 200.23\text{ €/MWh} > c_{\text{DA}} = 117.00\text{ €/MWh} > c_{\text{surplus}} = 60.49\text{ €/MWh}$), the objective is to determine optimal hourly purchase quantities $q_t^*$ that:
1. Minimize expected imbalance penalty costs;
2. Protect against extreme tail-risk losses via **Conditional Value-at-Risk ($\text{CVaR}_{0.95}$)**;
3. Leverage causal demand forecasting (**Predict-then-Optimize** via Ridge Regression) using weather and calendar features.

---

## Setup

### Requirements
- Python 3.10+
- Required packages:
  ```bash
  pip install pandas numpy scipy scikit-learn cvxpy matplotlib holidays
  ```

### Dataset
- **`dataset_completo_nord_2023_2026.csv`**: Hourly dataset (33,600 hours, Jan 2023 – Oct 2026) combining:
  - Electricity demand from **Terna** (`BZN|IT-North`, scaled to 1.5% market share);
  - 2-meter ambient air temperature for Milan from **Open-Meteo / ERA5**.
- **Chronological Split:**
  - Training Set: 2023–2025 ($26,304$ hours)
  - Test Set: Jan–Oct 2026 ($7,296$ hours)

---

## Commands

Run the pipeline sequentially from the repository root:

```bash
# Step 1: Hourly statistics & normality diagnostics (Hour 12:00)
python step1_gaussian_analysis.py

# Step 2: Static SAA Linear Program vs. Gaussian Newsvendor (Case study: Dec 3, 2025)
python step2_saa_comparison.py

# Step 3: Static CVaR Linear Program & Pareto efficient frontier
python step3_cvar_analysis.py

# Step 4: Predict-then-Optimize (Ridge Regression + Dynamic NV & Dynamic CVaR evaluation on 2026)
python step4_predict_then_optimize.py

# Step 5: U-shaped thermal response curve & weather ablation study
python step5_advanced_analyses.py
```

---

## Description of Results

### 1. Normality Assessment & Static SAA (`step1`, `step2`)
- **Intra-Week Bimodality:** Unconditional hourly demand is non-normal (Jarque–Bera $p < 10^{-13}$ at 12:00) due to a $>100\text{ MWh}$ gap between weekdays ($369.1\text{ MWh}$) and weekends ($266.1\text{ MWh}$).
- **SAA vs. Gaussian:** Because $\rho^* = 59.56\%$ and weekdays form $71\%$ of the sample, the non-parametric SAA LP bids higher than the Gaussian baseline, reducing imbalance loss on Dec 3, 2025 from **€113,013.93** to **€90,312.98** (**−20.09%**).

### 2. Static CVaR & Pareto Frontier (`step3`)
- Solving the Rockafellar–Uryasev LP across $\lambda \in [0, 1]$ identifies $\lambda = 0.5$ as the balanced point of diminishing returns: expected hourly cost at 12:00 rises by only **+1.50%** (+€50.91) while $\text{CVaR}_{0.95}$ drops by **−2.38%** (−€199.04).

### 3. Predict-then-Optimize Out-of-Sample Performance (`step4`)
- **Ridge Forecast Accuracy (2026 Test Set):** $R^2 = 87.18\%$, $\text{MAE} = 19.20\text{ MWh}$, $\text{RMSE} = 26.85\text{ MWh}$ (residual $\sigma_\varepsilon$ drops from $56.0\text{ MWh}$ static error to $26.85\text{ MWh}$).
- **10-Month Financial Impact (Jan–Oct 2026):**

| Policy | Total Cost | Imbalance Loss | Gap vs. Oracle |
| :--- | :---: | :---: | :---: |
| **Oracle (Perfect Info)** | €268,089,466 | €0 | 0.00% |
| **Mean Bidding** | €293,664,171 | €25,574,705 | +9.54% |
| **Static Newsvendor** | €290,769,961 | €22,680,495 | +8.46% |
| **Dynamic Newsvendor (Ridge)** | **€277,752,203** | **€9,662,737** | **+3.60%** |
| **Dynamic CVaR ($\lambda=0.5$)** | €278,221,431 | €10,131,965 | +3.78% |

- **Cost Savings:** Dynamic Newsvendor cuts imbalance penalties by **57.40%**, saving **€13,017,759** over 10 months.
- **Tail-Risk Shield:** Dynamic CVaR ($\lambda = 0.5$, buffer $k^* = +13.04\text{ MWh}$) lowers daily $95\%$ CVaR from **€109,241** to **€103,156/day** and reduces the single worst-day loss from **€160,553** to **€147,794**.

### 4. Thermal Response & Weather Value (`step5`)
- **U-Shaped Thermal Curve:** Summer cooling sensitivity ($\beta_{\text{cool}} = +3.311\text{ MWh/°C}$) is **3.6× higher** than winter heating sensitivity ($\beta_{\text{heat}} = +0.913\text{ MWh/°C}$).
- **Weather Ablation Study:** Ignoring weather features ($HDD_t, CDD_t$) increases 2026 imbalance penalties by **€618,471 (+6.40%)**, with **>88%** of the financial value concentrated in June, July, and September.
