# AI-Driven Demand Forecasting & Inventory Optimization

A machine learning system that predicts future retail product demand and converts those predictions into inventory decisions — minimizing holding and stockout costs while maintaining service levels. Built with real Walmart sales data merged with macroeconomic indicators including inflation (CPI), retail sales, and disposable income.

---

## What This Project Does

1. **Forecasts demand** — Trains XGBoost, Random Forest, Neural Net, and Transformer models on historical daily sales data to predict future unit sales per item
2. **Optimizes inventory** — Uses predictions to calculate reorder points and safety stock using a z-score safety stock formula targeting a 95% service level
3. **Simulates outcomes** — Runs an inventory simulation over the holdout period to measure total cost and achieved service level
4. **Deploys interactively** — Serves a Streamlit web app where users can adjust parameters, override CPI for inflation scenarios, and view results in real time

---

## Data Sources

| Dataset | Source | Description |
|---|---|---|
| M5 Sales Data | Walmart / Kaggle M5 Competition | Daily unit sales for 100 food products at Store CA_1, ~5 years of real transactions |
| CPI-U (Inflation) | US Bureau of Labor Statistics | Monthly Consumer Price Index — captures inflation trends |
| Retail Sales | US Census Bureau | Monthly national retail & food services sales totals |
| Disposable Income | Bureau of Economic Analysis (BEA) | Monthly US household disposable income after taxes |

The macro data (CPI, retail sales, income) is merged monthly into the sales dataset so the model can learn how economic conditions affect consumer demand — improving accuracy during volatile markets.

---

## Project Structure

```
capstone project/
├── data/
│   ├── raw/                        # Original unprocessed data files
│   │   ├── historical-cpi-u-202603.xlsx
│   │   ├── mrtssales92-present.xlsx
│   │   ├── Table.csv
│   │   └── tsadprectbl3.csv
│   └── processed/                  # Cleaned and merged datasets
│       ├── merged_sales_macro.csv
│       ├── sales_train_validation.csv
│       ├── calendar.csv
│       └── sell_prices.csv
├── src/
│   ├── data_prep.py                # Data loading, cleaning, and merging
│   ├── feature_engineering.py      # Feature creation (lags, rolling stats, macro)
│   ├── model.py                    # Model training pipeline (XGBoost, RF, MLP, Transformer)
│   ├── optimization.py             # Reorder point and safety stock calculation
│   ├── simulation.py               # Inventory simulation over time
│   └── visualization.py            # Chart generation for outputs
├── app/
│   └── streamlit_app.py            # Interactive web dashboard
├── notebooks/
│   └── 02_train_model.executed.ipynb  # Full end-to-end training notebook with outputs
├── outputs/
│   └── plots/                      # Generated charts (RMSE, predictions, cost, etc.)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Features Engineered (20 total)

**Temporal** — `day_of_week`, `month_num`, `week_of_year`

**Lag Features** — `lag_1`, `lag_7`, `lag_14`, `lag_28`
Past sales at 1, 7, 14, and 28-day intervals — gives the model demand memory and weekly/monthly seasonality awareness.

**Rolling Statistics** — `rolling_mean_7`, `rolling_mean_28`, `rolling_std_7`, `rolling_std_28`
Short and long-term demand trend and volatility signals.

**Price** — `sell_price`, `price_change`, `price_rolling_mean`

**Macroeconomic** — `cpi`, `retail_sales_total`, `disposable_income`, `inflation_rate`, `retail_growth`, `income_growth`
Month-over-month growth rates derived from the macro data sources — allows the model to respond to economic shifts before they appear in sales trends.

---

## Model Results

All models evaluated on an 80/20 temporal train-test split (test set = most recent 20% of dates).

| Model | RMSE | Weighted RMSE |
|---|---|---|
| **XGBoost** | **2.1621** | 5.9370 |
| Random Forest | 2.2108 | **5.8695** |
| Neural Net (MLP) | 2.1777 | 6.0467 |
| Transformer | 3.1771 | 9.6677 |

- **XGBoost** wins on raw RMSE (lower = more accurate predictions overall)
- **Random Forest** wins on weighted RMSE (which weights high-demand periods more heavily)
- XGBoost is used as the primary model in deployment

---

## Inventory Optimization

Uses the statistical safety stock formula with a normal distribution assumption:

```
Safety Stock = z × σ_demand × √(lead_time)
Reorder Point = Demand During Lead Time + Safety Stock
```

| Parameter | Value |
|---|---|
| Service Level Target | 95% |
| z-score | 1.645 |
| Lead Time | 7 days |
| Reorder Point | 17.25 units |
| Safety Stock | 11.17 units |

**Simulation results (holdout period):**
- Total inventory cost: $502,913.78
- Achieved service level: 62.07%

The gap between 95% target and 62.07% achieved is caused by forecast error amplification — prediction errors compound across 100 items over the 7-day lead time. The identified fix is to replace `σ_demand` with `RMSE_forecast` in the safety stock formula, which would bring actual performance closer to the theoretical target.

---

## Running Locally

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Run the Streamlit app**
```bash
streamlit run app/streamlit_app.py
```

Then open http://localhost:8501 in your browser.

---

## Running with Docker

```bash
docker compose up --build
```

Then open http://localhost:8501. The `./data` directory is mounted as a volume so the container reads your local data files.

---

## Streamlit App Features

- **Sidebar controls** — Number of items, service level target, lead time, optional CPI override
- **CPI override** — Enter a custom inflation value to simulate how demand shifts under different economic conditions
- **5 interactive tabs** — Predictions vs Actual, Feature Importance, Inventory Decisions (with annotated simulation chart), Cost Analysis, 30-Day Forecast
- **Cached models** — Uses `@st.cache_resource` so the model trains once and stays in memory across reruns

---

## Requirements

```
streamlit>=1.32
xgboost>=2.0
scikit-learn>=1.4
pandas>=2.0
numpy>=1.26
plotly>=5.20
openpyxl>=3.1
tensorflow>=2.15 (optional — required for Transformer model)
```
