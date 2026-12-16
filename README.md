# Global Superstore Analytics & Predictive Workbench

A full-stack business intelligence cockpit and machine learning prediction workbench built on top of the **Global Superstore** transactional dataset (`superstore.sqlite`, 51,290 order lines from 2011 to 2014).

---

## 🌟 Key Features

### 1. Sales & Profit Overview Dashboard
- **Dynamic Multi-Slice Filtering**: Filter performance metrics across Years (2011–2014), 7 Global Markets, 3 Product Categories, and 3 Customer Segments.
- **Interactive Multi-Mode SVG Trend Chart**:
  - **Sales & Profit**: Dual-axis historical trajectory with volume peaks.
  - **Cumulative Profit**: Net profit accumulation curve approaching $1.47M.
  - **SARIMA 6M Forecast**: Forward-looking projection for 2015 with 95% confidence bounds.
- **Diagnostics & Breakdowns**:
  - Top 5 Geographic Markets & Merchandising Categories.
  - Weakest subcategory profit drain analysis (identifying chronic margin leaks).
  - Discount bands vs. average profit per order line.
  - Shipping mode speed & volume mix.

### 2. Advanced Analytics Cockpit
- **Pareto Principle (80/20) & Lorenz Concentration Visualizer**:
  - **80.8% of Total Net Profit** ($1.18M out of $1.47M) is driven by the top 20% of customers.
  - Interactive SVG **Lorenz Curve** depicting customer profit concentration against the 45-degree equality benchmark line.
  - Catalog skew: Top 10% of SKUs drive 50.4% of sales, while 28.1% of products actively destroy margin.
- **Discount Elasticity & Profit Bleed Frontier**:
  - Identifies the critical **20% Discount Tipping Point**: discounts $\le 20\%$ maintain healthy margins (10%–25%), but discounts $> 20\%$ experience an immediate collapse into negative margins with a **62%–100% loss frequency**.
  - Quantifies **$814.7K in cumulative margin bleed** caused by deep discounting.
- **Geospatial Value Intelligence (Champions vs. Drains)**:
  - **Top 5 Profit Champions**: United States, China, India, United Kingdom, France (margins 12%–25%, avg discount $<15\%$).
  - **Top 5 Chronic Profit Drains**: Turkey, Nigeria, Netherlands, Honduras, Pakistan (margins -33% to -149%, loss rates 68%–100%, avg discount 40%–70%).
- **Customer Lifecycle & Annual Cohort Survival Dynamics**:
  - Retention heatmap matrix tracking annual purchase durability from 2011 to 2014.
  - Demonstrates high customer loyalty: 2011 cohort maintains an **82.6% repeat activity rate** in Year 4.
- **Order Priority Logistics Efficiency**:
  - Compares transit lead times, average freight cost, and realized margins across *Critical*, *High*, *Medium*, and *Low* priority tiers.
  - Proves that expedited *Critical* deliveries (1.8 days) preserve top-tier margins (12.6%) through successful premium price pass-through.
- **Prescriptive Strategic Directives**:
  - 4 data-grounded executive policy recommendations: hard 20% discount ceiling, deficit market turnaround, furniture unit economics overhaul, and VIP account retention SLA programs.

### 3. Model Prediction Workbench (6 Machine Learning Tasks)
Interactive form-based inference on 6 production models:
1. **Order Profitability Classifier** (`XGBoost tuned`): Predicts whether an incoming multi-line order will be profitable or loss-making (ROC-AUC 0.970, F1 0.952).
2. **Customer Churn Risk** (`Logistic Regression tuned`): Estimates customer departure risk using recency, frequency, spend, and regional indicators (ROC-AUC 0.676, top-decile lift 2.23×).
3. **Order Profit Regression** (`Random Forest tuned`): Predicts the exact continuous dollar profit for an order configuration ($R^2$ 0.717, MAE $59.04).
4. **RFM Customer Segmentation** (`K-Means, k=4`): Clusters customer purchase behavior into strategic tiers (*Champions*, *Loyal Customers*, *At Risk*, *Lost*).
5. **Risky Order Line Anomaly Screening** (`Isolation Forest`): Unsupervised anomaly detection scoring irregular line-item margin and discount combinations.
6. **Sales Forecast Outlook** (`SARIMA`): Generates monthly sales projections for 1–12 months with a dynamic **interactive SVG Line Chart** (historical trend, forecast trajectory, and 95% confidence interval ribbon).

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+ (tested up to Python 3.13)
- SQLite3

### Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/mathyanics/global-superstore-analytics.git
cd global-superstore-analytics
python -m pip install -r requirements.txt
```

### Running the Web Application

Start the local Flask server:

```bash
python app.py
```

Open your browser and navigate to:
- **Dashboard & Advanced Cockpit**: `http://127.0.0.1:5000/`
- **Model Prediction Workbench**: `http://127.0.0.1:5000/workbench`

---

## 🧪 Running Automated Tests

Run the full test suite using Python's built-in `unittest`:

```bash
python -m unittest tests/test_app.py
```

All 6 test suites verify:
- Dashboard rendering & default KPIs
- Year, market, category, and segment filter slices
- Advanced Analytics data integrity (Pareto shares, Lorenz points, discount bleed, geo matrix, cohort retention)
- All 6 model prediction routes (including input validation and forecast line chart output)

---

## ☁️ Production Deployment (Render / Railway / Fly.io)

This project includes `Dockerfile`, `.dockerignore`, `Procfile`, and `gunicorn` in `requirements.txt` for container/PaaS platforms that support full Python ML dependencies (`scikit-learn`, `xgboost`, `statsmodels`, `pandas`) and local SQLite:

- **Railway**:
  ```bash
  npm i -g @railway/cli
  railway login
  railway init
  railway up
  ```
- **Render**: Create a **Web Service** connected to your repository (uses `Dockerfile` or `pip install -r requirements.txt` + `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120`).
- **Fly.io**:
  ```bash
  fly launch
  fly deploy
  ```
