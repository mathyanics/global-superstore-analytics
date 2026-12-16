from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, abort, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATABASE_PATH = ROOT / "superstore.sqlite"
RANDOM_STATE = 42

TASKS = [
    {"key": "profitability", "label": "Order profitability", "model": "XGBoost tuned"},
    {"key": "churn", "label": "Customer churn", "model": "Logistic Regression tuned"},
    {"key": "profit", "label": "Order profit estimate", "model": "Random Forest tuned"},
    {"key": "rfm", "label": "RFM segment", "model": "K-Means, k=4"},
    {"key": "anomaly", "label": "Risky order line", "model": "Isolation Forest"},
    {"key": "forecast", "label": "Sales forecast", "model": "SARIMA"},
]

ORDER_CATEGORICALS = [
    "segment", "market", "ship_mode", "order_priority", "top_category", "top_sub_cat"
]
CHURN_CATEGORICALS = ["segment", "market", "top_category"]
MODELING_BENCHMARKS = [
    {"task": "Order profitability", "model": "XGBoost tuned", "metric": "ROC-AUC 0.970", "detail": "F1 0.952 · held-out orders", "tone": "green"},
    {"task": "Customer churn", "model": "Logistic Regression tuned", "metric": "ROC-AUC 0.676", "detail": "Top-decile lift 2.23×", "tone": "gold"},
    {"task": "Profit regression", "model": "Random Forest tuned", "metric": "R² 0.717", "detail": "MAE $59.04 per order", "tone": "green"},
    {"task": "RFM segmentation", "model": "K-Means · k=4", "metric": "Silhouette 0.29", "detail": "Bootstrap ARI 0.959", "tone": "gold"},
    {"task": "Anomaly detection", "model": "Isolation Forest", "metric": "Precision 0.81", "detail": "Score AUC 0.909 · recall 0.18", "tone": "rose"},
    {"task": "Sales forecast", "model": "SARIMA", "metric": "MAPE 13.90%", "detail": "MAE $67.2K · 6-month holdout", "tone": "green"},
]


def load_analysis_frame(database_path: Path) -> pd.DataFrame:
    with sqlite3.connect(database_path) as connection:
        orders = pd.read_sql("SELECT * FROM orders", connection)
        items = pd.read_sql("SELECT * FROM order_items", connection)
        customers = pd.read_sql("SELECT * FROM dim_customers", connection)
        products = pd.read_sql("SELECT * FROM dim_products", connection)
        locations = pd.read_sql("SELECT * FROM dim_locations", connection)

    frame = (items
             .merge(orders, on="order_key")
             .merge(customers, on="customer_id")
             .merge(products, on="product_id")
             .merge(locations, on="location_id"))
    frame["order_date"] = pd.to_datetime(frame["order_date"])
    frame["ship_date"] = pd.to_datetime(frame["ship_date"])
    return frame


def load_artifact(filename: str) -> tuple[Any, dict[str, Any]]:
    artifact = joblib.load(MODEL_DIR / filename)
    if isinstance(artifact, dict) and "model" in artifact:
        return artifact["model"], artifact
    return artifact, {}


def build_preprocessing(frame: pd.DataFrame, models: dict[str, Any]) -> dict[str, Any]:
    observation = frame[frame["order_date"].dt.year <= 2013]
    active_2014 = set(frame.loc[frame["order_date"].dt.year == 2014, "customer_id"])
    max_observation_date = observation["order_date"].max()
    churn = (observation.groupby("customer_id")
             .agg(
                 recency=("order_date", lambda values: (max_observation_date - values.max()).days),
                 frequency=("order_key", "nunique"),
                 monetary=("sales", "sum"),
                 avg_discount=("discount", "mean"),
                 n_products=("product_id", "nunique"),
                 segment=("segment", "first"),
                 market=("market", "first"),
                 top_category=("category", lambda values: values.value_counts().index[0]),
             ).reset_index())
    churn["churned"] = (~churn["customer_id"].isin(active_2014)).astype(int)
    churn_features = pd.get_dummies(
        churn.drop(columns=["customer_id", "churned"]),
        columns=CHURN_CATEGORICALS,
        drop_first=True,
    )
    churn_target = churn["churned"]
    churn_train, _, _, _ = train_test_split(
        churn_features.to_numpy(dtype=float),
        churn_target.to_numpy(dtype=int),
        test_size=0.2,
        stratify=churn_target.to_numpy(dtype=int),
        random_state=RANDOM_STATE,
    )
    churn_artifact = models["churn"]["artifact"]
    churn_scaler = churn_artifact.get("scaler") or StandardScaler().fit(churn_train)
    churn_columns = churn_artifact.get("features") or list(churn_features.columns)

    rfm = (frame.groupby("customer_id")
           .agg(
               recency=("order_date", lambda values: (frame["order_date"].max() - values.max()).days),
               frequency=("order_key", "nunique"),
               monetary=("sales", "sum"),
           ))
    rfm_log = np.log1p(rfm[["recency", "frequency", "monetary"]])
    rfm_artifact = models["rfm"]["artifact"]
    rfm_scaler = rfm_artifact.get("scaler") or StandardScaler().fit(rfm_log.to_numpy(dtype=float))
    rfm_columns = rfm_artifact.get("features") or ["recency", "frequency", "monetary"]
    rfm_scaled = pd.DataFrame(
        rfm_scaler.transform(rfm_log.to_numpy(dtype=float)), columns=rfm_columns
    )
    rfm_model = models["rfm"]["model"]
    rfm_clusters = rfm_model.predict(rfm_scaled.to_numpy(dtype=float))
    centers = rfm_scaled.groupby(rfm_clusters).mean()
    value_score = centers["monetary"] + centers["frequency"] - centers["recency"]
    rank = value_score.sort_values(ascending=False).index.tolist()
    segment_names = rfm_artifact.get("segment_names") or {
        rank[0]: "Champions",
        rank[1]: "Loyal Customers",
        rank[2]: "At Risk",
        rank[3]: "Lost",
    }

    anomaly = frame[["sales", "profit", "discount", "quantity", "shipping_cost"]].copy()
    anomaly["margin"] = anomaly["profit"] / anomaly["sales"].replace(0, np.nan)
    anomaly["margin"] = anomaly["margin"].fillna(0)
    anomaly_features = anomaly.apply(lambda values: np.sign(values) * np.log1p(np.abs(values)))
    anomaly_artifact = models["anomaly"]["artifact"]
    anomaly_scaler = anomaly_artifact.get("scaler") or StandardScaler().fit(
        anomaly_features.to_numpy(dtype=float)
    )

    return {
        "churn_scaler": churn_scaler,
        "churn_columns": churn_columns,
        "rfm_scaler": rfm_scaler,
        "rfm_columns": rfm_columns,
        "rfm_segment_names": segment_names,
        "anomaly_scaler": anomaly_scaler,
    }


def form_number(name: str, label: str, minimum: float | None = None,
                maximum: float | None = None, integer: bool = False) -> float | int:
    raw_value = request.form.get(name, "").strip()
    if not raw_value:
        raise ValueError(f"{label} is required.")
    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{label} must be a number.") from error
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a valid number.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {maximum}.")
    if integer:
        if not value.is_integer():
            raise ValueError(f"{label} must be a whole number.")
        return int(value)
    return value


def form_choice(name: str, label: str, choices: list[str]) -> str:
    value = request.form.get(name, "")
    if value not in choices:
        raise ValueError(f"Select a valid {label.lower()}.")
    return value


def make_order_row(form_values: Any, options: dict[str, list[str]]) -> pd.DataFrame:
    return pd.DataFrame([{
        "n_items": form_number("n_items", "Line items", 1, 1000, True),
        "total_sales": form_number("total_sales", "Total sales", 0),
        "total_qty": form_number("total_qty", "Total quantity", 1, 10000, True),
        "avg_discount": form_number("avg_discount", "Average discount", 0, 0.85),
        "max_discount": form_number("max_discount", "Maximum discount", 0, 0.85),
        "total_shipping": form_number("total_shipping", "Total shipping cost", 0),
        "n_products": form_number("n_products", "Unique products", 1, 1000, True),
        "segment": form_choice("segment", "segment", options["segments"]),
        "market": form_choice("market", "market", options["markets"]),
        "ship_mode": form_choice("ship_mode", "ship mode", options["ship_modes"]),
        "order_priority": form_choice("order_priority", "priority", options["priorities"]),
        "top_category": form_choice("top_category", "category", options["categories"]),
        "top_sub_cat": form_choice("top_sub_cat", "sub-category", options["sub_categories"]),
        "ship_days": form_number("ship_days", "Shipping days", 0, 365, True),
        "order_month": form_number("order_month", "Order month", 1, 12, True),
        "order_year": form_number("order_year", "Order year", 2011, 2035, True),
        "order_quarter": form_number("order_quarter", "Order quarter", 1, 4, True),
        "avg_line_value": form_number("avg_line_value", "Average line value", 0),
    }])


def compact_currency(value: float) -> str:
    absolute_value = abs(value)
    if absolute_value >= 1_000_000:
        return f"{'-' if value < 0 else ''}${absolute_value / 1_000_000:.2f}M"
    if absolute_value >= 1_000:
        return f"{'-' if value < 0 else ''}${absolute_value / 1_000:.1f}K"
    return f"{'-' if value < 0 else ''}${absolute_value:,.0f}"


def build_dashboard_data(frame: pd.DataFrame, selected_year: int | None,
                         selected_market: str | None = None,
                         selected_category: str | None = None,
                         selected_segment: str | None = None,
                         full_frame: pd.DataFrame | None = None,
                         forecast_model: Any = None) -> dict[str, Any]:
    filtered = frame if selected_year is None else frame[frame["order_date"].dt.year == selected_year]
    if selected_market:
        filtered = filtered[filtered["market"] == selected_market]
    if selected_category:
        filtered = filtered[filtered["category"] == selected_category]
    if selected_segment:
        filtered = filtered[filtered["segment"] == selected_segment]
    total_sales = float(filtered["sales"].sum())
    total_profit = float(filtered["profit"].sum())
    order_profit = filtered.groupby("order_key")["profit"].sum()
    order_count = int(filtered["order_key"].nunique())
    customer_count = int(filtered["customer_id"].nunique())
    margin = total_profit / total_sales * 100 if total_sales else 0
    unprofitable_order_share = float(order_profit.lt(0).mean() * 100) if len(order_profit) else 0

    monthly = (filtered.set_index("order_date")
               .resample("ME")
               .agg(sales=("sales", "sum"), profit=("profit", "sum")))
    cum_profit_running = 0.0
    monthly_series = []
    for date, row in monthly.iterrows():
        cum_profit_running += float(row.profit)
        monthly_series.append({
            "month": date.strftime("%b %y"),
            "sales": float(row.sales),
            "profit": float(row.profit),
            "cum_profit": round(cum_profit_running, 2),
        })
    peak_month = monthly["sales"].idxmax() if len(monthly) else None

    # SARIMA forecast series (if forecast_model available)
    forecast_series: list[dict[str, Any]] = []
    if forecast_model is not None and hasattr(forecast_model, "get_forecast"):
        try:
            fc = forecast_model.get_forecast(steps=6)
            conf = fc.conf_int()
            for dt, val in fc.predicted_mean.items():
                forecast_series.append({
                    "month": dt.strftime("%b %y"),
                    "sales": round(float(val), 2),
                    "lower": round(float(conf.loc[dt].iloc[0]), 2),
                    "upper": round(float(conf.loc[dt].iloc[1]), 2),
                })
        except Exception:
            forecast_series = []

    def breakdown(column: str) -> list[dict[str, Any]]:
        grouped = (filtered.groupby(column)
                  .agg(sales=("sales", "sum"), profit=("profit", "sum"), orders=("order_key", "nunique"))
                  .sort_values("sales", ascending=False))
        max_sales = float(grouped["sales"].max()) if len(grouped) else 0
        return [
            {
                "name": str(name),
                "sales": compact_currency(float(row.sales)),
                "profit": compact_currency(float(row.profit)),
                "orders": f"{int(row.orders):,}",
                "margin": f"{(row.profit / row.sales * 100) if row.sales else 0:.1f}%",
                "margin_raw": (float(row.profit) / float(row.sales) * 100) if row.sales else 0,
                "share": (float(row.sales) / total_sales * 100) if total_sales else 0,
                "bar_width": (float(row.sales) / max_sales * 100) if max_sales else 0,
            }
            for name, row in grouped.iterrows()
        ]

    subcategories = (filtered.groupby("sub_category")
                     .agg(sales=("sales", "sum"), profit=("profit", "sum"))
                     .sort_values("profit"))
    bottom_subcategories = subcategories.head(5)
    max_subcategory_profit = float(bottom_subcategories["profit"].abs().max()) if len(bottom_subcategories) else 0
    subcategory_profit = [
        {
            "name": str(name),
            "sales": compact_currency(float(row.sales)),
            "profit": compact_currency(float(row.profit)),
            "profit_raw": float(row.profit),
            "bar_left": 50 - (abs(float(row.profit)) / max_subcategory_profit * 50) if row.profit < 0 and max_subcategory_profit else 50,
            "bar_width": abs(float(row.profit)) / max_subcategory_profit * 50 if max_subcategory_profit else 0,
        }
        for name, row in bottom_subcategories.iterrows()
    ]

    discount_labels = ["0%", "1-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-85%"]
    discount_bands = pd.cut(
        filtered["discount"],
        bins=[-0.001, 0.000001, 0.100001, 0.200001, 0.300001, 0.400001,
              0.500001, 0.600001, 0.700001, 0.850001],
        labels=discount_labels,
        include_lowest=True,
    )
    discount_stats = (filtered.assign(discount_band=discount_bands)
                      .groupby("discount_band", observed=True)
                      .agg(lines=("profit", "size"), sales=("sales", "sum"),
                           profit=("profit", "sum"), avg_profit=("profit", "mean")))
    discount_top_volume = (discount_stats.sort_values("lines", ascending=False)
                           .head(5).sort_index())
    discount_max_profit = float(discount_top_volume["avg_profit"].abs().max()) if len(discount_top_volume) else 0
    discount_economics = [
        {
            "band": str(band),
            "lines": f"{int(row.lines):,}",
            "sales": compact_currency(float(row.sales)),
            "profit": compact_currency(float(row.profit)),
            "avg_profit": compact_currency(float(row.avg_profit)),
            "avg_profit_raw": float(row.avg_profit),
            "loss_share": float(filtered.loc[discount_bands == band, "profit"].lt(0).mean() * 100),
            "bar_width": abs(float(row.avg_profit)) / discount_max_profit * 100 if discount_max_profit else 0,
        }
        for band, row in discount_top_volume.iterrows()
    ]

    all_market_rows = breakdown("market")
    market_rows = all_market_rows[:5]
    category_rows = breakdown("category")
    segment_rows = breakdown("segment")
    negative_discount_band = next(
        (str(band) for band, row in discount_stats.iterrows() if row.avg_profit < 0), "None"
    )
    lowest_margin_market = min(all_market_rows, key=lambda item: item["margin_raw"]) if all_market_rows else None
    top_market = all_market_rows[0] if all_market_rows else None
    top_category = category_rows[0] if category_rows else None
    top_segment = segment_rows[0] if segment_rows else None
    most_profitable_category = max(category_rows, key=lambda item: item["margin_raw"]) if category_rows else None
    order_shipping = filtered[["order_key", "ship_date", "order_date"]].drop_duplicates("order_key")
    order_shipping["ship_days"] = (order_shipping["ship_date"] - order_shipping["order_date"]).dt.days
    shipping_mode = (filtered.groupby("ship_mode")
                     .agg(lines=("order_key", "size"), sales=("sales", "sum"))
                     .sort_values("sales", ascending=False))
    max_shipping_sales = float(shipping_mode["sales"].max()) if len(shipping_mode) else 0
    shipping_modes = [
        {
            "name": str(name),
            "lines": f"{int(row.lines):,}",
            "sales": compact_currency(float(row.sales)),
            "bar_width": float(row.sales) / max_shipping_sales * 100 if max_shipping_sales else 0,
        }
        for name, row in shipping_mode.iterrows()
    ]

    # --- ADVANCED ANALYTICS ENHANCEMENTS ---
    # 1. Pareto Concentration (80/20)
    cust_profit = filtered.groupby("customer_id")["profit"].sum().sort_values(ascending=False).values
    cust_sales = filtered.groupby("customer_id")["sales"].sum().sort_values(ascending=False).values
    n_cust = len(cust_profit)
    if n_cust > 0:
        top_20_idx = max(1, int(n_cust * 0.2))
        top_10_idx = max(1, int(n_cust * 0.1))
        pareto_cust_profit_20 = float(np.sum(cust_profit[:top_20_idx]) / total_profit * 100) if total_profit > 0 else 0
        pareto_cust_sales_20 = float(np.sum(cust_sales[:top_20_idx]) / total_sales * 100) if total_sales > 0 else 0
        pareto_cust_profit_10 = float(np.sum(cust_profit[:top_10_idx]) / total_profit * 100) if total_profit > 0 else 0

        lorenz_curve = []
        cum_p = np.cumsum(cust_profit)
        for decile in range(0, 11):
            pct_x = decile * 10
            idx = min(n_cust - 1, int(n_cust * (decile / 10))) if decile > 0 else 0
            pct_y = float(cum_p[idx] / total_profit * 100) if (total_profit > 0 and decile > 0) else 0
            lorenz_curve.append({"x": pct_x, "y": round(pct_y, 1)})
    else:
        pareto_cust_profit_20 = pareto_cust_sales_20 = pareto_cust_profit_10 = 0
        lorenz_curve = []

    prod_profit = filtered.groupby("product_id")["profit"].sum()
    prod_sales = filtered.groupby("product_id")["sales"].sum().sort_values(ascending=False).values
    n_prod = len(prod_sales)
    if n_prod > 0:
        top_10_prod_idx = max(1, int(n_prod * 0.1))
        pareto_prod_sales_10 = float(np.sum(prod_sales[:top_10_prod_idx]) / total_sales * 100) if total_sales > 0 else 0
        pareto_prod_unprofitable = float((prod_profit < 0).mean() * 100)
    else:
        pareto_prod_sales_10 = pareto_prod_unprofitable = 0

    # 2. Detailed Discount Spectrum & Margin Bleed
    disc_spectrum_brackets = pd.cut(
        filtered["discount"],
        bins=[-0.001, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0],
        labels=["0%", "1-10%", "11-20%", "21-30%", "31-40%", "41-50%", "51-60%", "61-70%", ">70%"],
        include_lowest=True,
    )
    disc_spec_df = (filtered.assign(bracket=disc_spectrum_brackets)
                    .groupby("bracket", observed=True)
                    .agg(lines=("profit", "size"), sales=("sales", "sum"), profit=("profit", "sum"))
                    .reset_index())
    discount_spectrum = []
    total_bleed = 0.0
    for _, r in disc_spec_df.iterrows():
        s = float(r["sales"])
        p = float(r["profit"])
        margin_pct = (p / s * 100) if s > 0 else 0
        loss_pct = float(filtered.loc[disc_spectrum_brackets == r["bracket"], "profit"].lt(0).mean() * 100)
        if p < 0:
            total_bleed += abs(p)
        discount_spectrum.append({
            "bracket": str(r["bracket"]),
            "lines": f"{int(r['lines']):,}",
            "sales": compact_currency(s),
            "profit": compact_currency(p),
            "margin": f"{margin_pct:.1f}%",
            "margin_raw": margin_pct,
            "loss_pct": round(loss_pct, 1),
        })

    # 3. Geo Matrix (Champions vs Drains)
    geo_df = (filtered.groupby(["country", "market"])
              .agg(sales=("sales", "sum"), profit=("profit", "sum"), orders=("order_key", "nunique"),
                   avg_discount=("discount", "mean"))
              .reset_index())
    geo_df["margin"] = (geo_df["profit"] / geo_df["sales"].replace(0, np.nan) * 100).fillna(0)
    loss_rate_map = filtered.groupby("country")["profit"].apply(lambda p: (p < 0).mean() * 100).to_dict()
    geo_df["loss_rate"] = geo_df["country"].map(loss_rate_map).fillna(0)

    champions = geo_df.sort_values("profit", ascending=False).head(5)
    drains = geo_df.sort_values("profit", ascending=True).head(5)

    geo_champions = [
        {
            "country": str(r.country), "market": str(r.market),
            "sales": compact_currency(float(r.sales)), "profit": compact_currency(float(r.profit)),
            "margin": f"{r.margin:.1f}%", "discount": f"{r.avg_discount * 100:.1f}%",
            "loss_rate": f"{r.loss_rate:.1f}%",
        }
        for _, r in champions.iterrows()
    ]
    geo_drains = [
        {
            "country": str(r.country), "market": str(r.market),
            "sales": compact_currency(float(r.sales)), "profit": compact_currency(float(r.profit)),
            "margin": f"{r.margin:.1f}%", "discount": f"{r.avg_discount * 100:.1f}%",
            "loss_rate": f"{r.loss_rate:.1f}%",
        }
        for _, r in drains.iterrows()
    ]

    # 4. Logistics & Order Priority Matrix
    prio_df = (filtered.groupby("order_priority")
               .agg(orders=("order_key", "nunique"),
                    avg_cost=("shipping_cost", "mean"),
                    sales=("sales", "sum"),
                    profit=("profit", "sum"))
               .reset_index())
    prio_orders = filtered[["order_key", "order_priority", "order_date", "ship_date"]].drop_duplicates("order_key").copy()
    prio_orders["ship_days"] = (prio_orders["ship_date"] - prio_orders["order_date"]).dt.days
    prio_days = prio_orders.groupby("order_priority")["ship_days"].mean().to_dict()

    priority_matrix = []
    for prio_name in ["Critical", "High", "Medium", "Low"]:
        match = prio_df[prio_df["order_priority"] == prio_name]
        if len(match):
            r = match.iloc[0]
            s = float(r.sales)
            p = float(r.profit)
            priority_matrix.append({
                "priority": prio_name,
                "orders": f"{int(r.orders):,}",
                "ship_days": f"{prio_days.get(prio_name, 0.0):.1f}d",
                "avg_cost": f"${float(r.avg_cost):.2f}",
                "sales": compact_currency(s),
                "profit": compact_currency(p),
                "margin": f"{(p / s * 100) if s > 0 else 0:.1f}%",
            })

    # 5. Cohort Retention Matrix (Full history context)
    ref_frame = full_frame if full_frame is not None else frame
    cust_first = ref_frame.groupby("customer_id")["order_date"].min().dt.year.rename("cohort_year")
    cohort_frame = ref_frame.merge(cust_first, on="customer_id")
    cohort_frame["order_year"] = cohort_frame["order_date"].dt.year
    cohort_counts = cohort_frame.groupby(["cohort_year", "order_year"])["customer_id"].nunique().unstack()

    cohort_matrix = []
    years_list = [2011, 2012, 2013, 2014]
    for c_year in years_list:
        base_size = cohort_counts.loc[c_year, c_year] if c_year in cohort_counts.index else 0
        row = {"cohort": f"Cohort {c_year}", "base": int(base_size) if not pd.isna(base_size) else 0}
        for o_year in years_list:
            if o_year < c_year:
                row[f"y_{o_year}"] = "—"
                row[f"rate_{o_year}"] = 0
            else:
                cnt = cohort_counts.loc[c_year, o_year] if (c_year in cohort_counts.index and o_year in cohort_counts.columns and not pd.isna(cohort_counts.loc[c_year, o_year])) else 0
                pct = (cnt / base_size * 100) if (base_size > 0 and not pd.isna(base_size)) else 0
                row[f"y_{o_year}"] = f"{pct:.1f}%"
                row[f"rate_{o_year}"] = round(pct, 1)
        cohort_matrix.append(row)

    return {
        "period": "All years" if selected_year is None else str(selected_year),
        "selected_market": selected_market or "all",
        "selected_category": selected_category or "all",
        "selected_segment": selected_segment or "all",
        "sales": compact_currency(total_sales),
        "profit": compact_currency(total_profit),
        "margin": f"{margin:.1f}%",
        "orders": f"{order_count:,}",
        "customers": f"{customer_count:,}",
        "unprofitable_orders": f"{unprofitable_order_share:.1f}%",
        "monthly": monthly_series,
        "forecast_series": forecast_series,
        "peak_month": peak_month.strftime("%b %Y") if peak_month is not None else "—",
        "peak_sales": compact_currency(float(monthly["sales"].max())) if len(monthly) else "$0",
        "peak_profit": compact_currency(float(monthly.loc[peak_month, "profit"])) if peak_month is not None else "$0",
        "line_loss_share": f"{filtered['profit'].lt(0).mean() * 100:.1f}%" if len(filtered) else "0.0%",
        "top_market": top_market,
        "top_category": top_category,
        "top_segment": top_segment,
        "most_profitable_category": most_profitable_category,
        "markets": market_rows,
        "market_count": len(all_market_rows),
        "categories": category_rows,
        "segments": segment_rows,
        "subcategory_profit": subcategory_profit,
        "subcategory_count": len(subcategories),
        "discount_economics": discount_economics,
        "discount_band_count": len(discount_stats),
        "negative_discount_band": negative_discount_band,
        "lowest_margin_market": lowest_margin_market,
        "shipping_average_days": f"{order_shipping['ship_days'].mean():.1f}" if len(order_shipping) else "0.0",
        "same_next_day_share": f"{order_shipping['ship_days'].le(1).mean() * 100:.1f}%" if len(order_shipping) else "0.0%",
        "shipping_modes": shipping_modes,
        # Advanced Analytics Additions:
        "pareto": {
            "customer_profit_20": f"{pareto_cust_profit_20:.1f}%",
            "customer_sales_20": f"{pareto_cust_sales_20:.1f}%",
            "customer_profit_10": f"{pareto_cust_profit_10:.1f}%",
            "product_sales_10": f"{pareto_prod_sales_10:.1f}%",
            "product_unprofitable": f"{pareto_prod_unprofitable:.1f}%",
            "lorenz_curve": lorenz_curve,
        },
        "discount_deep": {
            "total_bleed": compact_currency(total_bleed),
            "tipping_point": "20% Discount",
            "spectrum": discount_spectrum,
        },
        "geo_matrix": {
            "champions": geo_champions,
            "drains": geo_drains,
        },
        "priority_matrix": priority_matrix,
        "cohort_matrix": cohort_matrix,
    }


def build_model_insights(frame: pd.DataFrame, models: dict[str, Any],
                         preprocess: dict[str, Any]) -> dict[str, Any]:
    customer_rfm = (frame.groupby("customer_id")
                    .agg(
                        recency=("order_date", lambda values: (frame["order_date"].max() - values.max()).days),
                        frequency=("order_key", "nunique"),
                        monetary=("sales", "sum"),
                        segment=("segment", "first"),
                    ))
    rfm_features = np.log1p(customer_rfm[["recency", "frequency", "monetary"]])
    rfm_scaled = pd.DataFrame(
        preprocess["rfm_scaler"].transform(rfm_features),
        columns=preprocess["rfm_columns"],
    )
    rfm_model = models["rfm"]["model"]
    cluster_labels = rfm_model.predict(rfm_scaled)
    customer_rfm["cluster"] = cluster_labels
    customer_rfm["segment_name"] = [
        preprocess["rfm_segment_names"].get(int(label), "Other") for label in cluster_labels
    ]
    rfm_profile = (customer_rfm.groupby("segment_name")
                   .agg(customers=("monetary", "size"), revenue=("monetary", "sum"),
                        avg_recency=("recency", "mean"), avg_frequency=("frequency", "mean"))
                   .sort_values("revenue", ascending=False))
    rfm_total_revenue = float(rfm_profile["revenue"].sum())
    rfm_clusters = [
        {
            "name": name,
            "customers": f"{int(row.customers):,}",
            "customer_share": float(row.customers) / len(customer_rfm) * 100,
            "revenue": compact_currency(float(row.revenue)),
            "revenue_share": float(row.revenue) / rfm_total_revenue * 100 if rfm_total_revenue else 0,
            "avg_frequency": f"{row.avg_frequency:.1f}",
            "avg_recency": f"{row.avg_recency:.0f}d",
        }
        for name, row in rfm_profile.iterrows()
    ]
    observation = frame[frame["order_date"].dt.year <= 2013]
    active_2014 = set(frame.loc[frame["order_date"].dt.year == 2014, "customer_id"])
    churn_customers = (observation.groupby("customer_id")
                       .agg(market=("market", "first"))
                       .reset_index())
    churn_customers["churned"] = (~churn_customers["customer_id"].isin(active_2014)).astype(int)
    churn_market = (churn_customers.groupby("market")
                    .agg(customers=("customer_id", "size"), churn_rate=("churned", "mean"))
                    .sort_values("churn_rate", ascending=False))
    churn_markets = [
        {"name": str(name), "customers": f"{int(row.customers):,}",
         "rate": float(row.churn_rate) * 100}
        for name, row in churn_market.head(5).iterrows()
    ]

    return {
        "benchmarks": MODELING_BENCHMARKS,
        "rfm_clusters": rfm_clusters,
        "rfm_silhouette": "0.29",
        "churn_markets": churn_markets,
        "cohort_note": "RFM uses the full transaction history; churn labels compare 2011–13 activity with 2014.",
    }


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024
    frame = load_analysis_frame(DATABASE_PATH)
    model_specs = {
        "profitability": "order_profitability_xgboost_tuned.joblib",
        "churn": "churn_logistic_regression_tuned.joblib",
        "profit": "profit_regression_random_forest_tuned.joblib",
        "rfm": "rfm_k-means.joblib",
        "anomaly": "anomaly_isolation_forest.joblib",
        "forecast": "forecast_sarima.joblib",
    }
    models: dict[str, dict[str, Any]] = {}
    missing_models = []
    for key, filename in model_specs.items():
        artifact_path = MODEL_DIR / filename
        if not artifact_path.exists():
            missing_models.append(filename)
            continue
        model, artifact = load_artifact(filename)
        models[key] = {"model": model, "artifact": artifact}
    if missing_models:
        raise FileNotFoundError(f"Model artifacts not found: {', '.join(missing_models)}")

    preprocess = build_preprocessing(frame, models)
    model_insights = build_model_insights(frame, models, preprocess)
    options = {
        "segments": sorted(frame["segment"].dropna().unique().tolist()),
        "markets": sorted(frame["market"].dropna().unique().tolist()),
        "ship_modes": sorted(frame["ship_mode"].dropna().unique().tolist()),
        "priorities": sorted(frame["order_priority"].dropna().unique().tolist()),
        "categories": sorted(frame["category"].dropna().unique().tolist()),
        "sub_categories": sorted(frame["sub_category"].dropna().unique().tolist()),
    }
    years = sorted(frame["order_date"].dt.year.unique().astype(int).tolist())
    app.config.update(ANALYSIS_FRAME=frame, MODELS=models, PREPROCESS=preprocess,
                      OPTIONS=options, YEARS=years, MODEL_INSIGHTS=model_insights)

    @app.get("/")
    def dashboard():
        requested_year = request.args.get("year", "all")
        selected_year = int(requested_year) if requested_year.isdigit() and int(requested_year) in years else None
        requested_market = request.args.get("market", "all")
        selected_market = requested_market if requested_market in options["markets"] else None
        requested_category = request.args.get("category", "all")
        selected_category = requested_category if requested_category in options["categories"] else None
        requested_segment = request.args.get("segment", "all")
        selected_segment = requested_segment if requested_segment in options["segments"] else None
        dashboard_data = build_dashboard_data(
            frame, selected_year, selected_market, selected_category, selected_segment,
            full_frame=frame, forecast_model=models.get("forecast", {}).get("model")
        )
        return render_template("dashboard.html", tasks=TASKS, years=years,
                               selected_year=requested_year if selected_year is not None else "all",
                               selected_market=requested_market if selected_market else "all",
                               selected_category=requested_category if selected_category else "all",
                               selected_segment=requested_segment if selected_segment else "all",
                               markets=options["markets"], categories=options["categories"],
                               segments=options["segments"], dashboard=dashboard_data,
                               model_insights=model_insights)

    @app.get("/workbench")
    def index():
        requested_task = request.args.get("task", "profitability")
        active_task = requested_task if requested_task in model_specs else "profitability"
        default_forecast = None
        try:
            default_forecast = predict_task("forecast", {"horizon": "6"}, frame, models, preprocess, options)
        except Exception:
            pass
        return render_template("index.html", tasks=TASKS, active_task=active_task,
                               options=options, result=None, error=None, form_values={},
                               default_forecast=default_forecast)

    @app.post("/predict/<task>")
    def predict(task: str):
        if task not in model_specs:
            abort(404)
        result = None
        error = None
        try:
            result = predict_task(task, request.form, frame, models, preprocess, options)
        except ValueError as exception:
            error = str(exception)
        except Exception:
            app.logger.exception("Prediction failed for task %s", task)
            error = "Prediction failed. Check your inputs and ensure models are available."
        return render_template("index.html", tasks=TASKS, active_task=task,
                               options=options, result=result, error=error,
                               form_values=request.form)

    return app


def predict_task(task: str, form_values: Any, frame: pd.DataFrame,
                 models: dict[str, dict[str, Any]], preprocess: dict[str, Any],
                 options: dict[str, list[str]]) -> dict[str, Any]:
    model = models[task]["model"]
    artifact = models[task]["artifact"]

    if task in {"profitability", "profit"}:
        row = make_order_row(form_values, options)
        encoded = pd.get_dummies(row, columns=ORDER_CATEGORICALS, drop_first=True)
        feature_names = list(getattr(model, "feature_names_in_", []))
        if not feature_names and hasattr(model, "get_booster"):
            feature_names = model.get_booster().feature_names or []
        if not feature_names:
            raise ValueError("Model feature schema not found.")
        encoded = encoded.reindex(columns=feature_names, fill_value=0)
        if task == "profitability":
            probability = float(model.predict_proba(encoded)[0, 1])
            return {
                "kind": "classification",
                "title": "Order predicted profitable" if probability >= 0.5 else "Order at risk of loss",
                "value": f"{(1 - probability) * 100:.1f}%",
                "detail": "Loss probability",
                "tone": "good" if probability >= 0.5 else "risk",
            }
        predicted_profit = float(model.predict(encoded)[0])
        return {
            "kind": "value", "title": "Estimated profit per order",
            "value": f"${predicted_profit:,.2f}",
            "detail": "Random Forest · profit regression",
            "tone": "good" if predicted_profit >= 0 else "risk",
        }

    if task == "churn":
        row = pd.DataFrame([{
            "recency": form_number("recency", "Recency (days)", 0, 5000),
            "frequency": form_number("frequency", "Frequency", 1, 10000, True),
            "monetary": form_number("monetary", "Customer total sales", 0),
            "avg_discount": form_number("avg_discount", "Average discount", 0, 0.85),
            "n_products": form_number("n_products", "Unique products", 1, 10000, True),
            "segment": form_choice("segment", "segment", options["segments"]),
            "market": form_choice("market", "market", options["markets"]),
            "top_category": form_choice("top_category", "top category", options["categories"]),
        }])
        encoded = pd.get_dummies(row, columns=CHURN_CATEGORICALS, drop_first=True)
        encoded = encoded.reindex(columns=preprocess["churn_columns"], fill_value=0)
        scaled = preprocess["churn_scaler"].transform(encoded.to_numpy(dtype=float))
        probability = float(model.predict_proba(scaled)[0, 1])
        return {
            "kind": "classification",
            "title": "High churn risk" if probability >= 0.5 else "Low churn risk",
            "value": f"{probability * 100:.1f}%",
            "detail": "Churn probability",
            "tone": "risk" if probability >= 0.5 else "good",
        }

    if task == "rfm":
        rfm = pd.DataFrame([{
            "recency": form_number("recency", "Recency (days)", 0, 5000),
            "frequency": form_number("frequency", "Frequency", 1, 10000, True),
            "monetary": form_number("monetary", "Customer total sales", 0),
        }])
        scaled = preprocess["rfm_scaler"].transform(
            np.log1p(rfm[preprocess["rfm_columns"]]).to_numpy(dtype=float)
        )
        cluster = int(model.predict(scaled)[0])
        name = preprocess["rfm_segment_names"].get(cluster, "Customer segment")
        return {"kind": "value", "title": name, "value": f"Cluster {cluster + 1}",
                "detail": "RFM segment · K-Means k=4", "tone": "good"}

    if task == "anomaly":
        sales = form_number("sales", "Sales", 0)
        profit = form_number("profit", "Profit")
        row = pd.DataFrame([{
            "sales": sales,
            "profit": profit,
            "discount": form_number("discount", "Discount", 0, 0.85),
            "quantity": form_number("quantity", "Quantity", 1, 10000, True),
            "shipping_cost": form_number("shipping_cost", "Shipping cost", 0),
            "margin": profit / sales if sales else 0,
        }])
        transformed = row.apply(lambda values: np.sign(values) * np.log1p(np.abs(values)))
        scaled = preprocess["anomaly_scaler"].transform(transformed.to_numpy(dtype=float))
        prediction = int(model.predict(scaled)[0])
        score = float(-model.score_samples(scaled)[0])
        flagged = prediction == -1
        return {
            "kind": "value",
            "title": "Needs review" if flagged else "Not flagged as anomaly",
            "value": f"Score {score:.3f}",
            "detail": "Isolation Forest · higher score means more unusual",
            "tone": "risk" if flagged else "good",
        }

    if task == "forecast":
        horizon = form_number("horizon", "Horizon (months)", 1, 12, True)
        forecast = model.get_forecast(steps=horizon)
        confidence = forecast.conf_int()
        rows = []
        forecast_points = []
        for date, value in forecast.predicted_mean.items():
            val = float(value)
            low = float(confidence.loc[date].iloc[0])
            up = float(confidence.loc[date].iloc[1])
            rows.append({
                "date": date.strftime("%b %Y"),
                "sales": f"${val:,.0f}",
                "lower": f"${low:,.0f}",
                "upper": f"${up:,.0f}",
            })
            forecast_points.append({
                "date": date.strftime("%b %y"),
                "sales": round(val, 2),
                "lower": round(low, 2),
                "upper": round(up, 2),
            })

        history_points = []
        try:
            first_fc_date = forecast.predicted_mean.index.min()
            monthly_hist = frame.set_index("order_date").resample("ME")["sales"].sum()
            hist_prior = monthly_hist.loc[:first_fc_date].iloc[:-1].tail(4)
            for dt, val in hist_prior.items():
                history_points.append({
                    "date": dt.strftime("%b %y"),
                    "sales": round(float(val), 2),
                })
        except Exception:
            history_points = []

        total = float(forecast.predicted_mean.sum())
        return {
            "kind": "forecast", "title": f"{horizon}-month forecast",
            "value": f"${total:,.0f}",
            "detail": "Total forecasted sales · 95% confidence interval",
            "rows": rows,
            "forecast_points": forecast_points,
            "history_points": history_points,
            "tone": "good",
        }

    raise ValueError("Unknown model task.")


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)