import unittest

from app import app, build_dashboard_data


class PredictionRoutesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()

    def test_dashboard_renders(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Sales & profit overview", response.data)
        self.assertIn(b"$12.64M", response.data)
        self.assertIn(b"$1.47M", response.data)
        self.assertIn(b"Discount vs average line profit", response.data)
        self.assertIn(b"Shipping signals", response.data)
        self.assertIn(b"Five weakest subcategories", response.data)
        self.assertIn(b"Six task benchmarks", response.data)
        self.assertIn(b"RFM cluster contribution", response.data)
        self.assertIn(b"Top 5 churn rates by market", response.data)
        self.assertEqual(response.data.count(b'class="churn-market-row"'), 5)

    def test_dashboard_year_filter_and_workbench_route(self):
        yearly_response = self.client.get("/?year=2014")
        workbench_response = self.client.get("/workbench")

        self.assertEqual(yearly_response.status_code, 200)
        self.assertIn(b"$4.30M", yearly_response.data)
        self.assertIn(b"2014", yearly_response.data)
        filtered_slice = self.client.get(
            "/?year=2014&market=US&category=Technology&segment=Consumer"
        )
        self.assertEqual(filtered_slice.status_code, 200)
        self.assertIn(b"US", filtered_slice.data)
        self.assertIn(b"Technology", filtered_slice.data)
        self.assertEqual(workbench_response.status_code, 200)
        self.assertIn(b"Model workbench", workbench_response.data)

    def test_dashboard_rankings_show_at_most_five_bars(self):
        frame = app.config["ANALYSIS_FRAME"]
        dashboard = build_dashboard_data(frame, None)

        self.assertEqual(len(dashboard["markets"]), 5)
        self.assertEqual(len(dashboard["subcategory_profit"]), 5)
        self.assertEqual(len(dashboard["discount_economics"]), 5)
        self.assertEqual(len(dashboard["categories"]), 3)
        self.assertEqual(len(dashboard["segments"]), 3)
        self.assertEqual(len(dashboard["shipping_modes"]), 4)
        self.assertEqual(dashboard["market_count"], 7)
        self.assertEqual(dashboard["subcategory_count"], 17)
        self.assertEqual(dashboard["discount_band_count"], 9)

    def test_all_six_model_routes_return_predictions(self):
        requests = {
            "profitability": {
                "n_items": "2", "n_products": "2", "total_qty": "4",
                "segment": "Consumer", "market": "US", "order_priority": "Medium",
                "ship_mode": "Standard Class", "top_category": "Office Supplies",
                "top_sub_cat": "Paper", "total_sales": "500", "total_shipping": "40",
                "avg_discount": "0.1", "max_discount": "0.1", "ship_days": "4",
                "avg_line_value": "250", "order_month": "6", "order_quarter": "2",
                "order_year": "2014",
            },
            "profit": {
                "n_items": "2", "n_products": "2", "total_qty": "4",
                "segment": "Consumer", "market": "US", "order_priority": "Medium",
                "ship_mode": "Standard Class", "top_category": "Office Supplies",
                "top_sub_cat": "Paper", "total_sales": "500", "total_shipping": "40",
                "avg_discount": "0.1", "max_discount": "0.1", "ship_days": "4",
                "avg_line_value": "250", "order_month": "6", "order_quarter": "2",
                "order_year": "2014",
            },
            "churn": {
                "recency": "120", "frequency": "5", "monetary": "2500",
                "avg_discount": "0.1", "n_products": "7", "segment": "Consumer",
                "market": "US", "top_category": "Office Supplies",
            },
            "rfm": {"recency": "60", "frequency": "6", "monetary": "3200"},
            "anomaly": {
                "sales": "800", "profit": "-50", "discount": "0.4",
                "quantity": "3", "shipping_cost": "30",
            },
            "forecast": {"horizon": "6"},
        }

        for task, data in requests.items():
            with self.subTest(task=task):
                response = self.client.post(f"/predict/{task}", data=data)
                self.assertEqual(response.status_code, 200)
                expected_heading = b"TOTAL PROJECTED SALES" if task == "forecast" else b"RESULT"
                self.assertIn(expected_heading, response.data)
                if task == "forecast":
                    self.assertIn(b"id=\"forecast-line-chart\"", response.data)
                    self.assertIn(b"id=\"forecast-chart-data\"", response.data)
                    self.assertIn(b"Forecast Sales Trajectory", response.data)
                self.assertNotIn(b"Prediction failed", response.data)
                self.assertNotIn(b"Invalid input", response.data)

    def test_invalid_rfm_input_is_rejected(self):
        response = self.client.post(
            "/predict/rfm",
            data={"recency": "-1", "frequency": "3", "monetary": "1000"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Recency (days) must be at least 0", response.data)

    def test_advanced_analytics_data_and_ui(self):
        frame = app.config["ANALYSIS_FRAME"]
        models = app.config["MODELS"]
        dashboard = build_dashboard_data(
            frame, None, full_frame=frame, forecast_model=models["forecast"]["model"]
        )

        # Check Pareto
        self.assertIn("pareto", dashboard)
        self.assertEqual(dashboard["pareto"]["customer_profit_20"], "80.8%")
        self.assertEqual(dashboard["pareto"]["customer_sales_20"], "50.5%")
        self.assertGreaterEqual(len(dashboard["pareto"]["lorenz_curve"]), 10)

        # Check Discount Deep Bleed
        self.assertIn("discount_deep", dashboard)
        self.assertEqual(dashboard["discount_deep"]["tipping_point"], "20% Discount")
        self.assertEqual(len(dashboard["discount_deep"]["spectrum"]), 9)
        self.assertIn("$", dashboard["discount_deep"]["total_bleed"])

        # Check Geo Champions and Drains
        self.assertIn("geo_matrix", dashboard)
        self.assertEqual(len(dashboard["geo_matrix"]["champions"]), 5)
        self.assertEqual(len(dashboard["geo_matrix"]["drains"]), 5)
        self.assertEqual(dashboard["geo_matrix"]["champions"][0]["country"], "United States")
        self.assertEqual(dashboard["geo_matrix"]["drains"][0]["country"], "Turkey")

        # Check Cohort Matrix
        self.assertEqual(len(dashboard["cohort_matrix"]), 4)
        self.assertIn("rate_2014", dashboard["cohort_matrix"][0])

        # Check Priority Matrix
        self.assertEqual(len(dashboard["priority_matrix"]), 4)
        self.assertEqual(dashboard["priority_matrix"][0]["priority"], "Critical")

        # Check Forecast Series
        self.assertEqual(len(dashboard["forecast_series"]), 6)

        # Check UI Rendering
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"ADVANCED ANALYTICS COCKPIT", response.data)
        self.assertIn(b"Customer & Product Concentration Dynamics", response.data)
        self.assertIn(b"Lorenz Concentration Curve", response.data)
        self.assertIn(b"Discount Sensitivity & Margin Bleed Frontier", response.data)
        self.assertIn(b"Top 5 Profit Champions", response.data)
        self.assertIn(b"Top 5 Profit Drains", response.data)
        self.assertIn(b"Annual Cohort Survival Dynamics", response.data)
        self.assertIn(b"Order Priority Logistics Efficiency", response.data)
        self.assertIn(b"Executive Actionable Directives", response.data)
        self.assertIn(b"id=\"lorenz-chart\"", response.data)
        self.assertIn(b"id=\"lorenz-data\"", response.data)
        self.assertIn(b"id=\"forecast-data\"", response.data)


if __name__ == "__main__":
    unittest.main()