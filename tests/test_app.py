import unittest

from app import app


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
        self.assertIn(b"Sub-category profit", response.data)
        self.assertIn(b"Six task benchmarks", response.data)
        self.assertIn(b"RFM cluster contribution", response.data)
        self.assertIn(b"Churn rate by market", response.data)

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
                expected_heading = b"TOTAL SALES TERPROYEKSI" if task == "forecast" else b"HASIL"
                self.assertIn(expected_heading, response.data)
                self.assertNotIn(b"Prediksi gagal", response.data)
                self.assertNotIn(b"Input belum valid", response.data)

    def test_invalid_rfm_input_is_rejected(self):
        response = self.client.post(
            "/predict/rfm",
            data={"recency": "-1", "frequency": "3", "monetary": "1000"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Recency (hari) minimal 0", response.data)


if __name__ == "__main__":
    unittest.main()