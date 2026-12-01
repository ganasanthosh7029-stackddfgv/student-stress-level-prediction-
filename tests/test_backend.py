"""Backend API and ML inference unit & validation tests for Smart Study."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app import (
    ROOT_DIR as APP_ROOT,
    StressInput,
    WhatIfRequest,
    app,
    favicon,
    health,
    model_info,
    predict,
    whatif,
)


class SmartStudyBackendTests(unittest.TestCase):
    def test_health_and_model_info(self) -> None:
        h_data = health()
        self.assertEqual(h_data["status"], "ok")
        self.assertEqual(h_data["model"], "LogisticRegression")
        self.assertEqual(len(h_data["features"]), 9)
        self.assertTrue(h_data["stateless"])

        i_data = model_info()
        self.assertEqual(i_data["n_samples"], 2400)
        self.assertEqual(len(i_data["model_comparison"]), 3)

    def test_predict_presets(self) -> None:
        balanced = StressInput(
            study_hours=5.0,
            exam_load=2,
            career_pressure=2,
            sleep_hours=7.5,
            sleep_quality=3,
            physical_symptoms=0,
            social_support=3,
            living_noise=1,
            leisure_balance=3,
        )
        res = predict(balanced)
        self.assertEqual(res.tier, "Low")
        self.assertEqual(res.source, "fastapi-sklearn")
        self.assertAlmostEqual(sum(res.probabilities.values()), 1.0, places=4)
        self.assertEqual(len(res.impacts), 9)
        self.assertEqual(len(res.actions), 3)

        exam_week = StressInput(
            study_hours=9.5,
            exam_load=4,
            career_pressure=3,
            sleep_hours=5.0,
            sleep_quality=2,
            physical_symptoms=2,
            social_support=2,
            living_noise=2,
            leisure_balance=1,
        )
        res_exam = predict(exam_week)
        self.assertEqual(res_exam.tier, "High")

    def test_whatif_endpoint(self) -> None:
        exam_week = StressInput(
            study_hours=9.5,
            exam_load=4,
            career_pressure=3,
            sleep_hours=5.0,
            sleep_quality=2,
            physical_symptoms=2,
            social_support=2,
            living_noise=2,
            leisure_balance=1,
        )
        more_sleep = exam_week.model_copy(update={"sleep_hours": 6.5})
        res = whatif(WhatIfRequest(baseline=exam_week, modified=more_sleep))
        self.assertLess(res.high_prob_delta, 0.0)
        self.assertEqual(res.baseline.tier, "High")

    def test_validation_rejects_out_of_range(self) -> None:
        with self.assertRaises(ValidationError):
            StressInput(
                study_hours=24.0,  # max is 14.0
                exam_load=2,
                career_pressure=2,
                sleep_hours=7.0,
                sleep_quality=3,
                physical_symptoms=0,
                social_support=3,
                living_noise=1,
                leisure_balance=3,
            )

    def test_routes_and_static_assets_exist(self) -> None:
        route_paths = {getattr(r, "path", None) for r in app.routes}
        for expected in ("/api/health", "/api/model-info", "/api/predict", "/api/whatif", "/favicon.ico"):
            self.assertIn(expected, route_paths)
        self.assertEqual(favicon().status_code, 204)
        self.assertTrue((APP_ROOT / "index.html").is_file())
        self.assertIn("Smart Study", (APP_ROOT / "index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
