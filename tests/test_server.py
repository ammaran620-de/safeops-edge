"""HTTP and persistence tests for the local demo API."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

import server as app_server


class LocalApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp_dir.name)
        cls.seed_file = cls.root / "initial-state.json"
        cls.seed_file.write_text(json.dumps({
            "events": [],
            "cameras": [{"id": "CAM-01", "name": "Test Camera", "zone": "Test Zone"}],
            "audit": [],
            "thresholds": {"ttc": 2.5, "proximity": 4.0, "dwell": 1.2, "confidence": 0.65, "confirmation": 1.5},
        }), encoding="utf-8")
        cls.db_file = cls.root / "state.sqlite3"
        cls.db_patch = patch.multiple(app_server, DB_PATH=cls.db_file, SEED_PATH=cls.seed_file, ROOT=cls.root)
        cls.db_patch.start()
        app_server.initialise()
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), app_server.Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.httpd.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2)
        cls.db_patch.stop()
        cls.temp_dir.cleanup()

    def request_json(self, path: str, method: str = "GET", payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=3) as response:
            return response.status, json.loads(response.read().decode("utf-8"))

    def test_health_reports_demo_without_inference(self):
        status, result = self.request_json("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(result["mode"], "local-demo")
        self.assertEqual(result["inference"], "not-connected")

    def test_seed_state_is_readable_and_persisted(self):
        status, result = self.request_json("/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(result["cameras"][0]["id"], "CAM-01")
        updated = {**result, "audit": [{"action": "test"}]}
        status, saved = self.request_json("/api/state", "PUT", updated)
        self.assertEqual(status, 200)
        self.assertEqual(saved["status"], "saved")
        _, reloaded = self.request_json("/api/state")
        self.assertEqual(reloaded["audit"][0]["action"], "test")

    def test_invalid_state_shape_is_rejected(self):
        request = Request(
            self.base_url + "/api/state",
            data=b'{"events": [], "cameras": [], "audit": [], "thresholds": []}',
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(request, timeout=3)
        self.assertEqual(ctx.exception.code, 400)


    def test_state_validation_rejects_invalid_thresholds(self):
        _, state = self.request_json("/api/state")
        invalid = {**state, "thresholds": {**state["thresholds"], "ttc": float("inf")}}
        with self.assertRaises(ValueError):
            app_server.write_state(invalid)

    def test_non_finite_json_number_is_rejected(self):
        request = Request(
            self.base_url + "/api/state",
            data=b'{"events": [], "cameras": [], "audit": [], "thresholds": {}, "value": NaN}',
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(request, timeout=3)
        self.assertEqual(ctx.exception.code, 400)


    def test_risk_evaluation_endpoint_uses_real_rule_engine(self):
        payload = {
            "subject": {"x_m": 0, "y_m": 0, "vx_mps": 0, "vy_mps": 0, "track_id": "P1"},
            "equipment": {"x_m": 10, "y_m": 0, "vx_mps": -2, "vy_mps": 0, "track_id": "F1"},
            "envelope_radius_m": 2,
            "horizon_s": 10,
            "risk_factors": {"proximity": 0.9, "closing_velocity": 0.8, "zone_context": 0.7, "persistence": 0.8, "visual_confidence": 0.95},
        }
        status, result = self.request_json("/api/risk/evaluate", "POST", payload)
        self.assertEqual(status, 200)
        self.assertEqual(result["mode"], "rule-engine-evaluation")
        self.assertAlmostEqual(result["safety_envelope"]["time_to_envelope_s"], 4.0)
        self.assertEqual(result["review_priority"]["interpretation"], "review_priority_not_probability")

    def test_zone_contains_endpoint(self):
        payload = {"point": [5, 5], "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]}
        status, result = self.request_json("/api/zones/contains", "POST", payload)
        self.assertEqual(status, 200)
        self.assertTrue(result["inside"])

    def test_risk_endpoint_rejects_missing_track_fields(self):
        payload = {"subject": {}, "equipment": {}, "risk_factors": {}}
        request = Request(
            self.base_url + "/api/risk/evaluate",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(request, timeout=3)
        self.assertEqual(ctx.exception.code, 400)

    def test_unknown_api_resource_returns_404(self):
        request = Request(self.base_url + "/api/missing", method="PUT")
        with self.assertRaises(HTTPError) as ctx:
            urlopen(request, timeout=3)
        self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
