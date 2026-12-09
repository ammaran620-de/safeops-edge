"""Local SafeOps Edge demo API and static server (Python standard library only).

Start with: python server.py
Open: http://127.0.0.1:8765
The API persists demo workspace state in data/safeops_demo.sqlite3.
This is a local prototype service, not a production multi-user deployment.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime
from math import isfinite
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

from edge_engine import MotionState, point_in_polygon, score_interaction, time_to_safety_envelope

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "safeops_demo.sqlite3"
SEED_PATH = ROOT / "data" / "initial-state.json"
MAX_BODY = 2 * 1024 * 1024


def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialise() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS workspace_state (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        row = conn.execute("SELECT payload FROM workspace_state WHERE id=1").fetchone()
        if row is None:
            payload = json.loads(SEED_PATH.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO workspace_state (id, payload) VALUES (1, ?)", (json.dumps(payload),))


def read_state() -> dict:
    with db() as conn:
        row = conn.execute("SELECT payload FROM workspace_state WHERE id=1").fetchone()
    if row is None:
        return json.loads(SEED_PATH.read_text(encoding="utf-8"))
    return json.loads(row["payload"])


def write_state(payload: dict) -> None:
    required = {"events", "cameras", "audit", "thresholds"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("State payload must include events, cameras, audit and thresholds")
    if not isinstance(payload["events"], list) or not isinstance(payload["cameras"], list):
        raise ValueError("events and cameras must be arrays")
    if not isinstance(payload["audit"], list) or not isinstance(payload["thresholds"], dict):
        raise ValueError("audit must be an array and thresholds must be an object")
    if len(payload["events"]) > 10_000 or len(payload["cameras"]) > 1_000 or len(payload["audit"]) > 50_000:
        raise ValueError("State collection exceeds the local demo limit")
    if any(not isinstance(item, dict) for key in ("events", "cameras", "audit") for item in payload[key]):
        raise ValueError("State collections may contain objects only")

    event_fields = {"id", "created_at", "title", "type", "severity", "score", "camera", "zone", "status", "owner", "track_ids", "confidence", "description"}
    allowed_severities = {"Critical", "High", "Medium", "Low"}
    allowed_statuses = {"Open", "Investigating", "Acknowledged", "Resolved", "Dismissed"}
    for event in payload["events"]:
        if not event_fields.issubset(event):
            raise ValueError("Each event must satisfy the incident event contract")
        if not isinstance(event["id"], str) or not re.fullmatch(r"SO-[A-Z0-9]{5}", event["id"]):
            raise ValueError("Event IDs must use the SO-XXXXX format")
        if event["severity"] not in allowed_severities or event["status"] not in allowed_statuses:
            raise ValueError("Event severity or status is not supported")
        if isinstance(event["score"], bool) or not isinstance(event["score"], int) or not 0 <= event["score"] <= 100:
            raise ValueError("Event score must be an integer between 0 and 100")
        if isinstance(event["confidence"], bool) or not isinstance(event["confidence"], (int, float)) or not isfinite(float(event["confidence"])) or not 0 <= event["confidence"] <= 1:
            raise ValueError("Event confidence must be a finite number between 0 and 1")
        if not isinstance(event["track_ids"], list) or any(not isinstance(track, str) for track in event["track_ids"]):
            raise ValueError("Event track_ids must be an array of strings")
        try:
            datetime.fromisoformat(str(event["created_at"]).replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("Event created_at must be an ISO 8601 timestamp") from exc

    for camera in payload["cameras"]:
        if not {"id", "name", "zone"}.issubset(camera) or any(not isinstance(camera[key], str) or not camera[key].strip() for key in ("id", "name", "zone")):
            raise ValueError("Each camera must include non-empty id, name and zone strings")

    threshold_ranges = {"ttc": (0.1, 30.0), "proximity": (0.1, 50.0), "dwell": (0.1, 120.0), "confidence": (0.0, 1.0), "confirmation": (0.1, 30.0)}
    for key, (minimum, maximum) in threshold_ranges.items():
        value = payload["thresholds"].get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)) or not minimum <= value <= maximum:
            raise ValueError(f"Threshold {key} must be a finite number between {minimum} and {maximum}")

    try:
        serialised = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("State payload must contain finite JSON values only") from exc
    with db() as conn:
        conn.execute(
            "INSERT INTO workspace_state (id, payload, updated_at) VALUES (1, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, updated_at=CURRENT_TIMESTAMP",
            (serialised,),
        )


class Handler(SimpleHTTPRequestHandler):
    server_version = "SafeOpsEdgeDemo/0.9"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _json(self, status: int, data: dict) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            raise OverflowError("Request body missing or exceeds the 2 MiB limit")
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid numeric constant: {value}")))
        if not isinstance(payload, dict):
            raise ValueError("JSON request body must be an object")
        return payload

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._json(200, {"status": "ok", "service": "safeops-edge-demo-api", "mode": "local-demo", "database": "sqlite", "inference": "not-connected"})
        if path == "/api/state":
            return self._json(200, read_state())
        if path == "/api/events":
            return self._json(200, {"items": read_state()["events"]})
        if path == "/api/cameras":
            return self._json(200, {"items": read_state()["cameras"]})
        return super().do_GET()

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        if path not in {"/api/risk/evaluate", "/api/zones/contains"}:
            return self._json(404, {"error": "not_found"})
        try:
            payload = self._read_json_body()
            if path == "/api/risk/evaluate":
                subject_data = payload.get("subject")
                equipment_data = payload.get("equipment")
                factors = payload.get("risk_factors")
                if not isinstance(subject_data, dict) or not isinstance(equipment_data, dict) or not isinstance(factors, dict):
                    raise ValueError("subject, equipment and risk_factors objects are required")
                subject = MotionState(**{key: subject_data[key] for key in ("x_m", "y_m", "vx_mps", "vy_mps")}, track_id=str(subject_data.get("track_id", "")))
                equipment = MotionState(**{key: equipment_data[key] for key in ("x_m", "y_m", "vx_mps", "vy_mps")}, track_id=str(equipment_data.get("track_id", "")))
                envelope = time_to_safety_envelope(
                    subject,
                    equipment,
                    payload.get("envelope_radius_m", 2.0),
                    payload.get("horizon_s", 10.0),
                )
                score = score_interaction(
                    proximity=factors["proximity"],
                    closing_velocity=factors["closing_velocity"],
                    zone_context=factors["zone_context"],
                    persistence=factors["persistence"],
                    visual_confidence=factors["visual_confidence"],
                )
                return self._json(200, {
                    "mode": "rule-engine-evaluation",
                    "tracks": {"subject": subject.track_id, "equipment": equipment.track_id},
                    "safety_envelope": {
                        "currently_inside": envelope.currently_inside,
                        "distance_m": round(envelope.distance_m, 3),
                        "time_to_envelope_s": None if envelope.time_to_envelope_s is None else round(envelope.time_to_envelope_s, 3),
                        "closest_approach_time_s": None if envelope.closest_approach_time_s is None else round(envelope.closest_approach_time_s, 3),
                        "closest_approach_distance_m": round(envelope.closest_approach_distance_m, 3),
                        "closing_speed_mps": round(envelope.closing_speed_mps, 3),
                    },
                    "review_priority": score,
                    "interpretation": "Kinematic estimate and triage heuristic only; not a collision prediction or probability of harm.",
                })
            if path == "/api/zones/contains":
                point = payload.get("point")
                polygon = payload.get("polygon")
                if not isinstance(point, list) or not isinstance(polygon, list):
                    raise ValueError("point and polygon arrays are required")
                return self._json(200, {"inside": point_in_polygon(tuple(point), [tuple(vertex) for vertex in polygon])})
            return self._json(404, {"error": "not_found"})
        except OverflowError as exc:
            return self._json(413, {"error": "invalid_body_size", "detail": str(exc)[:180]})
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            return self._json(400, {"error": "invalid_payload", "detail": str(exc)[:180]})
        except Exception as exc:
            return self._json(500, {"error": "evaluation_error", "detail": str(exc)[:180]})

    def do_PUT(self):  # noqa: N802
        if urlparse(self.path).path != "/api/state":
            return self._json(404, {"error": "not_found"})
        try:
            payload = self._read_json_body()
            write_state(payload)
            return self._json(200, {"status": "saved", "mode": "local-demo", "updated": True})
        except OverflowError as exc:
            return self._json(413, {"error": "invalid_body_size", "detail": str(exc)[:180]})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            return self._json(400, {"error": "invalid_payload", "detail": str(exc)[:180]})
        except Exception as exc:  # Keep local demo server error surface explicit.
            return self._json(500, {"error": "storage_error", "detail": str(exc)[:180]})

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")


def main() -> None:
    initialise()
    port = int(os.environ.get("PORT", "8765"))
    host = os.environ.get("HOST", "127.0.0.1")
    server = ThreadingHTTPServer((host, port), Handler)
    print("SafeOps Edge local demo server")
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    print(f"UI:  http://{display_host}:{port}")
    print(f"API: http://{display_host}:{port}/api/health")
    print("Mode: local demo · SQLite persistence · no live model or RTSP ingest")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SafeOps Edge demo server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
