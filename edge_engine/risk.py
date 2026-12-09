"""Explainable spatiotemporal risk primitives.

All coordinates and velocities are expected in calibrated ground-plane metres and
metres/second. Do not feed raw image pixels into these functions and label the
result as physical distance or time-to-collision.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from typing import Sequence


@dataclass(frozen=True)
class MotionState:
    """2-D position and velocity on a calibrated ground plane."""
    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float
    track_id: str = ""

    def __post_init__(self) -> None:
        values = (self.x_m, self.y_m, self.vx_mps, self.vy_mps)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            raise TypeError("Motion values must be numeric")
        if not all(isfinite(float(v)) for v in values):
            raise ValueError("Motion values must be finite")


@dataclass(frozen=True)
class SafetyEnvelopeResult:
    """Predicted first entry into a circular interaction envelope."""
    currently_inside: bool
    distance_m: float
    time_to_envelope_s: float | None
    closest_approach_time_s: float | None
    closest_approach_distance_m: float
    closing_speed_mps: float


def time_to_safety_envelope(
    subject: MotionState,
    equipment: MotionState,
    envelope_radius_m: float,
    horizon_s: float = 10.0,
) -> SafetyEnvelopeResult:
    """Return time until relative motion first enters a safety envelope.

    This solves |r + v*t| = radius for relative position r and velocity v.
    `None` means there is no future entry inside the requested prediction horizon.
    It is a kinematic estimate, not an accident probability or guarantee.
    """
    if not isfinite(float(envelope_radius_m)) or envelope_radius_m <= 0:
        raise ValueError("envelope_radius_m must be finite and > 0")
    if not isfinite(float(horizon_s)) or horizon_s <= 0:
        raise ValueError("horizon_s must be finite and > 0")

    rx = subject.x_m - equipment.x_m
    ry = subject.y_m - equipment.y_m
    vx = subject.vx_mps - equipment.vx_mps
    vy = subject.vy_mps - equipment.vy_mps

    distance = hypot(rx, ry)
    closing_speed = 0.0 if distance == 0 else -(rx * vx + ry * vy) / distance
    currently_inside = distance <= envelope_radius_m

    a = vx * vx + vy * vy
    b = 2.0 * (rx * vx + ry * vy)
    c = rx * rx + ry * ry - envelope_radius_m * envelope_radius_m

    closest_t = None
    closest_d = distance
    if a > 1e-12:
        raw_t = -(rx * vx + ry * vy) / a
        if raw_t >= 0:
            closest_t = min(raw_t, horizon_s)
            closest_d = hypot(rx + vx * closest_t, ry + vy * closest_t)

    entry_t = 0.0 if currently_inside else None
    discriminant = b * b - 4.0 * a * c
    if not currently_inside and a > 1e-12 and discriminant >= 0:
        root = sqrt(discriminant)
        candidates = sorted(t for t in ((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)) if t >= 0)
        if candidates and candidates[0] <= horizon_s:
            entry_t = candidates[0]

    return SafetyEnvelopeResult(
        currently_inside=currently_inside,
        distance_m=distance,
        time_to_envelope_s=entry_t,
        closest_approach_time_s=closest_t,
        closest_approach_distance_m=closest_d,
        closing_speed_mps=max(0.0, closing_speed),
    )


def score_interaction(
    *,
    proximity: float,
    closing_velocity: float,
    zone_context: float,
    persistence: float,
    visual_confidence: float,
) -> dict[str, float | str]:
    """Create a weighted, explainable review score in [0, 100].

    Inputs are normalised factor strengths in [0, 1]. The output is a triage
    heuristic, explicitly not a calibrated probability of harm.
    """
    factors = {
        "proximity": proximity,
        "closing_velocity": closing_velocity,
        "zone_context": zone_context,
        "persistence": persistence,
        "visual_confidence": visual_confidence,
    }
    for name, value in factors.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a finite number within [0, 1]")

    weights = {
        "proximity": 0.28,
        "closing_velocity": 0.24,
        "zone_context": 0.18,
        "persistence": 0.14,
        "visual_confidence": 0.16,
    }
    components = {name: round(factors[name] * weight * 100, 2) for name, weight in weights.items()}
    score = round(sum(components.values()))
    band = "critical" if score >= 85 else "high" if score >= 70 else "medium" if score >= 45 else "low"
    return {"score": float(score), "band": band, "components": components, "interpretation": "review_priority_not_probability"}


def point_in_polygon(point: tuple[float, float], polygon: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test; boundary behaviour is inclusive-ish."""
    if len(polygon) < 3:
        raise ValueError("polygon must contain at least three vertices")
    if len(point) != 2 or any(len(vertex) != 2 for vertex in polygon):
        raise ValueError("point and polygon vertices must be 2-D coordinates")
    coordinates = (point[0], point[1], *(coordinate for vertex in polygon for coordinate in vertex))
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(float(value)) for value in coordinates):
        raise ValueError("point and polygon coordinates must be finite numbers")
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        # Treat a point on a segment as inside within a small numerical tolerance.
        cross = (x - xi) * (yj - yi) - (y - yi) * (xj - xi)
        if abs(cross) < 1e-9 and min(xi, xj) - 1e-9 <= x <= max(xi, xj) + 1e-9 and min(yi, yj) - 1e-9 <= y <= max(yi, yj) + 1e-9:
            return True
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-15) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


class EventDebouncer:
    """Require sustained rule activation before emitting an event.

    `update` accepts monotonic timestamps in seconds and returns True once when
    an inactive->active transition crosses `confirmation_s`. Reset after a
    condition clears for `clear_s` to allow a later independent event.
    """
    def __init__(self, confirmation_s: float = 1.5, clear_s: float = 1.0) -> None:
        if not isfinite(float(confirmation_s)) or not isfinite(float(clear_s)) or confirmation_s <= 0 or clear_s < 0:
            raise ValueError("confirmation_s must be finite and > 0; clear_s must be finite and >= 0")
        self.confirmation_s = confirmation_s
        self.clear_s = clear_s
        self._active_since: float | None = None
        self._clear_since: float | None = None
        self._emitted = False
        self._last_timestamp: float | None = None

    def update(self, condition: bool, timestamp_s: float) -> bool:
        if not isfinite(float(timestamp_s)):
            raise ValueError("timestamp_s must be finite")
        if self._last_timestamp is not None and timestamp_s < self._last_timestamp:
            raise ValueError("timestamp_s must be monotonic")
        self._last_timestamp = timestamp_s
        if condition:
            self._clear_since = None
            if self._active_since is None:
                self._active_since = timestamp_s
            if not self._emitted and timestamp_s - self._active_since >= self.confirmation_s:
                self._emitted = True
                return True
            return False

        self._active_since = None
        if self._emitted:
            if self._clear_since is None:
                self._clear_since = timestamp_s
            if timestamp_s - self._clear_since >= self.clear_s:
                self._emitted = False
                self._clear_since = None
        else:
            self._clear_since = None
        return False


class ZoneDwellTracker:
    """Track how long each object remains inside a configured polygon."""
    def __init__(self, polygon: Sequence[tuple[float, float]], dwell_threshold_s: float) -> None:
        if not isfinite(float(dwell_threshold_s)) or dwell_threshold_s <= 0:
            raise ValueError("dwell_threshold_s must be finite and > 0")
        if len(polygon) < 3:
            raise ValueError("polygon must contain at least three vertices")
        self.polygon = tuple(polygon)
        self.dwell_threshold_s = dwell_threshold_s
        self._entered_at: dict[str, float] = {}
        self._emitted: set[str] = set()
        self._last_timestamp: dict[str, float] = {}

    def update(self, track_id: str, point_m: tuple[float, float], timestamp_s: float) -> bool:
        if not track_id:
            raise ValueError("track_id must be non-empty")
        if not isfinite(float(timestamp_s)):
            raise ValueError("timestamp_s must be finite")
        last_timestamp = self._last_timestamp.get(track_id)
        if last_timestamp is not None and timestamp_s < last_timestamp:
            raise ValueError("timestamp_s must be monotonic for each track")
        self._last_timestamp[track_id] = timestamp_s
        inside = point_in_polygon(point_m, self.polygon)
        if not inside:
            self._entered_at.pop(track_id, None)
            self._emitted.discard(track_id)
            return False
        if track_id not in self._entered_at:
            self._entered_at[track_id] = timestamp_s
            return False
        dwell = timestamp_s - self._entered_at[track_id]
        if dwell >= self.dwell_threshold_s and track_id not in self._emitted:
            self._emitted.add(track_id)
            return True
        return False
