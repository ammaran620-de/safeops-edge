# Local API contract

The local service is a small standard-library HTTP API used to persist the demo workspace. It is not the inference API for a deployed Computer Vision pipeline.

Base URL: `http://127.0.0.1:8765`

## `GET /api/health`

Returns service mode and connected-runtime state.

```json
{
  "status": "ok",
  "service": "safeops-edge-demo-api",
  "mode": "local-demo",
  "database": "sqlite",
  "inference": "not-connected"
}
```

## `GET /api/state`

Returns the workspace document: `events`, `cameras`, `audit` and `thresholds`.

## `PUT /api/state`

Replaces the workspace document. The request must be JSON and include all four top-level fields. Collection values must be arrays of objects. Payload size is limited to 2 MiB. Invalid or non-finite JSON values are rejected. Collection limits are enforced to keep the local demo bounded.

A successful request returns:

```json
{"status":"saved","mode":"local-demo","updated":true}
```

## `POST /api/risk/evaluate`

Evaluates a pair of motion tracks using a constant-velocity safety-envelope solver and an explainable review score. Both tracks must be expressed in calibrated ground-plane metres and metres/second.

Required fields: `subject`, `equipment`, and `risk_factors`. Each track requires `x_m`, `y_m`, `vx_mps`, and `vy_mps`; `track_id` is optional. `envelope_radius_m` and `horizon_s` are optional and default to 2 m and 10 s. The risk factor object requires `proximity`, `closing_velocity`, `zone_context`, `persistence`, and `visual_confidence`, each normalised to `[0, 1]`.

The result includes the current separation, time to the configured envelope, closest approach, closing speed and the weighted review score. The score is a triage heuristic, not an injury probability.

## `POST /api/zones/contains`

Checks whether a 2-D point lies inside or on the boundary of a polygon.

```json
{"point": [5, 5], "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]}
```

Coordinates must be finite numbers. The endpoint does not perform camera calibration or convert pixel coordinates into metres.

## `GET /api/events`

Returns the current incident fixtures as `{"items": [...]}`.

## `GET /api/cameras`

Returns camera metadata as `{"items": [...]}`.

## Error responses

| Status | Meaning |
|---|---|
| `400` | Invalid JSON or invalid state shape |
| `404` | Unknown API operation |
| `413` | Request body missing or larger than the configured limit |
| `500` | Local persistence failure |

The API intentionally has no public authentication surface. It must remain local or behind a suitable trusted boundary until a production security model is implemented.
