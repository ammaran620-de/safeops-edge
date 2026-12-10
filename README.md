# SafeOps Edge

**Proactive workplace safety and near-miss intelligence for existing CCTV infrastructure**  
Engineering demonstration by **Ammara Noor**

SafeOps Edge is an operator-facing product prototype for industrial safety teams. It explores how existing camera infrastructure can be extended from object-level alerts into reviewable safety events using spatial context, motion relationships, temporal confirmation and an auditable human review workflow.

The project is built around one practical operating principle: a safety signal is only useful when an operator can understand where it came from, inspect the supporting evidence, decide what to do next and record that decision.

> **Demonstration boundary:** This release includes a complete interactive product walkthrough, a local SQLite-backed workspace API and a tested spatiotemporal rule-engine service. The camera scenes and seeded incident records are deterministic demo fixtures. No live RTSP stream, trained detector, multi-object tracking model, action-recognition model or Jetson runtime is connected in this release. Runtime performance is intentionally reported as *not measured* rather than estimated.

## Version 3 — measured original CCTV benchmark

V3 adds a measured eight-class baseline trained on the original 691-clip industrial CCTV dataset. It downloaded and hashed the original source videos, preserved the published 566-train / 125-test split, trained MobileNetV3-Small and evaluated all 125 held-out test clips.

**Measured held-out accuracy: 59.20% · balanced accuracy: 68.07% · macro F1: 61.67% · unsafe recall: 87.50%.** This is a first CPU baseline, not a production-ready safety detector. It missed 8 unsafe clips and incorrectly flagged 26 safe clips. Authorized Intervention recall was only 6.67%, so more training and validation are required.

**[Open the V3 benchmark review dashboard](https://ammaran620-de.github.io/safeops-edge/v3/)**

- [V3 evidence and class-level results](v3/README.md)
- [Successful real-data training and held-out evaluation](https://github.com/ammaran620-de/safeops-edge/actions/runs/48505926615)
- [Metrics and per-clip predictions](v3/benchmark/latest/)
- [Trained checkpoint](v3/benchmark/latest/best_model.pt)
- [Original dataset](https://data.mendeley.com/datasets/xjmtb22pff/1)

The public V3 dashboard is a read-only evidence report. The FastAPI operator application and local persistent database are provided as a separate source bundle; the GitHub Pages site does not host the API, MariaDB or original video streams.

## Version 2 — real CCTV dataset benchmark

V2 is now documented under [v2/README.md](v2/README.md). It adds a real industrial CCTV video-classification experiment, MariaDB-backed evaluation records, a FastAPI review API and an evidence dashboard.

**Dataset:** 691 clips from one production facility, with the published 566-train / 125-test split. The V2 source package is designed to download the original dataset from its public provider; raw video is not committed here. **No model accuracy is claimed until the full held-out test run has been completed.**

See [dataset provenance](v2/DATASET_CARD.md), [experiment protocol](v2/EXPERIMENT_PROTOCOL.md), [V1 engineering audit](v2/V1_AUDIT.md), and [source bundle checksum](v2/SOURCE_BUNDLE_CHECKSUM.txt).

## Product areas

| Workspace | Capability |
|---|---|
| Command center | Facility overview, event workload and camera fleet snapshot |
| Live operations | Multi-camera wall, synthetic track overlays and controlled event scenarios |
| Incident center | Search, filter, assign, investigate, acknowledge, resolve and dismiss events |
| Risk intelligence | Spatial zones, threshold configuration and explainable risk components |
| Camera fleet | Source registry, metadata maintenance and safe configuration preview |
| Analytics & reports | Event trends, operational summaries and CSV exports |
| Models & runtime | Reference inference graph, benchmark requirements and deployment gates |
| Audit trail | Operator activity history and exportable local audit records |
| System settings | Site profile, review workflow and privacy/evidence settings |

## Engineering components

- **Safety-envelope solver:** estimates the first time two constant-velocity tracks enter a configured interaction envelope. Inputs must be calibrated ground-plane metres and metres/second.
- **Explainable review score:** combines proximity, closing velocity, zone context, persistence and visual-confidence factors into a bounded triage score. It is not a probability of injury.
- **Temporal event debouncer:** requires sustained rule activation, emits once per episode and resets after a configurable clear interval.
- **Zone dwell tracker:** maintains per-track entry time and emits a single dwell event until the track exits the polygon.
- **Local API:** persists the operator workspace and exposes rule-engine evaluation and point-in-zone checks.
- **Quality checks:** unit tests cover risk calculations, temporal behaviour, geometry, API validation and SQLite persistence.

## Architecture

```text
Existing CCTV / RTSP
        │
        ▼
GStreamer / NVIDIA DeepStream                 [planned integration]
        │
        ▼
Object detection ── multi-object tracking     [planned integration]
        │
        ├── calibrated ground-plane positions
        └── temporal action cues
                     │
                     ▼
        Spatiotemporal rule engine              [implemented primitives]
        ├── safety-envelope intersection
        ├── zone entry and dwell
        ├── persistence / debouncing
        └── explainable review score
                     │
                     ▼
        Event correlation and evidence service [product workflow demonstrated]
                     │
                     ▼
        Operator workspace                     [interactive prototype]
```

## Run locally

Requirements: Python 3.11 or newer. No third-party Python packages are required.

```bash
python server.py
```

Open `http://127.0.0.1:8765`. Operator changes are stored in `data/safeops_demo.sqlite3`.

To run only the static interface:

```bash
python -m http.server 8080
```

Open `http://127.0.0.1:8080`. This uses browser `localStorage` and does not provide the Python API.

## Publish the browser preview

A GitHub Actions workflow is included at `.github/workflows/deploy-pages.yml`. After pushing to `main`, enable **Settings → Pages → Build and deployment → GitHub Actions**. The workflow publishes only the browser files; the Python API and SQLite service remain local. For the exact repository setup steps, see [DEPLOY_TO_AMMARA_GITHUB.md](DEPLOY_TO_AMMARA_GITHUB.md).

## Run with Docker

```bash
docker compose up --build
```

Open `http://127.0.0.1:8765`. SQLite data is stored in the `safeops-data` named volume.

The local API has no authentication, tenant isolation or production-grade audit guarantees. Keep it on localhost or behind a trusted boundary; do not expose it directly to the public internet.

## Run tests

```bash
python -m unittest discover -s tests -v
python -m py_compile server.py edge_engine/risk.py
node --check app.js
```

A GitHub Actions workflow runs the same test and syntax checks on pushes and pull requests.

## Rule-engine API

### Evaluate an interaction

`POST /api/risk/evaluate`

```json
{
  "subject": {"x_m": 0, "y_m": 0, "vx_mps": 0, "vy_mps": 0, "track_id": "P-042"},
  "equipment": {"x_m": 10, "y_m": 0, "vx_mps": -2, "vy_mps": 0, "track_id": "F-017"},
  "envelope_radius_m": 2,
  "horizon_s": 10,
  "risk_factors": {
    "proximity": 0.9,
    "closing_velocity": 0.8,
    "zone_context": 0.7,
    "persistence": 0.8,
    "visual_confidence": 0.95
  }
}
```

The response contains the current separation, time to the configured safety envelope, closest approach and explainable review score. The endpoint accepts calibrated metric coordinates; it does not accept pixel coordinates as physical positions.

### Check polygon membership

`POST /api/zones/contains`

```json
{"point": [5, 5], "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]]}
```

See [docs/API.md](docs/API.md) for the full local API contract.

## Public data references

The application ships with synthetic fixtures only. These public resources are referenced for future evaluation planning; no third-party footage is embedded in this repository.

- [Video Dataset for Safe and Unsafe Behaviours — Mendeley Data](https://data.mendeley.com/datasets/xjmtb22pff/1)
- [NVIDIA PhysicalAI SDG-Warehouse — Hugging Face](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes)

Before downloading, training or redistributing any data, check the selected version's licence, attribution requirements and permitted use.

## Production implementation gates

1. Select and licence representative site video; document camera positions, frame rates, lighting, occlusion and operational zones.
2. Establish group-aware train/validation/test splits and evaluate each detector/action class independently.
3. Calibrate each fixed camera to the ground plane before reporting physical distance, speed or TTC.
4. Measure event-level precision, recall, duplicate rate, false alerts per camera-hour and time-to-alert.
5. Implement RTSP ingest, reconnect/backpressure, timestamp continuity and stream health monitoring in GStreamer / DeepStream.
6. Benchmark TensorRT on the exact target Jetson/GPU model, power mode, stream count, resolution and codec.
7. Add authenticated identities, role-based access, server-side immutable audit, encrypted secrets, retention controls and privacy review.
8. Run a controlled pilot with a safety owner. Model output must remain reviewable evidence, not an autonomous disciplinary decision.

## Repository contents

```text
safeops-edge/
├── index.html                 # Product shell
├── styles.css                 # Interface design system
├── app.js                     # Interactive operator workspaces
├── server.py                  # Local API and static server
├── edge_engine/               # Tested spatiotemporal rule primitives
├── tests/                     # Rule-engine and HTTP API tests
├── data/initial-state.json    # Camera/site metadata seed
├── schemas/                   # Incident event contract
├── docs/                      # API, deployment, demo and engineering notes
├── .github/workflows/         # Automated quality checks
├── Dockerfile
└── compose.yaml
```

## Licence

Copyright © 2026 Ammara Noor. This source is provided for evaluation and technical review. No permission is granted to use the prototype as a safety-critical production system without separate engineering validation and operational approval. Third-party datasets and linked resources remain subject to their own licences and terms.

## Quality checks

On Windows, run `RUN_TESTS.bat`. On macOS/Linux, run the three commands listed under **Run tests**. The test suite is dependency-free and exercises the rule engine and local API.

See [CHANGELOG.md](CHANGELOG.md) for the portfolio release scope and [docs/DEMO_WALKTHROUGH.md](docs/DEMO_WALKTHROUGH.md) for a focused review path.
