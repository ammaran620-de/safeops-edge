# SafeOps Edge V2 — Real CCTV Benchmark

V2 is the real-data research build, separated from the V1 synthetic operator walkthrough. It adds a trainable eight-class video classifier, a reproducible held-out evaluation pipeline, MariaDB persistence, FastAPI endpoints, and an evidence dashboard.

**Status:** source package prepared and unit-tested; real training and MariaDB container execution have not yet been run in this environment. The dashboard intentionally displays **Not evaluated** until a complete held-out test run is imported. No accuracy is fabricated.

## Real dataset

V2 targets the *Video Dataset for Safe and Unsafe Behaviours* by Oğuzhan Önal and Emre Dandıl, Mendeley Data v1, DOI 10.17632/xjmtb22pff.1. The dataset contains 691 real industrial CCTV clips collected at a production facility in Eskişehir, Türkiye. The Voxel51 mirror publishes 566 train and 125 test samples. The published dataset record lists the clip count and video characteristics but does not state a total downloadable byte size. License: CC BY 4.0; preserve attribution and do not upload or redistribute raw videos through this repository.

- [Mendeley Data record](https://data.mendeley.com/datasets/xjmtb22pff/1)
- [Voxel51 Hugging Face mirror](https://huggingface.co/datasets/Voxel51/Safe_and_Unsafe_Behaviours)
- [Dataset paper](https://doi.org/10.1016/j.dib.2024.110791)

Eight clip-level labels:
- Unsafe: Safe Walkway Violation; Unauthorized Intervention; Opened Panel Cover; Carrying Overload with Forklift.
- Safe: Safe Walkway; Authorized Intervention; Closed Panel Cover; Safe Carrying.

This is video-level classification, not person detection, tracking, PPE detection, event localization, collision prediction, or live RTSP inference. The source represents one facility and two viewpoints; benchmark results do not prove performance at other sites.

## Public dashboard preview

[Open the V2 evidence workspace](https://ammaran620-de.github.io/safeops-edge/v2/).

This is a read-only GitHub Pages preview of the interface. It does not connect to FastAPI or MariaDB, does not import the raw CCTV clips, and does not contain model predictions or an accuracy score. Those remain unavailable until the training and held-out evaluation are run and persisted in the local backend.


## Published research context

A related study by the dataset authors, *Unsafe-Net*, reports 95.81% classification accuracy for a YOLOv4 + ConvLSTM pipeline on the four unsafe classes and 64 held-out unsafe clips. This is a published result for a different model and narrower task, **not the V2 MobileNetV3 eight-class score**. V2 must report its own result only after all 125 held-out test clips are evaluated. Reference: https://doi.org/10.1007/s11042-024-19276-8.

## Model and protocol

- MobileNetV3-Small initialized from ImageNet weights.
- Uniformly sample 8 frames per clip, resize to 224×224, average frame logits.
- Train from the published train partition only.
- Derive a deterministic stratified validation subset from training clips.
- Keep the published 125-clip test partition held out until final evaluation.
- Report accuracy, balanced accuracy, macro precision/recall/F1, per-class precision/recall/F1, 8×8 confusion matrix, and safe-vs-unsafe precision/recall/F1.
- Record hardware and measured inference time; do not describe frame-decoding-excluded timing as end-to-end latency.

## Real database and API

The Docker Compose stack runs MariaDB 11.4 and a FastAPI service. Tables represent datasets, dataset clips, model artifacts, evaluation runs, predictions, and review/audit events. The API serves the dashboard at http://localhost:8000, OpenAPI at /docs, and health at /api/v2/health. MariaDB is bound to localhost port 3307 by default.

## Run locally

1. Extract the complete V2 source bundle delivered with this project.
2. Copy .env.example to .env, change the credentials, then run:

    docker compose up --build -d

3. Create a Python 3.11+ environment and install:

    pip install -r requirements-ml.txt
    pip install -r requirements-dataset.txt

4. Download and index the actual dataset:

    python -m ml.prepare_dataset --output data/dataset/manifest.csv

5. Register clips and train/evaluate:

    python -m ml.register_dataset --manifest data/dataset/manifest.csv --database-url "mysql+pymysql://safeops:YOUR_PASSWORD@127.0.0.1:3307/safeops_v2?charset=utf8mb4"
    python -m ml.train --manifest data/dataset/manifest.csv --output data/artifacts/run-001 --epochs 15 --batch-size 4 --frames 8 --seed 42

6. Persist the complete held-out run:

    python -m ml.persist_run --manifest data/dataset/manifest.csv --metrics data/artifacts/run-001/metrics.json --predictions data/artifacts/run-001/predictions.csv --checkpoint data/artifacts/run-001/best_model.pt --database-url "mysql+pymysql://safeops:YOUR_PASSWORD@127.0.0.1:3307/safeops_v2?charset=utf8mb4"

The full run must include all 125 held-out test clips. Pilot runs are not accepted as the official score. Raw footage and model checkpoints stay outside Git.

## Verification

The source bundle has 45 files. Its 12 unit tests, Python compilation, and frontend JavaScript syntax check passed in the build environment. Those are software checks—not model-accuracy results and not a substitute for running MariaDB or training on the downloaded real CCTV clips.

See [dataset card](DATASET_CARD.md), [experiment protocol](EXPERIMENT_PROTOCOL.md), and [V1 engineering audit](V1_AUDIT.md).
