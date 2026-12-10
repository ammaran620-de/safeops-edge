# V3 — Original CCTV benchmark results

V3 is the measured real-data benchmark layer for SafeOps Edge. It is separate from the V1 operator walkthrough, whose camera scenes and seeded incidents are demonstrator fixtures.

## Live evidence workspace

**[Open the V3 benchmark review dashboard](https://ammaran620-de.github.io/safeops-edge/v3/)**

The review page reads the persisted benchmark result files in this repository. Its tabs cover:
- summary and key held-out metrics;
- per-class precision, recall and F1;
- 8 × 8 confusion matrix;
- searchable per-clip outcomes;
- validation history and training configuration;
- source provenance and limitations.

The page is a static, read-only evidence report. It does not expose the private/temporary CI database, stream original MP4 files, or provide public video inference.

## Dataset and experiment

- Dataset: [Video Dataset for Safe and Unsafe Behaviours](https://data.mendeley.com/datasets/xjmtb22pff/1), Oğuzhan Önal and Emre Dandıl, Mendeley Data v1.
- DOI: `10.17632/xjmtb22pff.1`.
- License: CC BY 4.0.
- Pinned mirror revision: `7369ff1830b5f6c00f7d7383eeeaa90704bfc5b5`.
- Source: 691 original MP4 clips, 9,999,951,582 bytes (9.313 GiB); 566 training tags and 125 held-out test tags.
- Model: ImageNet-pretrained MobileNetV3-Small; four uniformly sampled frames per clip, 160 × 160 input, mean-logit pooling.
- Run: CPU, seed 42, batch size 4, six epochs, AdamW (learning rate 0.0003, weight decay 0.0001); 481 train, 85 validation and all 125 held-out test clips.

The benchmark workflow downloaded and SHA-256 hashed all source clips, trained the model, evaluated all 125 held-out clips, and verified one MariaDB run record plus 125 prediction records in its temporary MariaDB 11.4 service. The persistent metric/prediction/model files were then committed under `v3/benchmark/latest/`. The CI MariaDB service shuts down after the run; it is not a hosted production database.

## Measured held-out result

| Metric | Result |
|---|---:|
| Accuracy | **59.20%** (74 / 125) |
| Balanced accuracy | 68.07% |
| Macro precision | 71.36% |
| Macro recall | 68.07% |
| Macro F1 | **61.67%** |
| Unsafe precision | 68.29% |
| Unsafe recall | **87.50%** (56 / 64 unsafe clips detected) |
| Unsafe F1 | 76.71% |
| Unsafe false negatives | **8** |
| Safe clips incorrectly flagged unsafe | **26** |
| Model-forward time | 336.4 ms / clip; CPU; frame decode excluded |

### Class-level metrics

| Class | Precision | Recall | F1 | Test support |
|---|---:|---:|---:|---:|
| Safe Walkway Violation | 78.26% | 56.25% | 65.45% | 32 |
| Unauthorized Intervention | 40.00% | 72.73% | 51.61% | 11 |
| Opened Panel Cover | 35.48% | 84.62% | 50.00% | 13 |
| Carrying Overload with Forklift | 100.00% | 100.00% | 100.00% | 8 |
| Safe Walkway | 57.14% | 32.00% | 41.03% | 25 |
| Authorized Intervention | 100.00% | **6.67%** | 12.50% | 15 |
| Closed Panel Cover | 60.00% | 92.31% | 72.73% | 13 |
| Safe Carrying | 100.00% | 100.00% | 100.00% | 8 |

This is a first research baseline, not production acceptance. In particular, Authorized Intervention and Safe Walkway recall are poor; several perfect class scores are based on only eight test clips. Twenty-six safe clips were incorrectly flagged unsafe. Do not present this as a production-ready safety detector or compare its 59.20% score as though it were directly comparable to a different published model or task.

## Evidence and reproducibility

- [Successful original-CCTV training/evaluation workflow](https://github.com/ammaran620-de/safeops-edge/actions/runs/48505926615)
- [Successful evidence-artifact publication](https://github.com/ammaran620-de/safeops-edge/actions/runs/48568147126)
- [Benchmark runner source](./benchmark_runner.py)
- [Metrics JSON](./benchmark/latest/metrics.json)
- [Per-clip predictions CSV](./benchmark/latest/predictions.csv)
- [Training/validation history](./benchmark/latest/history.json)
- [Confusion matrix](./benchmark/latest/confusion_matrix.png)
- [691-row source manifest with per-video hashes](./benchmark/latest/manifest.csv)
- [Trained model checkpoint](./benchmark/latest/best_model.pt)
- [Artifact SHA-256 checksums](./benchmark/latest/ARTIFACTS.sha256)

## Product boundary

This benchmark is clip-level eight-class behaviour classification. It is not object detection, person tracking, PPE detection, frame-level event localisation, live RTSP/VMS ingestion or cross-site validation. The dataset represents one production facility and two viewpoints. Predictions are advisory; human review is required before operational safety decisions. The local FastAPI platform and database are delivered separately as the SafeOps Edge V3.3 source package; this public folder contains the evidence dashboard and benchmark artefacts, not the hosted backend service.
