# V1 engineering audit

## Executive assessment

V1 is visually coherent and substantially beyond a blank template: it has an operator-oriented information architecture, event workflows, camera layout controls, settings, a local API, an explainable geometry/rule module and automated tests. It is credible as a portfolio prototype and product walkthrough.

It is not a production CCTV safety analytics system and should not be described as one.

## Findings

### 1. Data and inference

- Camera wall imagery is procedurally drawn in the browser; there is no RTSP/video ingestion.
- Events, camera statuses, counts and risk distributions are seeded fixtures.
- There is no trained detector, tracker, pose/action classifier, temporal model or model-serving path.
- The risk score is a deterministic heuristic, not a calibrated probability or measured predictive model.

Impact: V1 cannot provide real-world detection precision, recall, false-alarm rate or latency. It cannot support an accuracy claim.

### 2. Persistence and service boundary

- Local demo state is represented through SQLite-backed API endpoints; the browser also maintains demo state locally.
- The service is a single-user local prototype, not a hardened multi-user deployment.
- There is no complete authentication, authorization, tenant isolation, operational database migration strategy or production-grade review/audit control.

Impact: adequate for walkthroughs and local interaction testing, not for a live multi-site safety workflow.

### 3. Quality evidence

- The V1 test suite has 22 tests for deterministic rule-engine and API behavior.
- Those tests do not run a trained model or evaluate real CCTV footage.
- A passing rule-engine test means the software applies its stated geometry/temporal rules; it does not mean it detects falls or unsafe behavior accurately.

### 4. Product presentation

- The interface has a consistent dark operations-console language, clear navigation and useful review states.
- The engineering gap was not primarily visual polish; it was the absence of a real data/model/database loop.

## V2 acceptance direction

V2 addresses that gap with:
1. a traceable real-world CCTV dataset and license attribution;
2. fixed train/validation/held-out-test discipline;
3. a documented eight-class video model baseline;
4. accuracy, balanced accuracy, macro/per-class F1, unsafe recall and confusion matrix;
5. relational MariaDB storage for datasets, clips, model artifacts, evaluation runs, predictions and reviewer audit;
6. explicit Not evaluated UI state until real held-out results are saved.

V2 remains a research baseline. It is not production-certified and must be validated on independent camera locations before operational use.
