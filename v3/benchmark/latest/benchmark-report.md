# SafeOps original CCTV benchmark

{
  "run": {
    "run_id": "7f977f37-ec71-4ac6-9f3d-ba996753ee59",
    "revision": "7369ff1830b5f6c00f7d7383eeeaa90704bfc5b5",
    "doi": "10.17632/xjmtb22pff.1",
    "model": "MobileNetV3-Small + 4-frame mean-logit",
    "seed": 42,
    "device": "cpu",
    "best_epoch": 6,
    "train": 481,
    "validation": 85,
    "test": 125,
    "completed_at": "2026-12-10T08:50:41.614434+00:00",
    "mean_model_ms_per_clip": 336.39328527200456
  },
  "metrics": {
    "accuracy": 0.592,
    "balanced_accuracy": 0.6807087703962704,
    "macro_precision": 0.7136094970947706,
    "macro_recall": 0.6807087703962704,
    "macro_f1": 0.6166504530415822,
    "unsafe_precision": 0.6829268292682927,
    "unsafe_recall": 0.875,
    "unsafe_f1": 0.7671232876712328,
    "test_clips": 125,
    "run": {
      "run_id": "7f977f37-ec71-4ac6-9f3d-ba996753ee59",
      "revision": "7369ff1830b5f6c00f7d7383eeeaa90704bfc5b5",
      "doi": "10.17632/xjmtb22pff.1",
      "model": "MobileNetV3-Small + 4-frame mean-logit",
      "seed": 42,
      "device": "cpu",
      "best_epoch": 6,
      "train": 481,
      "validation": 85,
      "test": 125,
      "completed_at": "2026-12-10T08:50:41.614434+00:00",
      "mean_model_ms_per_clip": 336.39328527200456
    }
  }
}

## Per-class

| Safe Walkway Violation | 0.782608695652174 | 0.5625 | 0.6545454545454545 | 32 |
| Unauthorized Intervention | 0.4 | 0.7272727272727273 | 0.5161290322580645 | 11 |
| Opened Panel Cover | 0.3548387096774194 | 0.8461538461538461 | 0.5 | 13 |
| Carrying Overload with Forklift | 1.0 | 1.0 | 1.0 | 8 |
| Safe Walkway | 0.5714285714285714 | 0.32 | 0.41025641025641024 | 25 |
| Authorized Intervention | 1.0 | 0.06666666666666667 | 0.125 | 15 |
| Closed Panel Cover | 0.6 | 0.9230769230769231 | 0.7272727272727273 | 13 |
| Safe Carrying | 1.0 | 1.0 | 1.0 | 8 |