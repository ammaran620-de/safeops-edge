# Data provenance and reproducibility

## What is shipped

The application ships only synthetic incident fixtures and a procedurally generated warehouse scene renderer. No real CCTV images, personal data, third-party video clips or trained model weights are bundled.

## Public datasets proposed for evaluation

### Video Dataset for Safe and Unsafe Behaviours

- Source: Mendeley Data, dataset DOI `10.17632/xjmtb22pff.1`.
- Intended use: behaviour-classification experiments on real industrial surveillance clips.
- Use only after reviewing the current dataset version, class definitions, licence and attribution conditions. Record downloaded file hashes and preserve a dataset manifest.

### NVIDIA PhysicalAI SDG-Warehouse

- Source: NVIDIA dataset card on Hugging Face.
- Intended use: controlled synthetic warehouse scenarios, multi-view reasoning and geometry-aware experiments.
- The dataset is synthetic; results on it do not establish real-world generalisation. Review the exact dataset-card licence and tier/access conditions before use.

## Required experiment manifest

Every model experiment should record:

- dataset name, version, licence, download date and file hashes;
- site / scenario / camera grouping used for splitting;
- label mapping, class imbalance, exclusions and preprocessing;
- model architecture, source commit and weight hash;
- training seed, library versions, hardware and run configuration;
- evaluation split, per-class results and confidence thresholds;
- calibration metadata and failure cases;
- known limitations and intended operating envelope.

Avoid random frame-level splits across the same source video. Split by source video, camera, site or simulation run to reduce scene leakage.
