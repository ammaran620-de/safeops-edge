# Dataset card — Video Dataset for Safe and Unsafe Behaviours

## Identity and provenance

- Dataset: Video Dataset for Safe and Unsafe Behaviours, Version 1.
- DOI: 10.17632/xjmtb22pff.1.
- Authors: Oğuzhan Önal and Emre Dandıl.
- Repository: Mendeley Data; Voxel51 publishes a Hugging Face mirror with explicit train / test sample tags.
- License shown by Mendeley and the Hugging Face mirror: CC BY 4.0. Preserve attribution and confirm current terms when retrieving the files.
- Collection site: one production facility in Eskişehir, Türkiye.
- Collection period: 5 November 2022–13 December 2022.
- Recording: two security-camera viewpoints; 1920×1080, 24 FPS, H.264 MP4.
- Size: 691 labelled clips; the Voxel51 dataset card documents train/test sample tags with 566 train / 125 test. The total download byte size is not stated in the source record.

## Classes

Unsafe: Safe Walkway Violation; Unauthorized Intervention; Opened Panel Cover; Carrying Overload with Forklift.

Safe: Safe Walkway; Authorized Intervention; Closed Panel Cover; Safe Carrying.

## Scope of V2 benchmark

The task is eight-class video-level behaviour classification. Each video clip produces one predicted class and an unsafe-class probability derived by summing the four unsafe class probabilities. It is not a frame-level object detector, person tracker, PPE detector, localization system or event-boundary detector.

## Limitations

- One factory/site and two camera viewpoints limit external validity.
- The benchmark's safety taxonomy reflects that facility's procedures, not every site's policies or local law.
- There are 691 clips, which is small for deep video learning; use transfer learning and report uncertainty.
- Some clips may contain more than one behaviour; the supplied classification label is the dataset's clip-level target, not exhaustive multi-label ground truth.
- Faces and bodies are visible. Do not publish raw clips, sample frames or personal data in the Git repository. Use the source's consent scope, access restrictions and retention conditions.
- The published train/test tag assignment is preserved. Do not tune hyperparameters on the test set. Verify the mirror's split integrity and any duplicates before treating the results as final.

## Reproducibility record

The preparation script writes dataset_card.json beside the CSV manifest with source repository, DOI, license, clip counts, labels and hash setting. The --hash-files option adds a SHA-256 digest for each downloaded clip to the manifest. Each model run stores the seed, model architecture, pretrained flag, device, image size, frame count, optimizer settings, training sample count, validation count and held-out test count.

## Citation

Önal, O., & Dandıl, E. (2024). Video dataset for the detection of safe and unsafe behaviours in workplaces. Data in Brief, 56, 110756. https://doi.org/10.1016/j.dib.2024.110756

Data record: https://doi.org/10.17632/xjmtb22pff.1
