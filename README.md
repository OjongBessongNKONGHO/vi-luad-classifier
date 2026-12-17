# VI-LUAD Classifier

Automated classifiers for histopathological features of lung adenocarcinoma using whole-slide images (WSIs) from the NLST dataset. Built during a research internship at Boston University School of Medicine under Dr. Jennifer Beane.

## What It Does

Extracts tile-level features from WSIs using pre-trained foundation models, then trains slide-level classifiers to predict pathology labels. Two classifier architectures:

- **ABMIL** (Attention-Based Multiple Instance Learning): trained on CONCH v1.5 and UNI v2 tile embeddings. 5-fold cross-validation with 5-seed ensembling (25 models per encoder per task). Temperature-calibrated probabilities saved with model weights.
- **TITAN**: uses an MLP classifier (two Linear layers with ReLU and Dropout, 768 to 256 to 1) on TITAN's pre-aggregated slide-level embeddings. Same 5-fold x 5-seed protocol.

Patient-level predictions aggregated using max probability across slides.

## Classification Tasks

| Task | Classes | Best Slide AUC | Best Patient AUC | Best Encoder |
|------|---------|---------------|-----------------|--------------|
| Solid vs Papillary (SP) | 2 | 0.976 | 0.944 | TITAN |
| Vascular Invasion (VI) | 2 | 0.713 | 0.746 | TITAN |
| Balanced VI | 2 | 0.743 | 0.785 | TITAN |
| TUMOR vs NONTUMOR | 2 | 0.978 | 0.642 | CONCH (slide) / UNI v2 (patient) |

## Encoders Benchmarked

| Encoder | Feature Dim | Notes |
|---------|------------|-------|
| CONCH v1.5 | 768 | Vision-language model. Best for TUMOR vs NONTUMOR at slide level |
| UNI v2 | 1024 | Vision transformer. Best patient-level AUC for TUMOR vs NONTUMOR |
| TITAN | N/A (slide-level) | Pre-aggregated slide embeddings. Best for SP, VI, Balanced VI |

## Pipeline

```
Whole-Slide Images (.svs)
        |
  [1. TILING] 256x256 patches at 20x magnification
        |
  [2. FEATURE EXTRACTION] CONCH v1.5 / UNI v2 / TITAN encoders -> .h5 files
        |
  [3. CLASSIFICATION] ABMIL or TITAN MLP -> slide-level predictions
        |
  Patient-level aggregation (max probability)

Tiling and feature extraction handled by a separate WSI processing pipeline with 300+ automated tests.

```

## Training Details

- **Cross-validation**: 5 folds x 5 seeds = 25 models per encoder per task
- **Early stopping**: patience 10, monitored on patient-level logloss
- **ABMIL hyperparameters**: lr=2e-4, batch_size=4, emb_dim=256, dropout=0.25, label_smoothing=0.05, gradient clipping eps=0.02
- **TITAN hyperparameters**: lr=1e-3, batch_size=32, hidden_dim=256, dropout=0.25
- **Calibration**: temperature scaling saved per checkpoint for calibrated probabilities at inference

## External Validation

Trained NLST models are validated on independent cohorts from the LungPath study:
- **INOVA** (290 slides)
- **Lahey** (pending)
- **Vanderbilt** (pending)

Inference uses a standalone ABMIL prediction script with temperature-calibrated ensembling across all 25 checkpoints per task. No retraining, just forward pass on new features.

## Dataset

562 curated whole-slide images from the NLST dataset, with pathologist-annotated labels:
- **Solid vs Papillary**: binary (solid or papillary architectural pattern)
- **Vascular Invasion**: binary (present or absent), with a class-balanced variant
- **TUMOR vs NONTUMOR**: binary (tumor tissue or non-tumor)

Features pre-extracted across 8 processing batches using 256x256 patches at 20x magnification with 0px overlap.

## Key Findings

- TITAN consistently outperforms ABMIL with CONCH and UNI v2 on SP, VI, and Balanced VI at both slide and patient level
- SP is the easiest task (AUC > 0.95 across all encoders), VI is the hardest (0.63-0.74)
- TUMOR vs NONTUMOR shows high slide-level AUC (0.978) but low patient-level AUC (0.545-0.642), likely due to within-patient heterogeneity (mixed tumor and non-tumor slides per patient)
- Class balancing improved VI performance across all encoders

## Tech Stack

- Python, PyTorch
- OpenSlide (WSI handling)
- CONCH v1.5, UNI v2, TITAN (foundation model encoders)
- SGE (job scheduling on BU SCC cluster)
- h5py (feature storage)

## Project Structure

```
vi-experiment/
├── src/
│   ├── model_abmil.py          # ABMIL architecture
│   ├── train_eval.py           # ABMIL training and evaluation
│   ├── dataset.py              # ABMIL dataset loader
│   └── predict.py              # Inference
├── train_titan.py              # TITAN training (root level)
├── predict_abmil_ext_standalone.py  # External validation inference
├── checkpoints/                # Saved model weights + temperature
├── predictions/                # Slide-level prediction JSONs
├── experiments/shards/         # Results CSVs per experiment
├── splits_*/                   # 5-fold CV split files
└── run_*.sh                    # SGE job scripts
```

## Author

Ojong Bessong NKONGHO
Research Intern, Boston University School of Medicine
Supervisor: Dr. Jennifer Beane
August - December 2026
