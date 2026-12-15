NLST Lung Adenocarcinoma Classification Pipeline

Author: Ojong Bessong NKONGHO
Supervisor: Dr. Jennifer Beane, Boston University School of Medicine
Internship period: August - December 2026
Last updated: December 8, 2026

1. Project Overview

This project builds automated classifiers for histopathological features of lung adenocarcinoma using whole-slide images (WSIs) from the NLST (National Lung Screening Trial) dataset. The pipeline extracts tile-level features from WSIs using pre-trained foundation models, then trains classifiers to predict slide-level labels.

Two classifier architectures are used:

ABMIL (Attention-Based Multiple Instance Learning) for CONCH v1.5 and UNI v2 encoders
TITAN (graph-based architecture) with its own training script and conda environment
Classification Tasks Completed
TaskClassesBest Slide AUCBest Patient AUCBest Encoder
Solid vs Papillary (SP)20.9760.944TITAN
Vascular Invasion (VI)20.7130.746TITAN
Balanced VI20.7430.785TITAN
TUMOR vs NONTUMOR20.9780.642CONCH (slide) / UNI v2 (patient)
Encoders Benchmarked
EncoderFeature Dir NameInput DimNotes
CONCH v1.5features_conch_v15768Vision-language model. Best for TUMOR vs NONTUMOR at slide level
UNI v2features_uni_v2(check)Vision transformer. Consistent mid-range
TITANslide_features_titanN/A (graph)Graph-based. Best for SP, VI, Balanced VI. No attention heatmaps
2. Pipeline Architecture
Whole-Slide Images (.svs)
       |
       v
 [1. TILING] ~/wsi-processing-pipeline/
 Extract 256x256 pixel patches at 20x magnification from tissue regions
       |
       v
 [2. FEATURE EXTRACTION] ~/wsi-processing-pipeline/ (via Trident)
 Encode each tile with a foundation model -> .h5 feature files per slide
       |
       v
 [3. CLASSIFICATION] ~/vi-experiment/
 Train ABMIL or TITAN classifier on tile/slide features
       |
       v
 Slide-level predictions + AUC metrics
3. Directory Structure on SCC
User home: /usr2/collab/onkongho/
~/vi-experiment/                        # Main experiment directory
|-- src/
|   |-- aggr.py                         # Aggregation utilities
|   |-- dataset.py                      # ABMIL dataset loader
|   |-- dataset_titan.py                # TITAN dataset loader
|   |-- model.py                        # Base model
|   |-- model_abmil.py                  # ABMIL model definition
|   |-- model_titan.py                  # TITAN model definition
|   |-- predict.py                      # Inference/prediction
|   |-- train_eval.py                   # ABMIL training & evaluation
|
|-- train_titan.py                      # TITAN training (at root, NOT in src/)
|
|-- experiments/
|   |-- shards/                         # Results CSVs (one per experiment)
|       |-- abmil_positive_control_sp.csv
|       |-- abmil_positive_control_sp_uni_v2.csv
|       |-- abmil_vi_conch.csv
|       |-- abmil_vi_uni_v2.csv
|       |-- abmil_balanced_vi_conch.csv
|       |-- abmil_balanced_vi_uni_v2.csv
|       |-- abmil_tumor_nontumor_conch.csv
|       |-- abmil_tumor_nontumor_uni_v2.csv
|       |-- titan_positive_control_sp.csv
|       |-- titan_vi.csv
|       |-- titan_balanced_vi.csv
|       |-- titan_tumor_nontumor.csv
|
|-- checkpoints/                        # Saved model weights (per experiment)
|   |-- abmil_positive_control_sp/
|   |-- abmil_vi_conch/
|   |-- ... (one dir per experiment)
|
|-- predictions/                        # Slide-level predictions (per experiment)
|   |-- abmil_positive_control_sp/
|   |-- abmil_vi_conch/
|   |-- ... (one dir per experiment)
|
|-- splits_*/                           # Train/val/test splits (per task + encoder)
|   |-- fold_0.json ... fold_4.json     # 5-fold cross-validation
|
|-- create_splits_*.py                  # Scripts to generate split files
|-- run_abmil_*.sh                      # SGE job scripts for ABMIL
|-- run_titan_*.sh                      # SGE job scripts for TITAN
|-- lib/                                # Added to PYTHONPATH at runtime

~/wsi-processing-pipeline/              # Tiling and feature extraction
|-- run_pipeline.py                     # Main pipeline entry point
|-- config/
|   |-- pipeline_config.csv             # Main pipeline configuration
|   |-- run_config.csv                  # Run configuration
|   |-- example_config.csv              # Example config
|   |-- nlst_batch3_chunk.csv           # Batch-specific config
|   |-- nlst_batch4_chunk.csv
|   |-- test_both_list.csv
|   |-- test2_list.csv
|   |-- OPTIONS.md                      # Configuration documentation
|-- src/                                # Pipeline source code
|-- scripts/                            # Helper scripts
|-- tests/                              # Test suite (300+ tests)
|-- docs/                               # Pipeline documentation
|-- figures/                            # Generated figures

~/trident/                              # Trident library (Mahmood Lab WSI tool)
|-- results/                            # Trident processing results
Shared project directory: /restricted/projectnb/luadfrp/
/restricted/projectnb/luadfrp/
|-- nlst_svs/                           # Original WSI slides
|   |-- batch1_svs/
|   |-- batch2_svs/
|   |-- batch3_svs/
|   |-- batch4_svs/
|   |-- batch5_svs/
|   |-- ... (more batches)
|
|-- NLST/
|   |-- Clinical_Data/                  # Clinical metadata
|
|-- trident_output/                     # Extracted features (per batch)
|   |-- nlst_batch1_7x/
|   |   |-- 20x_256px_0px_overlap/
|   |       |-- features_conch_v15/     # CONCH v1.5 features (.h5)
|   |       |-- features_uni_v2/        # UNI v2 features (.h5)
|   |       |-- slide_features_titan/   # TITAN features (.h5)
|   |-- nlst_batch2_7x/
|   |   |-- 20x_256px_0px_overlap/
|   |       |-- features_conch_v15/
|   |       |-- features_uni_v2/
|   |       |-- slide_features_titan/
|   |-- nlst_batch3_7x/ ...
|   |-- nlst_batch5_7x/ ...
|   |-- nlst_batch8_7x/ ...
|
|-- tsing/
|   |-- vi-luad-classifier/
|       |-- data/
|       |   |-- nlst_curated_wEB_withlabels.csv   # Main label file
|       |-- env/
|           |-- bin/activate            # Python venv for ABMIL
|
|-- onkongho/
|   |-- .conda/envs/trident/           # Conda env for TITAN
|
|-- trident_cache/                      # Trident processing cache
|-- trident-src/                        # Trident source (DO NOT PUSH - upstream Mahmood Lab)
|-- patho-bench/
|-- penmark_diag/
4. How to Run Each Step
4.1 Tiling and Feature Extraction

Tiling and feature extraction are handled by ~/wsi-processing-pipeline/. Configuration is CSV-based (see config/pipeline_config.csv and config/OPTIONS.md for details).

bash
cd ~/wsi-processing-pipeline
python run_pipeline.py --config config/pipeline_config.csv

Tiling parameters used:

Patch size: 256x256 pixels
Magnification: 20x
Overlap: 0 pixels

Output: .h5 feature files per slide, stored in /restricted/projectnb/luadfrp/trident_output/nlst_batch{N}_7x/20x_256px_0px_overlap/

Each encoder's features are in a separate subdirectory:

features_conch_v15/ for CONCH v1.5
features_uni_v2/ for UNI v2
slide_features_titan/ for TITAN
4.2 Creating Splits

Split scripts are in ~/vi-experiment/. Each script generates 5-fold cross-validation JSON files.

bash
cd ~/vi-experiment
python create_splits_positive_control.py        # SP task, CONCH
python create_splits_tumor_nontumor.py          # TUMOR vs NONTUMOR, CONCH
python create_splits_balanced_vi_conch.py       # Balanced VI, CONCH
python create_splits_balanced_vi_uni_v2.py      # Balanced VI, UNI v2
python create_splits_titan_pc.py                # SP task, TITAN
python create_splits_titan_vi.py                # VI task, TITAN
python create_splits_tumor_nontumor_titan.py    # TUMOR vs NONTUMOR, TITAN
# ... (see all create_splits_*.py files)

ABMIL split format (e.g., splits_positive_control/fold_0.json):

json
{
  "train": [
    {
      "slide_path": "/restricted/projectnb/luadfrp/trident_output/nlst_batch2_7x/20x_256px_0px_overlap/features_conch_v15/11445.h5",
      "label": 0,
      "pid": "100012"
    }
  ],
  "val": [...],
  "test": [...]
}

TITAN split format (e.g., splits_titan_pc/fold_0.json):

json
{
  "train": [
    {
      "slide_id": "10531",
      "patient_id": "106000",
      "label": 0,
      "feature_path": "/restricted/projectnb/luadfrp/trident_output/nlst_batch8_7x/20x_256px_0px_overlap/slide_features_titan/10531.h5"
    }
  ],
  "val": [...],
  "test": [...]
}

Note: ABMIL uses slide_path and pid; TITAN uses feature_path, slide_id, and patient_id.

4.3 ABMIL Training (CONCH and UNI v2)

Environment setup:

bash
source /restricted/projectnb/luadfrp/tsing/vi-luad-classifier/env/bin/activate
export PYTHONPATH="$HOME/vi-experiment/lib:${PYTHONPATH:-}"

Example SGE job script (run_abmil_positive_control.sh):

bash
#!/bin/bash -l
#$ -N abmil_pc
#$ -P luadfrp
#$ -j y
#$ -l h_rt=12:00:00
#$ -l mem_per_core=8G
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_c=8.9
#$ -l gpu_type=L40S

PROJ=$HOME/vi-experiment
cd "$PROJ"
export TORCH_HOME="$PROJ/.cache/torch"
export HF_HOME="$PROJ/.cache/hf"
source /restricted/projectnb/luadfrp/tsing/vi-luad-classifier/env/bin/activate
export PYTHONPATH="$HOME/vi-experiment/lib:${PYTHONPATH:-}"

python -u src/train_eval.py \
    --model abmil \
    --splits_dir splits_positive_control \
    --checkpoint_dir checkpoints/$CONFIG_ID \
    --predictions_dir predictions/$CONFIG_ID \
    --results_csv experiments/shards/${CONFIG_ID}.csv \
    --config_id $CONFIG_ID \
    --input_dim 768 --n_folds 5 --emb_dim 256 --drop_ratio 0.25 \
    --epochs 50 --batch_size 4 --lr 2e-4 --weight_decay 1e-4 \
    --patience 10 --label_smoothing 0.05 --early_stop_metric patient_logloss \
    --n_seeds 5 --base_seed 42 --clip_eps 0.02 --patient_agg max --num_workers 8

Submit: qsub run_abmil_positive_control.sh

Key parameters:

--input_dim 768: Feature dimensionality (CONCH v1.5 output)
--n_folds 5: 5-fold cross-validation
--n_seeds 5: 5 random seeds per fold (25 runs total)
--patience 10: Early stopping patience
--early_stop_metric patient_logloss: Stop based on patient-level loss
--patient_agg max: Aggregate slide predictions to patient level using max
4.4 TITAN Training

Environment setup:

bash
module load cuda/12.2
conda activate /restricted/projectnb/luadfrp/onkongho/.conda/envs/trident

Example SGE job script (run_titan_pc.sh):

bash
#!/bin/bash -l
#$ -N titan_pc
#$ -P luadfrp
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l h_rt=4:00:00

module load cuda/12.2
conda activate /restricted/projectnb/luadfrp/onkongho/.conda/envs/trident
cd /usr2/collab/onkongho/vi-experiment

python train_titan.py \
    --splits_dir splits_titan_pc \
    --output_csv experiments/shards/titan_positive_control_sp.csv \
    --n_folds 5 --n_seeds 5 --epochs 50 --patience 10 \
    --lr 1e-3 --weight_decay 1e-4 --hidden_dim 256 --dropout 0.25 --batch_size 32

Submit: qsub run_titan_pc.sh

Key differences from ABMIL:

train_titan.py is at the ROOT of vi-experiment/, not in src/
Uses conda environment (not venv)
Requires cuda/12.2 module
Different learning rate (1e-3 vs 2e-4), batch size (32 vs 4)
Shorter runtime (4h vs 12h)
Lower GPU compute capability required (8.0 vs 8.9)
5. Label File

File: /restricted/projectnb/luadfrp/tsing/vi-luad-classifier/data/nlst_curated_wEB_withlabels.csv

This is a tab-separated file with 56 columns containing curated metadata and pathology labels for NLST slides.

Key label columns:

STASLabel (column 56): Values are NONTUMOR (236 slides), NONSTAS (172 slides), STAS (154 slides). Total 562 slides.
Note: one NONSTAS entry has a trailing space ("NONSTAS ") -- strip whitespace when reading labels
6. Full Results
TUMOR vs NONTUMOR
EncoderSlide AUCPatient AUC
CONCH v1.50.9780.545
UNI v20.9760.642
TITAN0.9690.511
Solid vs Papillary (SP)
EncoderSlide AUCPatient AUC
CONCH v1.50.9690.930
UNI v20.9530.889
TITAN0.9760.944
Vascular Invasion (VI original)
EncoderSlide AUCPatient AUC
CONCH v1.50.6900.666
UNI v20.6310.618
TITAN0.7130.746
Balanced VI
EncoderSlide AUCPatient AUC
CONCH v1.50.7090.718
UNI v20.6300.660
TITAN0.7430.785
Key Findings
TITAN consistently outperforms CONCH and UNI v2 on SP, VI, and Balanced VI tasks at both slide and patient level
CONCH v1.5 leads on TUMOR vs NONTUMOR at slide level (0.978), but patient-level AUC is low (0.545), likely due to within-patient heterogeneity (some slides from the same patient may be tumor and some not)
UNI v2 achieves the best patient-level AUC for TUMOR vs NONTUMOR (0.642)
SP is the easiest task (AUC > 0.95 across all encoders), VI is the hardest (AUC 0.63-0.71)
Balancing the VI dataset improved performance for all encoders (VI 0.713 -> Balanced VI 0.743 for TITAN)
7. Environments
ABMIL (CONCH v1.5, UNI v2)
bash
source /restricted/projectnb/luadfrp/tsing/vi-luad-classifier/env/bin/activate
export PYTHONPATH="$HOME/vi-experiment/lib:${PYTHONPATH:-}"
Python venv
No CUDA module needed (handled by venv)
Key packages: PyTorch, OpenSlide
TITAN
bash
module load cuda/12.2
conda activate /restricted/projectnb/luadfrp/onkongho/.conda/envs/trident
Conda environment
Requires explicit CUDA 12.2 module load
SGE Job Parameters
ParameterABMILTITAN
Runtime12:00:004:00:00
CPUs84
GPU compute8.98.0
GPU typeL40S(any >= 8.0)
Memory8G/coredefault
8. Pending Tasks
8.1 STAS Predictor (Priority 2)
3-class classification: NONTUMOR (236) / NONSTAS (172) / STAS (154) = 562 slides
Uses STASLabel column (column 56) in the label file
Same pipeline: create splits, train with 3 encoders
Requires new create_splits_stas_*.py scripts
Strip trailing whitespace from NONSTAS label
8.2 luadfrp External Validation (Priority 3)
Run existing trained models on slides in /restricted/projectnb/luadfrp/ (external validation dataset)
Purpose: test generalization on data not seen during training
No retraining needed, just inference with saved model weights from checkpoints/
9. Known Issues and Notes
One NONSTAS entry in the label file has a trailing space ("NONSTAS ") -- strip whitespace when reading labels
TITAN uses a graph-based architecture, not standard ABMIL, so attention heatmaps cannot be generated for TITAN runs
Patient-level aggregation for TUMOR vs NONTUMOR shows low AUC across all encoders -- this is likely due to within-patient heterogeneity (mixed tumor/non-tumor slides per patient)
The trident-src git remote at ~/trident-src/ points to upstream Mahmood Lab -- do not push there
Features are spread across multiple batch directories (batch1 through batch8+); split files contain the full absolute paths to each slide's features
ABMIL and TITAN use different split file formats (different key names), different environments, and different training scripts
