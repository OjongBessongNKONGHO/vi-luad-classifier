#!/bin/bash -l
#$ -N ext_val_inf
#$ -P luadfrp
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l h_rt=12:00:00
#$ -j y
#$ -m ea

module load cuda/12.2
conda activate /restricted/projectnb/luadfrp/onkongho/.conda/envs/trident
cd /restricted/projectnb/luadfrp/onkongho/vi-experiment

TRIDENT_OUT="/restricted/projectnb/luadfrp/trident_output"

for COHORT in lungpath_inova lungpath_lahey lungpath_vanderbilt; do
    echo "========================================"
    echo "COHORT: $COHORT"
    echo "========================================"

    # --- ABMIL: CONCH v1.5 ---
    for TASK_DIR in abmil_vi_conch abmil_positive_control_sp; do
        FEAT_DIR="${TRIDENT_OUT}/${COHORT}/20x_256px_0px_overlap/features_conch_v15"
        if [ -d "$FEAT_DIR" ] && [ "$(ls ${FEAT_DIR}/*.h5 2>/dev/null | wc -l)" -gt 0 ]; then
            echo "  Running $TASK_DIR on $COHORT (CONCH)..."
            python predict_abmil_ext_standalone.py \
                --features_dir "$FEAT_DIR" \
                --checkpoints_dir "checkpoints/${TASK_DIR}" \
                --output_json "predictions/ext_val/${COHORT}/${TASK_DIR}.json"
        else
            echo "  SKIP $TASK_DIR on $COHORT: no CONCH features"
        fi
    done

    # --- ABMIL: UNI v2 ---
    for TASK_DIR in abmil_vi_uni_v2 abmil_positive_control_sp_uni_v2; do
        FEAT_DIR="${TRIDENT_OUT}/${COHORT}/20x_256px_0px_overlap/features_uni_v2"
        if [ -d "$FEAT_DIR" ] && [ "$(ls ${FEAT_DIR}/*.h5 2>/dev/null | wc -l)" -gt 0 ]; then
            echo "  Running $TASK_DIR on $COHORT (UNI v2)..."
            python predict_abmil_ext_standalone.py \
                --features_dir "$FEAT_DIR" \
                --checkpoints_dir "checkpoints/${TASK_DIR}" \
                --output_json "predictions/ext_val/${COHORT}/${TASK_DIR}.json"
        else
            echo "  SKIP $TASK_DIR on $COHORT: no UNI v2 features"
        fi
    done
done

echo ""
echo "External validation inference complete."
echo "Results in: predictions/ext_val/"
