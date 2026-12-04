#!/bin/bash -l
#$ -N abmil-tn-uni
#$ -P luadfrp
#$ -l h_rt=12:00:00
#$ -l mem_per_core=8G
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_type=L40S
#$ -o /usr2/collab/onkongho/vi-experiment/logs/abmil_tn_uni_$JOB_ID.out
#$ -e /usr2/collab/onkongho/vi-experiment/logs/abmil_tn_uni_$JOB_ID.err

source /restricted/projectnb/luadfrp/tsing/vi-luad-classifier/env/bin/activate
export PYTHONPATH="$HOME/vi-experiment/lib:$PYTHONPATH"

python3 $HOME/vi-experiment/lib/train_eval.py \
    --model abmil \
    --splits_dir $HOME/vi-experiment/splits_tumor_nontumor_uni_v2 \
    --results_csv $HOME/vi-experiment/experiments/shards/abmil_tumor_nontumor_uni_v2.csv \
    --predictions_dir $HOME/vi-experiment/predictions/abmil_tumor_nontumor_uni_v2 \
    --input_dim 1536 \
    --n_folds 5 \
    --emb_dim 256 \
    --drop_ratio 0.25 \
    --epochs 50 \
    --batch_size 4 \
    --lr 2e-4 \
    --weight_decay 1e-4 \
    --patience 10 \
    --label_smoothing 0.05 \
    --early_stop_metric slide_auc \
    --n_seeds 5 \
    --base_seed 42 \
    --clip_eps 0.02 \
    --patient_agg max \
    --num_workers 8
