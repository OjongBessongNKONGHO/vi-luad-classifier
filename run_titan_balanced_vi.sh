#!/bin/bash -l
#$ -N titan-bv
#$ -P luadfrp
#$ -l h_rt=6:00:00
#$ -l mem_per_core=8G
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_type=L40S
#$ -o /usr2/collab/onkongho/vi-experiment/logs/titan_bv_$JOB_ID.out
#$ -e /usr2/collab/onkongho/vi-experiment/logs/titan_bv_$JOB_ID.err

source $HOME/.conda/envs/trident/bin/activate
export PYTHONPATH="$HOME/vi-experiment/lib:$PYTHONPATH"

python3 $HOME/vi-experiment/lib/train_titan.py \
    --splits_dir $HOME/vi-experiment/splits_balanced_vi_titan \
    --results_csv $HOME/vi-experiment/experiments/shards/titan_balanced_vi.csv \
    --predictions_dir $HOME/vi-experiment/predictions/titan_balanced_vi \
    --input_dim 768 \
    --n_folds 5 \
    --hidden_dim 256 \
    --drop_ratio 0.25 \
    --epochs 50 \
    --batch_size 16 \
    --lr 2e-4 \
    --weight_decay 1e-4 \
    --patience 10 \
    --label_smoothing 0.05 \
    --early_stop_metric patient_logloss \
    --n_seeds 5 \
    --base_seed 42 \
    --num_workers 8
