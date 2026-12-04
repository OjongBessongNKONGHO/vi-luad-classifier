import json, os
from collections import defaultdict
import numpy as np
from sklearn.model_selection import StratifiedKFold

ORIGINAL_SPLITS = os.path.expanduser("~/vi-experiment/splits_filtered/fold_0.json")
OUTPUT_DIR = os.path.expanduser("~/vi-experiment/splits_balanced_vi")
N_FOLDS = 5; SEED = 42; VAL_FRACTION = 0.15

def main():
    # Step 1: Get exact patient+slide set from original VI experiment
    d = json.load(open(ORIGINAL_SPLITS))
    all_entries = d["train"] + d["val"] + d["test"]

    patient_slides = defaultdict(list)
    for e in all_entries:
        patient_slides[e["pid"]].append({"slide_path": e["slide_path"], "label": e["label"], "pid": e["pid"]})

    vi_patients = sorted([p for p in patient_slides if any(s["label"] == 1 for s in patient_slides[p])])
    nonvi_patients = sorted([p for p in patient_slides if all(s["label"] == 0 for s in patient_slides[p])])
    print(f"Original: {len(vi_patients)} VITUMOR, {len(nonvi_patients)} NONVITUMOR patients")

    # Step 2: Downsample NONVITUMOR to match VITUMOR
    target = len(vi_patients)
    rng = np.random.RandomState(SEED)
    nonvi_sampled = sorted(rng.choice(nonvi_patients, size=target, replace=False))
    print(f"Balanced: {len(vi_patients)} VITUMOR, {len(nonvi_sampled)} NONVITUMOR patients")

    all_patients = sorted(vi_patients + list(nonvi_sampled))
    all_labels = np.array([1 if any(s["label"] == 1 for s in patient_slides[p]) else 0 for p in all_patients])
    vi_sl = sum(len(patient_slides[p]) for p in vi_patients)
    nonvi_sl = sum(len(patient_slides[p]) for p in nonvi_sampled)
    print(f"Slides: {vi_sl} VITUMOR, {nonvi_sl} NONVITUMOR, {vi_sl + nonvi_sl} total")

    # Step 3: 5-fold patient-stratified CV
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(all_patients, all_labels)):
        tv_patients = [all_patients[i] for i in trainval_idx]
        tv_labels = all_labels[trainval_idx]
        rng2 = np.random.RandomState(SEED + fold_idx)
        indices = np.arange(len(tv_patients)); rng2.shuffle(indices)
        n_val = max(1, int(len(tv_patients) * VAL_FRACTION))
        pos_idx = [i for i in indices if tv_labels[i] == 1]
        neg_idx = [i for i in indices if tv_labels[i] == 0]
        n_val_pos = max(1, int(n_val * len(pos_idx) / len(indices)))
        n_val_neg = max(1, n_val - n_val_pos)
        val_indices = pos_idx[:n_val_pos] + neg_idx[:n_val_neg]
        train_indices = pos_idx[n_val_pos:] + neg_idx[n_val_neg:]
        train_pids = set(tv_patients[i] for i in train_indices)
        val_pids = set(tv_patients[i] for i in val_indices)
        test_pids = set(all_patients[i] for i in test_idx)
        def collect(pid_set):
            return [{"slide_path": s["slide_path"], "label": s["label"], "pid": s["pid"]}
                    for pid in sorted(pid_set) for s in patient_slides[pid]]
        split = {"train": collect(train_pids), "val": collect(val_pids), "test": collect(test_pids)}
        with open(os.path.join(OUTPUT_DIR, f"fold_{fold_idx}.json"), "w") as f:
            json.dump(split, f, indent=2)
    print(f"Splits written to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
