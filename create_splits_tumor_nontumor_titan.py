import csv, json, os
from collections import defaultdict
import numpy as np
from sklearn.model_selection import StratifiedKFold

LABEL_FILE = "/restricted/projectnb/luadfrp/VI_LUAD_Project_Medaihack/hackathon_label.txt"
FEATURE_DIRS = [
    f"/restricted/projectnb/luadfrp/trident_output/nlst_batch{i}_7x/20x_256px_0px_overlap/slide_features_titan"
    for i in range(1, 10)
]
OUTPUT_DIR = os.path.expanduser("~/vi-experiment/splits_titan_tumor_nontumor")
N_FOLDS = 5; SEED = 42; VAL_FRACTION = 0.15

def find_feature_path(slide_name):
    for d in FEATURE_DIRS:
        path = os.path.join(d, f"{slide_name}.h5")
        if os.path.exists(path):
            return path
    return None

def main():
    slides = []
    with open(LABEL_FILE) as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            row = [field.strip().strip('"') for field in row]
            pid, filename, vi_label = row[1], row[2].replace(".svs", ""), row[3]
            if vi_label in ("VITUMOR", "NONVITUMOR"):
                label = 1
            elif vi_label == "NONTUMOR":
                label = 0
            else:
                continue
            feature_path = find_feature_path(filename)
            if feature_path is None:
                continue
            slides.append({"slide_id": filename, "patient_id": pid, "label": label, "feature_path": feature_path})

    print(f"TITAN: {len(slides)} slides ({sum(s['label']==1 for s in slides)} TUMOR / {sum(s['label']==0 for s in slides)} NONTUMOR)")
    patient_slides = defaultdict(list)
    for s in slides:
        patient_slides[s["patient_id"]].append(s)
    patients = sorted(patient_slides.keys())
    patient_labels = np.array([1 if any(s["label"]==1 for s in patient_slides[p]) else 0 for p in patients])
    print(f"{len(patients)} patients ({(patient_labels==1).sum()} TUMOR / {(patient_labels==0).sum()} NONTUMOR)")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(patients, patient_labels)):
        tv_patients = [patients[i] for i in trainval_idx]
        tv_labels = patient_labels[trainval_idx]
        rng = np.random.RandomState(SEED + fold_idx)
        indices = np.arange(len(tv_patients)); rng.shuffle(indices)
        n_val = max(1, int(len(tv_patients) * VAL_FRACTION))
        pos_idx = [i for i in indices if tv_labels[i]==1]
        neg_idx = [i for i in indices if tv_labels[i]==0]
        n_val_pos = max(1, int(n_val * len(pos_idx) / len(indices)))
        n_val_neg = max(1, n_val - n_val_pos)
        val_indices = pos_idx[:n_val_pos] + neg_idx[:n_val_neg]
        train_indices = pos_idx[n_val_pos:] + neg_idx[n_val_neg:]
        train_pids = set(tv_patients[i] for i in train_indices)
        val_pids = set(tv_patients[i] for i in val_indices)
        test_pids = set(patients[i] for i in test_idx)
        def collect(pid_set):
            return [{"slide_id": s["slide_id"], "patient_id": s["patient_id"], "label": s["label"], "feature_path": s["feature_path"]}
                    for pid in sorted(pid_set) for s in patient_slides[pid]]
        split = {"train": collect(train_pids), "val": collect(val_pids), "test": collect(test_pids)}
        with open(os.path.join(OUTPUT_DIR, f"fold_{fold_idx}.json"), "w") as f:
            json.dump(split, f, indent=2)
    print(f"Splits written to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
