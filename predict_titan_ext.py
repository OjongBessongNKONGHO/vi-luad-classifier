"""
External validation inference for TITAN MLP classifier.
Loads trained checkpoints, runs on new .h5 feature files, outputs predictions CSV.

Usage:
    python predict_titan_ext.py \
        --features_dir /path/to/titan_h5_files \
        --checkpoints_dir checkpoints/titan_vi \
        --output_csv predictions/ext_val_titan_vi.csv
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from model_titan import TITANClassifier

import h5py


def load_titan_model(ckpt_path, device, hidden_dim=256):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = TITANClassifier(input_dim=768, hidden_dim=hidden_dim, dropout=0.0).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    temperature = ckpt.get("temperature", 1.0)
    return model, temperature


@torch.no_grad()
def predict_one_slide(model, features, temperature):
    """Returns P(positive) for one slide using sigmoid (binary output)."""
    logits, _ = model(features.unsqueeze(0))  # (1, 1)
    prob = torch.sigmoid(logits / temperature).item()
    return prob


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", required=True,
                        help="Directory with TITAN .h5 feature files")
    parser.add_argument("--checkpoints_dir", required=True,
                        help="Directory with fold_X_seed_Y.pth files")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    device = (torch.device(f"cuda:{args.device}")
              if torch.cuda.is_available() else torch.device("cpu"))

    # Find .h5 files
    h5_files = sorted(glob.glob(os.path.join(args.features_dir, "*.h5")))
    if not h5_files:
        print(f"No .h5 files found in {args.features_dir}")
        return
    print(f"Found {len(h5_files)} slides")

    # Find checkpoints
    ckpt_paths = sorted(glob.glob(os.path.join(args.checkpoints_dir, "fold_*_seed_*.pth")))
    if not ckpt_paths:
        raise SystemExit(f"No checkpoints in {args.checkpoints_dir}")
    print(f"Ensembling {len(ckpt_paths)} checkpoints")

    # Predict
    all_preds = {os.path.basename(h5): [] for h5 in h5_files}

    for ckpt_path in ckpt_paths:
        model, temperature = load_titan_model(ckpt_path, device, args.hidden_dim)
        ckpt_name = os.path.basename(ckpt_path)
        print(f"  Running {ckpt_name} (T={temperature:.3f})...")

        for h5_path in h5_files:
            slide_name = os.path.basename(h5_path)
            try:
                with h5py.File(h5_path, "r") as f:
                    features = torch.tensor(f["features"][:], dtype=torch.float32).to(device)
                prob = predict_one_slide(model, features, temperature)
                all_preds[slide_name].append(prob)
            except Exception as e:
                print(f"    SKIP {slide_name}: {e}")
                all_preds[slide_name].append(np.nan)

    # Aggregate
    rows = []
    for slide_name, probs in all_preds.items():
        valid = [p for p in probs if not np.isnan(p)]
        if valid:
            mean_prob = np.mean(valid)
            rows.append({
                "slide": slide_name.replace(".h5", ""),
                "prob_positive": round(mean_prob, 4),
                "pred_label": int(mean_prob >= 0.5),
                "n_models": len(valid),
            })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    print(f"\nPredictions saved to {args.output_csv} ({len(df)} slides)")

if __name__ == "__main__":
    main()
