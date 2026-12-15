"""
External validation inference for ABMIL (CONCH v1.5 / UNI v2).
Loads trained checkpoints, runs on new .h5 feature files, outputs predictions CSV.
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from model_abmil import ABMIL
from dataset import build_adjacency

import h5py
from torch_geometric.data import Data, Batch
import torch_geometric.transforms as T


def load_abmil_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    model = ABMIL(
        input_dim=args.get("input_dim", 768),
        hidden_dim=args.get("emb_dim", 256),
        dropout=0.0,
        num_classes=2,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    temperature = ckpt.get("temperature", 1.0)
    return model, temperature


def load_slide_h5(h5_path):
    with h5py.File(h5_path, "r") as f:
        features = torch.from_numpy(f["features"][:]).float()
        coords = torch.from_numpy(f["coords"][:]).long()
    edge_index = build_adjacency(coords)
    data = Data(x=features, edge_index=edge_index, node_coords=coords)
    transform = T.ToSparseTensor(remove_edge_index=False)
    data = transform(data)
    return data


@torch.no_grad()
def predict_one_slide(model, data, temperature, device):
    batch = Batch.from_data_list([data])
    batch = batch.to(device)
    logits = model(batch)
    probs = F.softmax(logits / temperature, dim=1)
    return float(probs[0, 1].cpu())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--checkpoints_dir", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    device = (torch.device(f"cuda:{args.device}")
              if torch.cuda.is_available() else torch.device("cpu"))

    h5_files = sorted(glob.glob(os.path.join(args.features_dir, "*.h5")))
    if not h5_files:
        print(f"No .h5 files found in {args.features_dir}")
        return
    print(f"Found {len(h5_files)} slides")

    ckpt_paths = sorted(glob.glob(os.path.join(args.checkpoints_dir, "fold_*_seed_*.pth")))
    if not ckpt_paths:
        ckpt_paths = sorted(glob.glob(os.path.join(args.checkpoints_dir, "fold_*.pth")))
    if not ckpt_paths:
        raise SystemExit(f"No checkpoints in {args.checkpoints_dir}")
    print(f"Ensembling {len(ckpt_paths)} checkpoints")

    all_preds = {os.path.basename(h5): [] for h5 in h5_files}

    for ckpt_path in ckpt_paths:
        model, temperature = load_abmil_model(ckpt_path, device)
        ckpt_name = os.path.basename(ckpt_path)
        print(f"  Running {ckpt_name} (T={temperature:.3f})...")

        for h5_path in h5_files:
            slide_name = os.path.basename(h5_path)
            try:
                data = load_slide_h5(h5_path)
                prob = predict_one_slide(model, data, temperature, device)
                all_preds[slide_name].append(prob)
            except Exception as e:
                print(f"    SKIP {slide_name}: {e}")
                all_preds[slide_name].append(np.nan)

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
