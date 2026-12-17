"""
External validation inference for ABMIL -- standalone, no torch_geometric needed.
Single-slide inference: softmax over all patches, sum pooling.
"""
import argparse, glob, json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py


class ABMIL(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=256, dropout=0.25, num_classes=2):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.attention_V = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh())
        self.attention_U = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.Sigmoid())
        self.attention_w = nn.Linear(hidden_dim // 2, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes))

    def forward_single(self, x):
        """Single-slide forward: x is (N_patches, input_dim)."""
        h = self.projection(x)
        V = self.attention_V(h)
        U = self.attention_U(h)
        attn_logits = self.attention_w(V * U).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=0)
        weighted = h * attn_weights.unsqueeze(-1)
        slide_emb = weighted.sum(dim=0, keepdim=True)
        return self.classifier(slide_emb)


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt["args"]
    model = ABMIL(
        input_dim=args.get("input_dim", 768),
        hidden_dim=args.get("emb_dim", 256),
        dropout=0.0, num_classes=2).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    temperature = ckpt.get("temperature", 1.0)
    return model, temperature


@torch.no_grad()
def predict_one_slide(model, features, temperature, device):
    features = features.to(device)
    logits = model.forward_single(features)
    probs = F.softmax(logits / temperature, dim=1)
    return float(probs[0, 0].cpu()), float(probs[0, 1].cpu())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--checkpoints_dir", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    device = (torch.device(f"cuda:{args.device}")
              if torch.cuda.is_available() else torch.device("cpu"))

    h5_files = sorted(glob.glob(os.path.join(args.features_dir, "*.h5")))
    if not h5_files:
        print(f"No .h5 files in {args.features_dir}")
        return
    print(f"Found {len(h5_files)} slides")

    ckpt_paths = sorted(glob.glob(os.path.join(args.checkpoints_dir, "fold_*_seed_*.pth")))
    if not ckpt_paths:
        ckpt_paths = sorted(glob.glob(os.path.join(args.checkpoints_dir, "fold_*.pth")))
    if not ckpt_paths:
        raise SystemExit(f"No checkpoints in {args.checkpoints_dir}")
    print(f"Ensembling {len(ckpt_paths)} checkpoints")

    all_probs = {os.path.basename(h5): [] for h5 in h5_files}

    for ckpt_path in ckpt_paths:
        model, temperature = load_model(ckpt_path, device)
        ckpt_name = os.path.basename(ckpt_path)
        print(f"  {ckpt_name} (T={temperature:.3f})")

        for h5_path in h5_files:
            slide_name = os.path.basename(h5_path)
            try:
                with h5py.File(h5_path, "r") as f:
                    features = torch.from_numpy(f["features"][:]).float()
                p0, p1 = predict_one_slide(model, features, temperature, device)
                all_probs[slide_name].append((p0, p1))
            except Exception as e:
                print(f"    SKIP {slide_name}: {e}")

    records = []
    for slide_name, prob_pairs in all_probs.items():
        if prob_pairs:
            mean_p0 = float(np.mean([p[0] for p in prob_pairs]))
            mean_p1 = float(np.mean([p[1] for p in prob_pairs]))
            records.append({
                "filename": slide_name,
                "slide_path": os.path.join(args.features_dir, slide_name),
                "prob_nonvi": mean_p0,
                "prob_vi": mean_p1,
                "pred_label": int(mean_p1 >= 0.5),
                "n_models": len(prob_pairs),
            })

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(records, f, indent=2)
    print(f"\nSaved {len(records)} predictions to {args.output_json}")


if __name__ == "__main__":
    main()
