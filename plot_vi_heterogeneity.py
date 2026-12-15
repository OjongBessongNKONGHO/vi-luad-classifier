import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

PRED_DIR = os.path.expanduser("~/vi-experiment/predictions/abmil_vi_conch")

slides = []
for fold in range(5):
    with open(os.path.join(PRED_DIR, f"fold_{fold}.json")) as f:
        data = json.load(f)
    for entry in data:
        slides.append({'pid': entry['pid'], 'true_label': entry['true_label'], 'prob_vi': entry['prob_vi']})

patients = defaultdict(list)
patient_labels = {}
for s in slides:
    patients[s['pid']].append(s['prob_vi'])
    patient_labels[s['pid']] = s['true_label']

vi_pids = sorted([p for p in patients if patient_labels[p]==1], key=lambda p: max(patients[p]), reverse=True)
nonvi_pids = sorted([p for p in patients if patient_labels[p]==0], key=lambda p: max(patients[p]), reverse=True)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={'height_ratios': [len(vi_pids), len(nonvi_pids)]})

def plot_group(ax, pids, name, color):
    for i, pid in enumerate(pids):
        probs = patients[pid]
        jitter = np.linspace(-0.3, 0.3, len(probs)) if len(probs) > 1 else [0]
        ax.scatter([i+j for j in jitter], probs, c=color, alpha=0.6, s=20)
        ax.scatter([i], [max(probs)], c=color, s=50, edgecolors='black', linewidths=0.5, marker='D')
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylabel('Predicted P(VI)')
    ax.set_title(f'{name} (n={len(pids)}), sorted by max slide prob')
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([])

plot_group(ax1, vi_pids, 'VITUMOR patients', '#c0392b')
plot_group(ax2, nonvi_pids, 'NONVITUMOR patients', '#2980b9')
fig.suptitle('Per-slide VI Probability by Patient (CONCH + ABMIL, patient AUC = 0.666)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.expanduser('~/vi-experiment/vi_heterogeneity_conch.png'), dpi=150, bbox_inches='tight')

vi_missed = sum(1 for p in vi_pids if max(patients[p]) < 0.5)
nonvi_false = sum(1 for p in nonvi_pids if max(patients[p]) >= 0.5)
print(f"VITUMOR: {len(vi_pids)} patients, {vi_missed} missed (max prob < 0.5)")
print(f"NONVITUMOR: {len(nonvi_pids)} patients, {nonvi_false} false alarms (max prob >= 0.5)")
print(f"Multi-slide patients: {sum(1 for p in patients if len(patients[p])>1)}")
print("Saved: ~/vi-experiment/vi_heterogeneity_conch.png")
