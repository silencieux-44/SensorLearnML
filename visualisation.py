import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Your per-subject data ──────────────────────────────────────
subjects = list(range(1, 31))

pytorch_acc = [
    0.9078, 0.9603, 0.9238, 0.8707, 0.9040,
    0.8615, 0.9123, 0.9288, 0.8299, 0.6973,
    0.9146, 0.9219, 0.9694, 0.7554, 0.8659,
    0.7842, 0.9103, 0.9231, 0.9000, 0.9576,
    0.9338, 0.9813, 0.9435, 0.9738, 0.8484,
    0.9286, 0.9149, 0.9110, 0.9331, 0.9269
]

sklearn_acc = [
    0.9020, 0.9272, 0.9208, 0.9369, 0.8411,
    0.8431, 0.8669, 0.8826, 0.8333, 0.7347,
    0.8892, 0.8781, 0.9602, 0.7988, 0.8293,
    0.6858, 0.9212, 0.9588, 0.8611, 0.9492,
    0.9118, 0.9688, 0.9301, 0.9843, 0.8509,
    0.9133, 0.9335, 0.8979, 0.9157, 0.9008
]

weka_classifiers = {
    'Naive Bayes': 0.294,
    'J48 Decision Tree': 0.633,
    'Random Forest\n(held-out)': 0.8899,
    'SVM/SMO': 0.9541,
    'SensorLearn\n(claimed)': 0.958
}

noise_labels = ['Clean', 'σ=0.1g', 'σ=0.2g', 'σ=0.3g', 'Drift', 'Artifact']
noise_acc    = [0.8875, 0.7493, 0.7349, 0.7233, 0.8876, 0.8703]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('SensorLearn — Full Analysis Dashboard', fontsize=15, fontweight='bold', y=1.01)

# ── Plot 1: Per-subject accuracy both runs ─────────────────────
ax1 = axes[0, 0]
x = np.arange(len(subjects))
ax1.bar(x - 0.2, pytorch_acc, 0.38, label='PyTorch LOSO', color='steelblue', alpha=0.85)
ax1.bar(x + 0.2, sklearn_acc, 0.38, label='Sklearn Sim', color='darkorange', alpha=0.85)
ax1.axhline(0.958, color='red', linestyle='--', linewidth=1.5, label='Paper claimed (95.8%)')
ax1.axhline(np.mean(pytorch_acc), color='steelblue', linestyle=':', linewidth=1.2, label=f'PyTorch mean ({np.mean(pytorch_acc):.3f})')
ax1.axhline(np.mean(sklearn_acc), color='darkorange', linestyle=':', linewidth=1.2, label=f'Sklearn mean ({np.mean(sklearn_acc):.3f})')
ax1.set_xlabel('Subject')
ax1.set_ylabel('Accuracy')
ax1.set_title('Per-Subject LOSO Accuracy vs Paper Claim')
ax1.set_xticks(x)
ax1.set_xticklabels(subjects, fontsize=7)
ax1.set_ylim(0.5, 1.05)
ax1.legend(fontsize=7)
ax1.grid(axis='y', alpha=0.3)

# ── Plot 2: Boxplot comparison ─────────────────────────────────
ax2 = axes[0, 1]
bp = ax2.boxplot(
    [pytorch_acc, sklearn_acc],
    labels=['PyTorch LOSO', 'Sklearn Sim'],
    patch_artist=True,
    medianprops=dict(color='black', linewidth=2)
)
bp['boxes'][0].set_facecolor('steelblue')
bp['boxes'][0].set_alpha(0.7)
bp['boxes'][1].set_facecolor('darkorange')
bp['boxes'][1].set_alpha(0.7)
ax2.axhline(0.958, color='red', linestyle='--', linewidth=1.5, label='Paper claimed (95.8%)')
ax2.set_ylabel('Accuracy')
ax2.set_title('Accuracy Distribution Across 30 Subjects')
ax2.legend(fontsize=8)
ax2.grid(axis='y', alpha=0.3)
for i, data in enumerate([pytorch_acc, sklearn_acc], 1):
    ax2.annotate(f'mean={np.mean(data):.3f}\nstd={np.std(data):.3f}',
                 xy=(i, np.mean(data)), xytext=(i + 0.25, np.mean(data)),
                 fontsize=8, color='black')

# ── Plot 3: Weka classifiers vs SensorLearn ────────────────────
ax3 = axes[1, 0]
names = list(weka_classifiers.keys())
vals  = list(weka_classifiers.values())
colors = ['#d9534f', '#d9534f', '#f0ad4e', '#5bc0de', '#5cb85c']
bars = ax3.barh(names, vals, color=colors, alpha=0.85, edgecolor='white')
ax3.axvline(0.958, color='green', linestyle='--', linewidth=1.5, label='SensorLearn claimed')
ax3.axvline(np.mean(pytorch_acc), color='steelblue', linestyle=':', linewidth=1.5, label=f'PyTorch mean ({np.mean(pytorch_acc):.3f})')
for bar, val in zip(bars, vals):
    ax3.text(val + 0.005, bar.get_y() + bar.get_height()/2,
             f'{val:.1%}', va='center', fontsize=9)
ax3.set_xlabel('Accuracy')
ax3.set_title('Weka Classifiers vs SensorLearn (Held-Out Test)')
ax3.set_xlim(0, 1.08)
ax3.legend(fontsize=8)
ax3.grid(axis='x', alpha=0.3)

# ── Plot 4: Robustness under noise ─────────────────────────────
ax4 = axes[1, 1]
colors_noise = ['steelblue', '#d9534f', '#d9534f', '#d9534f', '#f0ad4e', '#f0ad4e']
bars4 = ax4.bar(noise_labels, noise_acc, color=colors_noise, alpha=0.85, edgecolor='white')
ax4.axhline(0.958, color='green', linestyle='--', linewidth=1.5, label='Paper claimed (95.8%)')
ax4.axhline(np.mean(pytorch_acc), color='steelblue', linestyle=':', linewidth=1.5, label=f'LOSO mean ({np.mean(pytorch_acc):.3f})')
for bar, val in zip(bars4, noise_acc):
    ax4.text(bar.get_x() + bar.get_width()/2, val + 0.008,
             f'{val:.1%}', ha='center', fontsize=9, fontweight='bold')
ax4.set_ylabel('Accuracy')
ax4.set_title('Accuracy Under Noise Degradation Conditions')
ax4.set_ylim(0.5, 1.05)
ax4.legend(fontsize=8)
ax4.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('sensorlearn_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved as sensorlearn_analysis.png")