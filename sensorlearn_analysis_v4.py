#!/usr/bin/env python3


import os, time, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from scipy.stats import entropy as scipy_entropy, skew, kurtosis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tqdm import tqdm

warnings.filterwarnings("ignore")


DATA_PATH   = r"C:\Users\Devad\Downloads\human+activity+recognition+using+smartphones\UCI HAR Dataset\UCI HAR Dataset"
DEVICE      = torch.device("cpu")
BATCH       = 512
MAX_EPOCHS  = 20
PATIENCE    = 4
LSTM_EPOCHS = 10
LSTM_HIDDEN = 64
LSTM_LAYERS = 1

ACTIVITY_NAMES  = ["WALKING", "WALK UP", "WALK DOWN", "SITTING", "STANDING", "LAYING"]
ACTIVITY_COLORS = ["#e63946", "#f4a261", "#2a9d8f", "#457b9d", "#6a4c93", "#f1c40f"]
FS = 50

print(f"PyTorch device: {DEVICE}")
torch.set_num_threads(4)


# ── DATA LOADING ──────────────────────────────────────────────────────────────
def load_uci_har(path):
    print("Loading UCI HAR raw inertial signals ...")
    def _split(name):
        d  = os.path.join(path, name, "Inertial Signals")
        fs = [f"body_acc_x_{name}.txt",  f"body_acc_y_{name}.txt",
              f"body_acc_z_{name}.txt",  f"body_gyro_x_{name}.txt",
              f"body_gyro_y_{name}.txt", f"body_gyro_z_{name}.txt"]
        X  = np.stack([np.loadtxt(os.path.join(d, f)) for f in fs], axis=1).astype(np.float32)
        y  = np.loadtxt(os.path.join(path, name, f"y_{name}.txt")).astype(int) - 1
        s  = np.loadtxt(os.path.join(path, name, f"subject_{name}.txt")).astype(int)
        return X, y, s
    Xa, ya, sa = _split("train")
    Xb, yb, sb = _split("test")
    X = np.vstack([Xa, Xb]); y = np.hstack([ya, yb]); s = np.hstack([sa, sb])
    print(f"  {len(y)} windows | {len(np.unique(s))} subjects | shape {X.shape}\n")
    return X, y, s


def _freq_band_energy(sig, fs, low, high):
    fft_vals = np.abs(np.fft.rfft(sig)) ** 2
    freqs    = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    mask     = (freqs >= low) & (freqs < high)
    return fft_vals[mask].sum() if mask.any() else 0.0


def build_feature_names():
    ch_names   = ["acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z"]
    time_stats = ["mean","std","var","min","max","range","median","mav",
                  "rms","skew","kurtosis","zcr","peak_rate","mean_abs_diff",
                  "autocorr_lag1","autocorr_lag5"]
    freq_stats = ["spec_energy","dom_freq","spec_entropy",
                  "band_0_2Hz","band_2_5Hz","band_5_25Hz"]
    names = []
    for ch in ch_names:
        for t in time_stats: names.append(f"{ch}_{t}")
        for f in freq_stats:  names.append(f"{ch}_{f}")
    for i in range(6):
        for j in range(i+1, 6):
            names.append(f"corr_{ch_names[i]}_{ch_names[j]}")
    for m in ["acc_mag","gyro_mag"]:
        for s in ["mean","std","max","rms"]: names.append(f"{m}_{s}")
    names += ["jerk_mean_abs", "jerk_std"]
    return names


def extract_features(X):
    n, n_ch, n_samp = X.shape
    all_feats = []
    for w in tqdm(range(n), desc="Extracting features", ncols=65, leave=False):
        row  = []
        sigs = [X[w, c, :] for c in range(n_ch)]
        for sig in sigs:
            row += [np.mean(sig), np.std(sig), np.var(sig),
                    np.min(sig),  np.max(sig),  np.max(sig) - np.min(sig),
                    np.median(sig), np.mean(np.abs(sig)),
                    np.sqrt(np.mean(sig**2)),
                    float(skew(sig)), float(kurtosis(sig)),
                    np.sum(np.diff(np.sign(sig)) != 0) / n_samp,
                    np.sum((sig[1:-1] > sig[:-2]) & (sig[1:-1] > sig[2:])) / n_samp,
                    np.mean(np.abs(np.diff(sig))),
                    np.corrcoef(sig[:-1], sig[1:])[0, 1],
                    np.corrcoef(sig[:-5], sig[5:])[0, 1]]
            fft_mag = np.abs(np.fft.rfft(sig))
            freqs   = np.fft.rfftfreq(n_samp, d=1.0 / FS)
            psd     = fft_mag**2; psd = psd / (psd.sum() + 1e-10)
            row += [np.sum(fft_mag[:10]**2),
                    freqs[np.argmax(fft_mag[1:]) + 1],
                    -np.sum(psd * np.log(psd + 1e-10)),
                    _freq_band_energy(sig, FS, 0,  2),
                    _freq_band_energy(sig, FS, 2,  5),
                    _freq_band_energy(sig, FS, 5, 25)]
        for i in range(n_ch):
            for j in range(i + 1, n_ch):
                c = np.corrcoef(sigs[i], sigs[j])[0, 1]
                row.append(0.0 if np.isnan(c) else c)
        acc_mag  = np.sqrt(sigs[0]**2 + sigs[1]**2 + sigs[2]**2)
        gyro_mag = np.sqrt(sigs[3]**2 + sigs[4]**2 + sigs[5]**2)
        for mag in [acc_mag, gyro_mag]:
            row += [np.mean(mag), np.std(mag), np.max(mag),
                    np.sqrt(np.mean(mag**2))]
        jerk = np.diff(acc_mag)
        row += [np.mean(np.abs(jerk)), np.std(jerk)]
        all_feats.append(row)
    return np.array(all_feats, dtype=np.float32)


def compute_reliability(X, alpha=1.0, beta=1.0, gamma=1.0):
    n, acc = X.shape[0], X[:, :3, :]
    var = np.var(X, axis=(1, 2))
    S   = 1.0 - var / (np.max(var) + 1e-8)
    H   = np.zeros(n)
    for w in range(n):
        ents = []
        for c in range(6):
            h, _ = np.histogram(X[w, c, :], bins=10, density=True)
            ents.append(scipy_entropy(h + 1e-10))
        H[w] = np.mean(ents)
    E   = 1.0 - H / (np.max(H) + 1e-8)
    mag = np.sqrt(np.sum(acc**2, axis=1)).mean(axis=1)
    M   = 1.0 / (1.0 + np.exp(-(mag - np.median(mag))))
    return (alpha * S + beta * E + gamma * M) / (alpha + beta + gamma)


def run_sensorlearn_loso(features, y, subjects, r_scores):
    unique_subj = np.unique(subjects)
    all_acc, all_f1, per_subject_preds = [], [], {}
    all_true, all_pred = [], []
    last_clf = None
    print("\nRunning SensorLearn LOSO ...")
    for subj in tqdm(unique_subj, desc="SensorLearn LOSO", ncols=65):
        tr, te = subjects != subj, subjects == subj
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(features[tr])
        Xte = scaler.transform(features[te])
        w   = np.clip(r_scores[tr], 0.05, 1.0)
        clf = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=1,
                                   n_jobs=-1, random_state=42)
        clf.fit(Xtr, y[tr], sample_weight=w)
        preds = clf.predict(Xte)
        all_acc.append(accuracy_score(y[te], preds))
        all_f1.append(f1_score(y[te], preds, average="macro", zero_division=0))
        per_subject_preds[int(subj)] = (y[te].copy(), preds.copy())
        all_true.extend(y[te].tolist())
        all_pred.extend(preds.tolist())
        last_clf = clf
    return (np.mean(all_acc), np.std(all_acc),
            np.mean(all_f1),  np.std(all_f1),
            all_acc, all_f1, per_subject_preds,
            np.array(all_true), np.array(all_pred), last_clf)


class HARDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y.astype(np.int64))
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(6,  32, 5, padding=2), nn.BatchNorm1d(32),  nn.ReLU(True),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64),  nn.ReLU(True),
            nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64),  nn.ReLU(True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
    def forward(self, x): return self.fc(self.net(x).squeeze(2))


class LightLSTM(nn.Module):
    def __init__(self, input_size=6, hidden=LSTM_HIDDEN,
                 num_layers=LSTM_LAYERS, num_classes=6):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers=num_layers,
                            batch_first=True, dropout=0.0)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )
    def forward(self, x):
        out, _ = self.lstm(x.permute(0, 2, 1))
        return self.fc(out[:, -1, :])


def train_model(model, tr_loader, te_loader, max_epochs, patience):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt   = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1e-3, steps_per_epoch=len(tr_loader),
        epochs=max_epochs, pct_start=0.2, div_factor=10, final_div_factor=100)
    best_acc, wait, best_sd = 0.0, 0, None
    for _ in range(max_epochs):
        model.train()
        for Xb, yb in tr_loader:
            opt.zero_grad(set_to_none=True)
            criterion(model(Xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for Xb, yb in te_loader:
                pred = model(Xb).argmax(1)
                correct += (pred == yb).sum().item(); total += len(yb)
        acc = correct / total
        if acc > best_acc:
            best_acc = acc
            best_sd  = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(best_sd)
    return model


def _eval_model(model, te_loader):
    model.eval()
    preds, true = [], []
    with torch.no_grad():
        for Xb, yb in te_loader:
            preds.extend(model(Xb).argmax(1).tolist())
            true.extend(yb.tolist())
    return np.array(true), np.array(preds)


def _loso_nn(X_raw, y, subjects, model_fn, epochs, patience, label):
    unique_subj = np.unique(subjects)
    all_acc, all_f1, per_subject_preds = [], [], {}
    all_true, all_pred = [], []
    print(f"\nRunning {label} LOSO ...")
    for subj in tqdm(unique_subj, desc=f"{label} LOSO", ncols=65):
        tr, te = subjects != subj, subjects == subj
        Xtr, Xte = X_raw[tr], X_raw[te]
        mu  = Xtr.mean(axis=(0, 2), keepdims=True)
        sig = Xtr.std(axis=(0, 2),  keepdims=True) + 1e-8
        Xtr = (Xtr - mu) / sig;  Xte = (Xte - mu) / sig
        tr_loader = DataLoader(HARDataset(Xtr, y[tr]),
                               batch_size=BATCH, shuffle=True,  num_workers=0)
        te_loader = DataLoader(HARDataset(Xte, y[te]),
                               batch_size=BATCH, shuffle=False, num_workers=0)
        model = train_model(model_fn(), tr_loader, te_loader, epochs, patience)
        true, preds = _eval_model(model, te_loader)
        all_acc.append(accuracy_score(true, preds))
        all_f1.append(f1_score(true, preds, average="macro", zero_division=0))
        per_subject_preds[int(subj)] = (true, preds)
        all_true.extend(true.tolist())
        all_pred.extend(preds.tolist())
    return (np.mean(all_acc), np.std(all_acc),
            np.mean(all_f1),  np.std(all_f1),
            all_acc, all_f1, per_subject_preds,
            np.array(all_true), np.array(all_pred))


def run_cnn_loso(X_raw, y, subjects):
    return _loso_nn(X_raw, y, subjects, lambda: BaselineCNN(),
                    MAX_EPOCHS, PATIENCE, "CNN Baseline")


def run_lstm_loso(X_raw, y, subjects):
    return _loso_nn(X_raw, y, subjects, lambda: LightLSTM(),
                    LSTM_EPOCHS, PATIENCE, "LSTM Baseline")


def _dark_ax(ax, grid_axis="y"):
    ax.set_facecolor("#1a1d27")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333344")
    if grid_axis:
        ax.grid(axis=grid_axis, alpha=0.15, zorder=0)


def plot_summary(sl_stats, cnn_stats, lstm_stats):
    sl_acc,  sl_std,  sl_f1,  sl_f1s,  sl_accs  = sl_stats[:5]
    cnn_acc, cnn_std, cnn_f1, cnn_f1s, cnn_accs = cnn_stats[:5]
    lm_acc,  lm_std,  lm_f1,  lm_f1s,  lm_accs  = lstm_stats[:5]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
    fig.patch.set_facecolor("#0f1117")
    for ax in (ax1, ax2): _dark_ax(ax)

    labels     = ["SensorLearn\n(ET)", "CNN", "LSTM"]
    accs       = [sl_acc,  cnn_acc, lm_acc]
    stds       = [sl_std,  cnn_std, lm_std]
    f1s        = [sl_f1,   cnn_f1,  lm_f1]
    f1ss       = [sl_f1s,  cnn_f1s, lm_f1s]
    bar_colors = ["#2a9d8f", "#e63946", "#f4a261"]
    x = np.arange(3)

    b1 = ax1.bar(x - 0.18, accs, 0.30, yerr=stds, capsize=5,
                 color=bar_colors, alpha=0.9, label="Accuracy", zorder=3)
    b2 = ax1.bar(x + 0.18, f1s,  0.30, yerr=f1ss, capsize=5,
                 color=bar_colors, alpha=0.5, label="Macro F1",
                 zorder=3, hatch="//")
    for bar, v in zip(b1, accs):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.016,
                 f"{v:.3f}", ha="center", fontsize=8, color="white", fontweight="bold")
    for bar, v in zip(b2, f1s):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.016,
                 f"{v:.3f}", ha="center", fontsize=8, color="#aaaaaa")
    ax1.axhline(0.958, color="#f1c40f", ls="--", lw=1.2, label="Paper (0.958)", zorder=4)
    ax1.axhline(0.900, color="#aaffaa", ls=":",  lw=1.2, label="Target (0.90)",  zorder=4)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, color="white", fontsize=9)
    ax1.set_ylim(0.45, 1.08); ax1.set_ylabel("Score", color="white", fontsize=10)
    ax1.set_title("Overall Accuracy & Macro F1 (LOSO)", color="white",
                  fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8, loc="lower right", facecolor="#1a1d27",
               labelcolor="white", framealpha=0.8)

    ns = len(sl_accs); xs = np.arange(ns); w = 0.25
    ax2.bar(xs - w, sl_accs,  w, color="#2a9d8f", alpha=0.85, label="SensorLearn", zorder=3)
    ax2.bar(xs,     cnn_accs, w, color="#e63946", alpha=0.85, label="CNN",         zorder=3)
    ax2.bar(xs + w, lm_accs,  w, color="#f4a261", alpha=0.85, label="LSTM",        zorder=3)
    for accs_, col in [(sl_accs,"#2a9d8f"),(cnn_accs,"#e63946"),(lm_accs,"#f4a261")]:
        ax2.axhline(np.mean(accs_), color=col, ls="--", lw=0.9, alpha=0.6)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(i+1) for i in range(ns)], color="white", fontsize=6.5)
    ax2.set_ylim(0.4, 1.05)
    ax2.set_ylabel("Accuracy", color="white", fontsize=10)
    ax2.set_xlabel("Subject ID", color="white", fontsize=10)
    ax2.set_title("Per-Subject Accuracy", color="white", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8, loc="lower right", facecolor="#1a1d27",
               labelcolor="white", framealpha=0.8)

    plt.tight_layout(pad=2.0)
    plt.savefig("fig1_summary.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print("Saved: fig1_summary.png")


def plot_reliability(r_scores, y, subjects):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor("#0f1117")
    fig.suptitle("Reliability Score Analysis", color="white",
                 fontsize=13, fontweight="bold", y=1.02)
    for ax in axes: _dark_ax(ax, grid_axis=None)

    ax = axes[0]
    for cls in range(6):
        vals = r_scores[y == cls]
        ax.hist(vals, bins=30, alpha=0.6, color=ACTIVITY_COLORS[cls],
                label=ACTIVITY_NAMES[cls], density=True)
    ax.set_xlabel("Reliability Score", color="white", fontsize=9)
    ax.set_ylabel("Density", color="white", fontsize=9)
    ax.set_title("Score Distribution\nby Activity Class", color="white",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, facecolor="#1a1d27", labelcolor="white",
              framealpha=0.8, loc="upper left")
    ax.grid(alpha=0.15)

    ax = axes[1]
    unique_subj = np.unique(subjects)
    means  = [r_scores[subjects == s].mean() for s in unique_subj]
    stds   = [r_scores[subjects == s].std()  for s in unique_subj]
    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(unique_subj)))
    ax.bar(np.arange(len(unique_subj)), means, yerr=stds,
           color=colors, capsize=3, alpha=0.9, zorder=3)
    ax.axhline(np.mean(r_scores), color="#f1c40f", ls="--", lw=1.2,
               label=f"Overall mean = {np.mean(r_scores):.3f}", zorder=4)
    ax.set_xticks(np.arange(len(unique_subj)))
    ax.set_xticklabels([str(s) for s in unique_subj], color="white", fontsize=6.5)
    ax.set_xlabel("Subject ID", color="white", fontsize=9)
    ax.set_ylabel("Mean Reliability", color="white", fontsize=9)
    ax.set_title("Mean Reliability\nper Subject", color="white",
                 fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, facecolor="#1a1d27", labelcolor="white", framealpha=0.8)
    ax.grid(axis="y", alpha=0.15, zorder=0)

    ax = axes[2]
    data_by_class = [r_scores[y == cls] for cls in range(6)]
    bp = ax.boxplot(data_by_class, patch_artist=True,
                    medianprops=dict(color="white", linewidth=2),
                    whiskerprops=dict(color="#888899"),
                    capprops=dict(color="#888899"),
                    flierprops=dict(marker=".", color="#888899", markersize=2, alpha=0.5))
    for patch, col in zip(bp["boxes"], ACTIVITY_COLORS):
        patch.set_facecolor(col); patch.set_alpha(0.75)
    ax.set_xticks(np.arange(1, 7))
    ax.set_xticklabels(ACTIVITY_NAMES, color="white", fontsize=7, rotation=15)
    ax.set_ylabel("Reliability Score", color="white", fontsize=9)
    ax.set_title("Reliability Box-Plot\nby Activity", color="white",
                 fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.15)

    plt.tight_layout(pad=2.5)
    plt.savefig("fig2_reliability.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print("Saved: fig2_reliability.png")


def _draw_strips(ax, preds_dict, label, label_color):
    unique_subj = sorted(preds_dict.keys())
    ROW_H, GAP  = 0.8, 0.4
    y_cursor, y_ticks, y_labels = 0.0, [], []
    for subj in unique_subj:
        true, pred = preds_dict[subj]
        n_w = len(true)
        for w in range(n_w):
            x0, x1 = w / n_w, (w + 1) / n_w
            ax.add_patch(plt.Rectangle((x0, y_cursor), x1-x0, ROW_H,
                                       color=ACTIVITY_COLORS[true[w]], linewidth=0))
            if pred[w] != true[w]:
                ax.plot((x0+x1)/2, y_cursor+ROW_H/2, "x", color="white",
                        markersize=2.2, markeredgewidth=0.7, zorder=5)
        acc = accuracy_score(true, pred)
        ax.text(1.002, y_cursor+ROW_H/2, f"{acc:.2f}", va="center", ha="left",
                fontsize=5.5, color=label_color)
        y_ticks.append(y_cursor+ROW_H/2); y_labels.append(f"S{subj:02d}")
        y_cursor += ROW_H + GAP
    ax.set_xlim(0, 1); ax.set_ylim(-GAP/2, y_cursor)
    ax.set_yticks(y_ticks); ax.set_yticklabels(y_labels, color="white", fontsize=6.5)
    ax.set_xlabel("Window index (relative)", color="white", fontsize=9)
    ax.set_title(f"{label}  [ colour = true activity | X = wrong ]",
                 color="white", fontsize=10, fontweight="bold")
    ax.tick_params(axis="x", colors="white")
    ax.spines[:].set_color("#333344")


def plot_strips(sl_preds, cnn_preds, lstm_preds):
    fig, axes = plt.subplots(1, 3, figsize=(22, 10), sharey=False)
    fig.patch.set_facecolor("#0f1117")
    fig.suptitle("Window Classification Strips — per Subject",
                 color="white", fontsize=12, fontweight="bold")
    for ax in axes: ax.set_facecolor("#0f1117")
    _draw_strips(axes[0], sl_preds,   "SensorLearn (ET)", "#2a9d8f")
    _draw_strips(axes[1], cnn_preds,  "CNN Baseline",     "#e63946")
    _draw_strips(axes[2], lstm_preds, "LSTM Baseline",    "#f4a261")
    patches = [mpatches.Patch(color=ACTIVITY_COLORS[i], label=ACTIVITY_NAMES[i])
               for i in range(6)]
    patches.append(mpatches.Patch(color="white", label="X = wrong prediction"))
    fig.legend(handles=patches, loc="lower center", ncol=7,
               fontsize=8, facecolor="#1a1d27", labelcolor="white",
               framealpha=0.9, edgecolor="#444455", bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(pad=2.0)
    plt.savefig("fig3_strips.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print("Saved: fig3_strips.png")


def plot_confusion(sl_true, sl_pred, cnn_true, cnn_pred, lstm_true, lstm_pred):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.patch.set_facecolor("#0f1117")
    fig.suptitle("Confusion Matrices — Aggregated Across All LOSO Folds",
                 color="white", fontsize=12, fontweight="bold")

    triples = [
        (sl_true,   sl_pred,   "SensorLearn (ET)"),
        (cnn_true,  cnn_pred,  "CNN Baseline"),
        (lstm_true, lstm_pred, "LSTM Baseline"),
    ]
    short = ["WAL", "W-UP", "W-DN", "SIT", "STD", "LAY"]

    for ax, (true, pred, title) in zip(axes, triples):
        cm      = confusion_matrix(true, pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_facecolor("#1a1d27")
        for i in range(6):
            for j in range(6):
                val = cm_norm[i, j]; raw = cm[i, j]
                col = "white" if val > 0.55 else "#cccccc"
                ax.text(j, i, f"{val:.2f}\n({raw})",
                        ha="center", va="center", fontsize=7, color=col)
        ax.set_xticks(range(6)); ax.set_xticklabels(short, color="white", fontsize=8)
        ax.set_yticks(range(6)); ax.set_yticklabels(short, color="white", fontsize=8)
        ax.set_xlabel("Predicted", color="white", fontsize=9)
        ax.set_ylabel("True",      color="white", fontsize=9)
        ax.set_title(f"{title}\nAcc = {accuracy_score(true, pred):.3f}",
                     color="white", fontsize=10, fontweight="bold")
        ax.spines[:].set_color("#333344")
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.yaxis.set_tick_params(color="white")
        plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")

    plt.tight_layout(pad=2.5)
    plt.savefig("fig4_confusion.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print("Saved: fig4_confusion.png")


def plot_feature_importance(clf, feature_names):
    importances = clf.feature_importances_
    idx         = np.argsort(importances)[::-1][:30]
    top_imp     = importances[idx]
    top_names   = [feature_names[i] for i in idx]

    def _bar_color(name):
        if "acc_mag" in name or "gyro_mag" in name: return "#f1c40f"
        if "jerk"    in name: return "#e63946"
        if "gyro"    in name: return "#6a4c93"
        if "corr_"   in name: return "#2a9d8f"
        return "#457b9d"

    colors = [_bar_color(n) for n in top_names]

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("#0f1117")
    _dark_ax(ax, grid_axis="x")

    ys = np.arange(30)
    ax.barh(ys, top_imp[::-1], color=colors[::-1], alpha=0.88, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels(top_names[::-1], color="white", fontsize=7.5)
    ax.set_xlabel("Feature Importance (mean decrease in impurity)",
                  color="white", fontsize=10)
    ax.set_title("Top-30 Feature Importances — SensorLearn ExtraTrees (last LOSO fold)",
                 color="white", fontsize=11, fontweight="bold")

    legend_items = [
        mpatches.Patch(color="#457b9d", label="acc_* (body acc channels)"),
        mpatches.Patch(color="#6a4c93", label="gyro_* (gyro channels)"),
        mpatches.Patch(color="#2a9d8f", label="corr_* (inter-channel)"),
        mpatches.Patch(color="#f1c40f", label="magnitude signals"),
        mpatches.Patch(color="#e63946", label="jerk signals"),
    ]
    ax.legend(handles=legend_items, fontsize=8, loc="lower right",
              facecolor="#1a1d27", labelcolor="white", framealpha=0.85)

    plt.tight_layout(pad=2.0)
    plt.savefig("fig5_importance.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print("Saved: fig5_importance.png")


def plot_tsne(features, y):
    print("  Running t-SNE (may take ~2-4 min on CPU) ...")
    N      = len(y)
    n_plot = min(3000, N)
    rng    = np.random.default_rng(42)
    idx    = rng.choice(N, n_plot, replace=False)
    X_sub  = features[idx]; y_sub = y[idx]

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X_sub)
    tsne   = TSNE(n_components=2, perplexity=40, max_iter=800,
              random_state=42, n_jobs=-1)
    emb    = tsne.fit_transform(X_sc)

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")
    ax.spines[:].set_color("#333344")
    ax.tick_params(colors="white")

    for cls in range(6):
        mask = y_sub == cls
        ax.scatter(emb[mask, 0], emb[mask, 1],
                   c=ACTIVITY_COLORS[cls], label=ACTIVITY_NAMES[cls],
                   s=8, alpha=0.65, linewidths=0)

    ax.set_title(f"t-SNE of Feature Matrix  (n={n_plot} windows sampled)",
                 color="white", fontsize=12, fontweight="bold")
    ax.set_xlabel("t-SNE dim 1", color="white", fontsize=10)
    ax.set_ylabel("t-SNE dim 2", color="white", fontsize=10)
    ax.legend(fontsize=9, markerscale=2.5, facecolor="#1a1d27",
              labelcolor="white", framealpha=0.9, loc="best")

    plt.tight_layout(pad=2.0)
    plt.savefig("fig6_tsne.png", dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print("Saved: fig6_tsne.png")


if __name__ == "__main__":
    print("=" * 62)
    print("  SensorLearn (ET)  |  CNN Baseline  |  LSTM Baseline")
    print("  UCI HAR — Leave-One-Subject-Out Cross-Validation")
    print("=" * 62)

    t_start = time.time()

    X_raw, y, subjects = load_uci_har(DATA_PATH)

    print("Extracting enriched features (~3-5 min) ...")
    t0         = time.time()
    features   = extract_features(X_raw)
    feat_names = build_feature_names()
    print(f"  Done in {(time.time()-t0)/60:.1f} min  |  feature matrix {features.shape}")

    print("Computing reliability scores ...")
    r_scores = compute_reliability(X_raw)
    print(f"  Mean={r_scores.mean():.3f}  [{r_scores.min():.3f}, {r_scores.max():.3f}]\n")

    sl_out = run_sensorlearn_loso(features, y, subjects, r_scores)
    (sl_acc, sl_std, sl_f1, sl_f1s,
     sl_accs, sl_f1s_l, sl_preds,
     sl_true_all, sl_pred_all, last_clf) = sl_out

    cnn_out = run_cnn_loso(X_raw, y, subjects)
    (cnn_acc, cnn_std, cnn_f1, cnn_f1s,
     cnn_accs, cnn_f1s_l, cnn_preds,
     cnn_true_all, cnn_pred_all) = cnn_out

    lstm_out = run_lstm_loso(X_raw, y, subjects)
    (lm_acc, lm_std, lm_f1, lm_f1s,
     lm_accs, lm_f1s_l, lstm_preds,
     lstm_true_all, lstm_pred_all) = lstm_out

    total = (time.time() - t_start) / 60
    print(f"\nTotal wall-clock time: {total:.1f} minutes")
    print("\n" + "=" * 62)
    print("  FINAL RESULTS")
    print("=" * 62)
    print(f"{'Model':<35} {'Accuracy':>12}  {'Macro F1':>10}")
    print("-" * 62)
    print(f"{'SensorLearn (reliability ET)':<35} "
          f"{sl_acc:.4f}+/-{sl_std:.3f}  {sl_f1:.4f}+/-{sl_f1s:.3f}")
    print(f"{'CNN Baseline':<35} "
          f"{cnn_acc:.4f}+/-{cnn_std:.3f}  {cnn_f1:.4f}+/-{cnn_f1s:.3f}")
    print(f"{'LSTM Baseline (h=64, 1L, 10ep)':<35} "
          f"{lm_acc:.4f}+/-{lm_std:.3f}  {lm_f1:.4f}+/-{lm_f1s:.3f}")
    print(f"{'Paper claimed SensorLearn':<35} {'0.9580':>12}  {'0.9550':>10}")
    print("-" * 62)
    print(f"\n  SensorLearn vs CNN   : {sl_acc-cnn_acc:+.4f}")
    print(f"  SensorLearn vs LSTM  : {sl_acc-lm_acc:+.4f}")
    print(f"  Target >=0.90 (SL)   : {'YES' if sl_acc >= 0.90 else f'NO — reached {sl_acc:.4f}'}")

    print("\nGenerating all visualisations (no popups — check .png files) ...")
    sl_stats   = (sl_acc,  sl_std,  sl_f1,  sl_f1s,  sl_accs,  sl_f1s_l)
    cnn_stats  = (cnn_acc, cnn_std, cnn_f1, cnn_f1s, cnn_accs, cnn_f1s_l)
    lstm_stats = (lm_acc,  lm_std,  lm_f1,  lm_f1s,  lm_accs,  lm_f1s_l)

    plot_summary(sl_stats, cnn_stats, lstm_stats)
    plot_reliability(r_scores, y, subjects)
    plot_strips(sl_preds, cnn_preds, lstm_preds)
    plot_confusion(sl_true_all, sl_pred_all,
                   cnn_true_all, cnn_pred_all,
                   lstm_true_all, lstm_pred_all)
    plot_feature_importance(last_clf, feat_names)
    plot_tsne(features, y)

    print("\nAll done! 6 figures saved in your current folder:")
    for name in ["fig1_summary","fig2_reliability","fig3_strips",
                 "fig4_confusion","fig5_importance","fig6_tsne"]:
        print(f"  {name}.png")