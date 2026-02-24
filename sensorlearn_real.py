import os
import numpy as np
from scipy.stats import entropy as scipy_entropy
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

DATA_PATH = r"C:\Users\griff\Downloads\human+activity+recognition+using+smartphones\UCI HAR Dataset\UCI HAR Dataset"

ACTIVITY_NAMES = {
    0: "WALKING",
    1: "WALKING_UPSTAIRS",
    2: "WALKING_DOWNSTAIRS",
    3: "SITTING",
    4: "STANDING",
    5: "LAYING"
}

def load_uci_har(data_path):
    print("Loading UCI HAR raw inertial signals...")

    def load_split(split):
        inertial_dir = os.path.join(data_path, split, "Inertial Signals")
        files = [
            f"body_acc_x_{split}.txt",
            f"body_acc_y_{split}.txt",
            f"body_acc_z_{split}.txt",
            f"body_gyro_x_{split}.txt",
            f"body_gyro_y_{split}.txt",
            f"body_gyro_z_{split}.txt",
        ]
        signals = [np.loadtxt(os.path.join(inertial_dir, f)) for f in files]
        X = np.stack(signals, axis=1)  # shape: (n_windows, 6_channels, 128_samples)
        y = np.loadtxt(os.path.join(data_path, split, f"y_{split}.txt")).astype(int) - 1
        s = np.loadtxt(os.path.join(data_path, split, f"subject_{split}.txt")).astype(int)
        return X, y, s

    X_train, y_train, s_train = load_split("train")
    X_test,  y_test,  s_test  = load_split("test")

    X        = np.vstack([X_train, X_test])
    y        = np.hstack([y_train, y_test])
    subjects = np.hstack([s_train, s_test])

    print(f"  Total windows : {len(y)}")
    print(f"  Total subjects: {len(np.unique(subjects))}")
    print(f"  Signal shape  : {X.shape}  (windows x channels x samples)\n")
    return X, y, subjects


def extract_features(X):
    """
    X shape: (n_windows, 6_channels, 128_samples)
    Returns: (n_windows, 72_features)
    """
    n_windows, n_channels, n_samples = X.shape
    features = []

    for w in range(n_windows):
        window_feats = []
        for c in range(n_channels):
            sig = X[w, c, :]
            hist, _ = np.histogram(sig, bins=10, density=True)
            hist = hist + 1e-10  # avoid log(0)

            window_feats.extend([
                np.mean(sig),                          # mean
                np.std(sig),                           # std deviation
                np.var(sig),                           # variance
                np.min(sig),                           # minimum
                np.max(sig),                           # maximum
                np.max(sig) - np.min(sig),             # range
                np.median(sig),                        # median
                np.sum(np.abs(np.fft.rfft(sig)[:10])), # spectral energy (top 10 freq)
                np.mean(np.abs(sig)),                  # mean absolute value
                np.sqrt(np.mean(sig**2)),              # RMS
                scipy_entropy(hist),                   # Shannon entropy
                np.mean(np.abs(np.diff(sig))),         # mean absolute difference
            ])
        features.append(window_feats)

    return np.array(features)



def compute_reliability(X, alpha=1.0, beta=1.0, gamma=1.0):
    """
    X shape: (n_windows, 6_channels, 128_samples)
    Returns: reliability scores (n_windows,)
    """
    n_windows = X.shape[0]
    acc_channels = X[:, :3, :]  # first 3 channels are accelerometer

    # --- Signal Stability (Sₜ) ---
    var_per_window = np.var(X, axis=(1, 2))           # variance across channels+samples
    max_var = np.max(var_per_window) + 1e-8
    S = 1.0 - (var_per_window / max_var)

    # --- Entropy Score (Eₜ) ---
    H = np.zeros(n_windows)
    for w in range(n_windows):
        entropies = []
        for c in range(X.shape[1]):
            sig = X[w, c, :]
            hist, _ = np.histogram(sig, bins=10, density=True)
            hist = hist + 1e-10
            entropies.append(scipy_entropy(hist))
        H[w] = np.mean(entropies)
    H_max = np.max(H) + 1e-8
    E = 1.0 - (H / H_max)

    # --- Movement Magnitude (Mₜ) ---
    acc_magnitude = np.sqrt(np.sum(acc_channels**2, axis=1)).mean(axis=1)
    theta = np.median(acc_magnitude)   # adaptive threshold
    M = 1.0 / (1.0 + np.exp(-1.0 * (acc_magnitude - theta)))  # sigmoid

    # --- Combined reliability score ---
    Z = alpha + beta + gamma
    r = (alpha * S + beta * E + gamma * M) / Z

    return r


def run_loso(X_raw, features, y, subjects, reliability_scores):
    unique_subjects = np.unique(subjects)
    all_acc, all_f1 = [], []

    print("=" * 55)
    print("  LOSO Cross-Validation Results")
    print("=" * 55)
    print(f"  {'Subject':<12} {'Accuracy':>10} {'F1 (macro)':>12} {'Reliability':>13}")
    print("-" * 55)

    for test_subj in unique_subjects:
        train_idx = subjects != test_subj
        test_idx  = subjects == test_subj

        X_train_f = features[train_idx]
        X_test_f  = features[test_idx]
        y_train   = y[train_idx]
        y_test    = y[test_idx]
        r_train   = reliability_scores[train_idx]

        # Normalize features per fold
        scaler = StandardScaler()
        X_train_f = scaler.fit_transform(X_train_f)
        X_test_f  = scaler.transform(X_test_f)

        # Clip reliability to [0.05, 1.0] to avoid zero weights
        sample_weights = np.clip(r_train, 0.05, 1.0)

        # Train RandomForest with reliability as sample weights
        # This is the weighted aggregation step — mirrors SensorLearn's
        # f_final = Σ rₜ·fₜ / Σ rₜ but applied as sklearn sample_weight
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            n_jobs=-1,       # use all CPU cores
            random_state=42
        )
        clf.fit(X_train_f, y_train, sample_weight=sample_weights)

        preds = clf.predict(X_test_f)
        acc = accuracy_score(y_test, preds)
        f1  = f1_score(y_test, preds, average='macro', zero_division=0)
        mean_r = np.mean(reliability_scores[test_idx])

        all_acc.append(acc)
        all_f1.append(f1)

        # Flag hard subjects
        flag = " ← hard" if acc < 0.88 else ""
        print(f"  Subject {test_subj:<5} {acc:>10.4f} {f1:>12.4f} {mean_r:>13.4f}{flag}")

    print("=" * 55)
    mean_acc = np.mean(all_acc)
    std_acc  = np.std(all_acc)
    mean_f1  = np.mean(all_f1)
    std_f1   = np.std(all_f1)

    print(f"\n  Mean Accuracy : {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"  Mean F1 Score : {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"\n  Min Accuracy  : {np.min(all_acc):.4f}  (Subject {unique_subjects[np.argmin(all_acc)]})")
    print(f"  Max Accuracy  : {np.max(all_acc):.4f}  (Subject {unique_subjects[np.argmax(all_acc)]})")

    return mean_acc, std_acc, mean_f1, std_f1, all_acc, all_f1


def run_loso_no_reliability(features, y, subjects):
    unique_subjects = np.unique(subjects)
    all_acc, all_f1 = [], []

    for test_subj in unique_subjects:
        train_idx = subjects != test_subj
        test_idx  = subjects == test_subj

        X_train_f = features[train_idx]
        X_test_f  = features[test_idx]
        y_train   = y[train_idx]
        y_test    = y[test_idx]

        scaler = StandardScaler()
        X_train_f = scaler.fit_transform(X_train_f)
        X_test_f  = scaler.transform(X_test_f)

        # No sample weights — uniform aggregation (ablation baseline)
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            n_jobs=-1,
            random_state=42
        )
        clf.fit(X_train_f, y_train)

        preds = clf.predict(X_test_f)
        all_acc.append(accuracy_score(y_test, preds))
        all_f1.append(f1_score(y_test, preds, average='macro', zero_division=0))

    return np.mean(all_acc), np.std(all_acc), np.mean(all_f1), np.std(all_f1)


if __name__ == "__main__":

    # Step 1 — Load raw signals
    X_raw, y, subjects = load_uci_har(DATA_PATH)

    # Step 2 — Extract features (this takes ~2-3 minutes on CPU)
    print("Extracting features from raw signals (this takes 2-3 mins)...")
    features = extract_features(X_raw)
    print(f"  Feature matrix shape: {features.shape}\n")

    # Step 3 — Compute reliability scores
    print("Computing reliability scores (variance + entropy + magnitude)...")
    r_scores = compute_reliability(X_raw)
    print(f"  Mean reliability : {np.mean(r_scores):.4f}")
    print(f"  Min  reliability : {np.min(r_scores):.4f}")
    print(f"  Max  reliability : {np.max(r_scores):.4f}\n")

    # Step 4 — Run LOSO WITH reliability weights (SensorLearn simulation)
    print("Running LOSO WITH reliability weighting (SensorLearn simulation)...\n")
    acc_r, std_r, f1_r, std_f1_r, all_acc, all_f1 = run_loso(
        X_raw, features, y, subjects, r_scores
    )

    # Step 5 — Run LOSO WITHOUT reliability weights (ablation baseline)
    print("\nRunning LOSO WITHOUT reliability weighting (ablation baseline)...")
    acc_nr, std_nr, f1_nr, std_f1_nr = run_loso_no_reliability(features, y, subjects)

    # Step 6 — Final summary
    print("\n" + "=" * 55)
    print("  FINAL COMPARISON SUMMARY")
    print("=" * 55)
    print(f"  {'Model':<35} {'Accuracy':>10} {'F1':>8}")
    print("-" * 55)
    print(f"  {'SensorLearn Sim (with reliability)':<35} {acc_r:.4f} ± {std_r:.3f}  {f1_r:.4f}")
    print(f"  {'Baseline (no reliability weights)':<35} {acc_nr:.4f} ± {std_nr:.3f}  {f1_nr:.4f}")
    print(f"  {'Your PyTorch lightweight version':<35} {'0.8998':>10}   {'0.9042':>6}")
    print(f"  {'Paper claimed SensorLearn':<35} {'0.9580':>10}   {'0.9550':>6}")
    print("-" * 55)
    improvement = acc_r - acc_nr
    print(f"\n  Reliability module contribution: +{improvement:.4f} ({improvement*100:.2f}%)")
    print(f"  Gap to paper's claim           : {0.958 - acc_r:+.4f} ({(0.958 - acc_r)*100:.2f}%)")
    print("=" * 55)