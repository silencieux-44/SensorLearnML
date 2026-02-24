import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = r"C:\Users\griff\Downloads\human+activity+recognition+using+smartphones\UCI HAR Dataset\UCI HAR Dataset"

DEVICE = torch.device("cpu")
torch.set_num_threads(4)


def load_uci_har(data_path):

    def load_split(split):
        inertial_dir = os.path.join(data_path, split, "Inertial Signals")

        files = [
            f"body_acc_x_{split}.txt",
            f"body_acc_y_{split}.txt",
            f"body_acc_z_{split}.txt",
            f"body_gyro_x_{split}.txt",
            f"body_gyro_y_{split}.txt",
            f"body_gyro_z_{split}.txt"
        ]

        signals = [np.loadtxt(os.path.join(inertial_dir, f)) for f in files]
        X = np.stack(signals, axis=1)

        y = np.loadtxt(os.path.join(data_path, split, f"y_{split}.txt")).astype(int) - 1
        s = np.loadtxt(os.path.join(data_path, split, f"subject_{split}.txt")).astype(int)

        return X, y, s

    X_train, y_train, s_train = load_split("train")
    X_test, y_test, s_test = load_split("test")

    X = np.vstack([X_train, X_test])
    y = np.hstack([y_train, y_test])
    subjects = np.hstack([s_train, s_test])

    print("Total Subjects:", len(np.unique(subjects)))
    return X, y, subjects



class HARDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]



class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilation):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, 3, padding=dilation, dilation=dilation)
        self.relu = nn.ReLU()
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        out = self.relu(self.conv(x))
        res = x if self.downsample is None else self.downsample(x)
        return out + res


class FastSensorLearn(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.tcn1 = TemporalBlock(6, 32, 1)
        self.tcn2 = TemporalBlock(32, 32, 2)
        self.tcn3 = TemporalBlock(32, 64, 4)
        self.classifier = nn.Linear(64, num_classes)

    def compute_reliability(self, x):
        var = torch.var(x, dim=2).mean(dim=1)
        return torch.sigmoid(var)

    def forward(self, x):
        R = self.compute_reliability(x)
        x = self.tcn1(x)
        x = self.tcn2(x)
        x = self.tcn3(x)
        x = x.mean(dim=2)
        x = x * R.unsqueeze(1)
        return self.classifier(x)


def train(model, loader, optimizer, criterion):
    model.train()
    for Xb, yb in loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(Xb), yb)
        loss.backward()
        optimizer.step()


def evaluate(model, loader):
    model.eval()
    preds, true = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            out = model(Xb.to(DEVICE))
            preds.extend(torch.argmax(out, dim=1).cpu().numpy())
            true.extend(yb.numpy())
    return accuracy_score(true, preds), f1_score(true, preds, average='macro')



def add_gaussian_noise(X, sigma):
    return X + np.random.normal(0, sigma, X.shape)

def add_linear_drift(X, drift_rate=0.01):
    n_samples, n_channels, n_timesteps = X.shape
    drift = np.linspace(0, drift_rate, n_timesteps)
    return X + drift.reshape(1,1,-1)

def add_motion_artifact(X, amplitude=3.0):
    X_mod = X.copy()
    n_samples, n_channels, n_timesteps = X.shape
    for i in range(n_samples):
        t = np.random.randint(0, n_timesteps-2)
        X_mod[i, :, t:t+2] += amplitude * np.random.choice([-1,1])
    return X_mod


def robustness_test(model, X_test, y_test):

    print("\n===== ROBUSTNESS EVALUATION =====")

    for sigma in [0.1, 0.2, 0.3]:
        X_noisy = add_gaussian_noise(X_test, sigma)
        loader = DataLoader(HARDataset(X_noisy, y_test), batch_size=128)
        acc, f1 = evaluate(model, loader)
        print(f"Gaussian Noise σ={sigma} → ACC: {acc:.4f}, F1: {f1:.4f}")

    X_drift = add_linear_drift(X_test)
    loader = DataLoader(HARDataset(X_drift, y_test), batch_size=128)
    acc, f1 = evaluate(model, loader)
    print(f"Linear Drift → ACC: {acc:.4f}, F1: {f1:.4f}")

    X_art = add_motion_artifact(X_test)
    loader = DataLoader(HARDataset(X_art, y_test), batch_size=128)
    acc, f1 = evaluate(model, loader)
    print(f"Motion Artifact → ACC: {acc:.4f}, F1: {f1:.4f}")



def compute_model_size(model):
    total_params = sum(p.numel() for p in model.parameters())
    return total_params * 4 / 1024  # KB


def profile_inference(model):

    model.eval()
    sample = torch.randn(1, 6, 128).to(DEVICE)

    for _ in range(20):
        model(sample)

    start = time.perf_counter()
    for _ in range(200):
        model(sample)
    end = time.perf_counter()

    avg_time = (end - start) / 200 * 1000

    print("\n===== COMPUTATIONAL EFFICIENCY =====")
    print(f"CPU Inference Time: {avg_time:.3f} ms")

    arm_estimate = avg_time * 2.5
    print(f"Estimated ARM Cortex-A53 Time: {arm_estimate:.3f} ms")

    print(f"Model Size: {compute_model_size(model):.1f} KB")

    if arm_estimate < 64:
        print("Real-time Safe (<64ms window)")
    else:
        print("Not Real-time Safe")



def run_loso(data_path):

    X, y, subjects = load_uci_har(data_path)
    unique_subjects = np.unique(subjects)

    all_acc, all_f1 = [], []

    for i, test_subject in enumerate(unique_subjects):

        train_idx = subjects != test_subject
        test_idx = subjects == test_subject

        X_train = X[train_idx]
        X_test = X[test_idx]

        # Per-fold normalization
        mean = X_train.mean(axis=(0,2), keepdims=True)
        std = X_train.std(axis=(0,2), keepdims=True)

        X_train = (X_train - mean) / (std + 1e-8)
        X_test = (X_test - mean) / (std + 1e-8)

        train_loader = DataLoader(HARDataset(X_train, y[train_idx]), batch_size=128, shuffle=True)
        test_loader = DataLoader(HARDataset(X_test, y[test_idx]), batch_size=128)

        model = FastSensorLearn().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(30):
            train(model, train_loader, optimizer, criterion)

        acc, f1 = evaluate(model, test_loader)

        print(f"Subject {test_subject} → ACC: {acc:.4f}, F1: {f1:.4f}")

        all_acc.append(acc)
        all_f1.append(f1)

        # Run robustness + efficiency once
        if i == 0:
            robustness_test(model, X_test, y[test_idx])
            profile_inference(model)

    print("\nFINAL RESULTS")
    print("Mean Accuracy:", np.mean(all_acc))
    print("Mean Macro F1:", np.mean(all_f1))


# =====================================================

if __name__ == "__main__":
    run_loso(DATA_PATH)