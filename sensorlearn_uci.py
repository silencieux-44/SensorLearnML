import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = r"C:\Users\griff\Downloads\human+activity+recognition+using+smartphones\UCI HAR Dataset\UCI HAR Dataset"

DEVICE = torch.device("cpu")
torch.set_num_threads(4)


# ===============================
# DATA LOADING
# ===============================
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


# ===============================
# DATASET
# ===============================
class HARDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ===============================
# MODEL
# ===============================
class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilation):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, 3,
                              padding=dilation,
                              dilation=dilation)
        self.relu = nn.ReLU()
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) \
            if in_ch != out_ch else None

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

        eps = 1e-8
        alpha = beta = gamma = 1.0
        Z = alpha + beta + gamma

        std_t = torch.std(x, dim=2).mean(dim=1)
        std_max = std_t.max().detach() + eps
        S_t = 1.0 - (std_t / std_max)

        p = torch.softmax(x, dim=2)
        H = -(p * torch.log(p + eps)).sum(dim=2).mean(dim=1)

        time_steps = x.size(2)
        H_max = torch.log(torch.tensor(time_steps,
                                       dtype=torch.float32,
                                       device=x.device))
        E_t = 1.0 - (H / (H_max + eps))

        acc = x[:, 0:3, :]
        magnitude = torch.sqrt((acc ** 2).sum(dim=1))
        mean_magnitude = magnitude.mean(dim=1)

        theta = mean_magnitude.mean().detach()
        beta_m = 5.0
        M_t = torch.sigmoid(beta_m * (mean_magnitude - theta))

        R = (alpha * S_t + beta * E_t + gamma * M_t) / Z

        return R

    def forward(self, x):

        R = self.compute_reliability(x)

        x = self.tcn1(x)
        x = self.tcn2(x)
        x = self.tcn3(x)

        x = x.mean(dim=2)
        x = x * R.unsqueeze(1)

        return self.classifier(x)


# ===============================
# TRAIN & EVALUATE
# ===============================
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
    preds, true, reliabilities = [], [], []

    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(DEVICE)
            out = model(Xb)
            R = model.compute_reliability(Xb)

            preds.extend(torch.argmax(out, dim=1).cpu().numpy())
            true.extend(yb.numpy())
            reliabilities.extend(R.cpu().numpy())

    return (accuracy_score(true, preds),
            f1_score(true, preds, average='macro'),
            np.array(reliabilities))


# ===============================
# LOSO WITH VALIDATION
# ===============================
def run_loso_with_validation(data_path):

    os.makedirs("results", exist_ok=True)
    writer = SummaryWriter("runs/HAR_experiment")

    X, y, subjects = load_uci_har(data_path)
    unique_subjects = np.unique(subjects)

    all_acc, all_f1 = [], []
    all_reliabilities = []

    for i, test_subject in enumerate(unique_subjects):

        remaining_subjects = unique_subjects[unique_subjects != test_subject]
        val_subject = remaining_subjects[i % len(remaining_subjects)]
        train_subjects = remaining_subjects[remaining_subjects != val_subject]

        train_idx = np.isin(subjects, train_subjects)
        val_idx = subjects == val_subject
        test_idx = subjects == test_subject

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        mean = X_train.mean(axis=(0, 2), keepdims=True)
        std = X_train.std(axis=(0, 2), keepdims=True)

        X_train = (X_train - mean) / (std + 1e-8)
        X_val = (X_val - mean) / (std + 1e-8)
        X_test = (X_test - mean) / (std + 1e-8)

        train_loader = DataLoader(HARDataset(X_train, y_train),
                                  batch_size=256, shuffle=True)
        val_loader = DataLoader(HARDataset(X_val, y_val),
                                batch_size=256)
        test_loader = DataLoader(HARDataset(X_test, y_test),
                                 batch_size=256)

        model = FastSensorLearn().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        best_val_f1 = 0
        patience = 5
        patience_counter = 0

        for epoch in range(40):
            train(model, train_loader, optimizer, criterion)
            val_acc, val_f1, _ = evaluate(model, val_loader)

            writer.add_scalar(f"Fold_{test_subject}/Val_Accuracy", val_acc, epoch)
            writer.add_scalar(f"Fold_{test_subject}/Val_F1", val_f1, epoch)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model_state = model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                break

        model.load_state_dict(best_model_state)

        acc, f1, reliability_scores = evaluate(model, test_loader)

        all_acc.append(acc)
        all_f1.append(f1)
        all_reliabilities.append((test_subject, reliability_scores))

        print(f"Test Subject {test_subject} → ACC: {acc:.4f}, F1: {f1:.4f}")

    print("\nFINAL RESULTS")
    print("Mean Accuracy:", np.mean(all_acc))
    print("Mean Macro F1:", np.mean(all_f1))

    # ===============================
    # SAVE PLOTS
    # ===============================

    plt.figure()
    plt.plot(unique_subjects, all_acc)
    plt.title("Subject-wise Accuracy")
    plt.xlabel("Subject")
    plt.ylabel("Accuracy")
    plt.savefig("results/subject_accuracy.png", dpi=300)
    plt.close()

    plt.figure()
    plt.plot(unique_subjects, all_f1)
    plt.title("Subject-wise Macro F1")
    plt.xlabel("Subject")
    plt.ylabel("F1 Score")
    plt.savefig("results/subject_f1.png", dpi=300)
    plt.close()

    plt.figure()
    for subject_id, rel_scores in all_reliabilities:
        plt.hist(rel_scores, bins=30, alpha=0.3)
    plt.title("Reliability Distribution (All Subjects)")
    plt.xlabel("Reliability")
    plt.ylabel("Frequency")
    plt.savefig("results/reliability_distribution.png", dpi=300)
    plt.close()

    writer.close()


# ===============================
# MAIN
# ===============================
if __name__ == "__main__":
    run_loso_with_validation(DATA_PATH)