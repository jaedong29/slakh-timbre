import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim

from models.timbre_cnn import TimbreCNN

CLASS_NAMES = ["bass", "drums", "guitar", "piano", "strings", "other"]


class PatchDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    DEVICE = get_device()
    print("Using device:", DEVICE)

    X = np.load("dataset/X.npy")
    y = np.load("dataset/y.npy")
    track_ids = np.load("dataset/track_ids.npy")

    print("Loaded:", X.shape, y.shape, track_ids.shape)

    unique = np.unique(track_ids)
    train_ids = unique[::2]
    val_ids = unique[1::2]

    train_mask = np.isin(track_ids, train_ids)
    val_mask = np.isin(track_ids, val_ids)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    print("Train frames:", X_train.shape[0], "Val frames:", X_val.shape[0])

    train_loader = DataLoader(PatchDataset(X_train, y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(PatchDataset(X_val, y_val), batch_size=64, shuffle=False)

    model = TimbreCNN(num_classes=len(CLASS_NAMES)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimz = optim.Adam(model.parameters(), lr=1e-3)

    EPOCHS = 20
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # ---- Train ----
        model.train()
        total_loss, total_acc = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimz.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimz.step()

            total_loss += loss.item() * len(xb)
            total_acc += (logits.argmax(1) == yb).sum().item()

        train_loss = total_loss / len(train_loader.dataset)
        train_acc = total_acc / len(train_loader.dataset)

        # ---- Validate ----
        model.eval()
        val_loss_sum, val_acc_sum = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits, _ = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += loss.item() * len(xb)
                val_acc_sum += (logits.argmax(1) == yb).sum().item()

        val_loss = val_loss_sum / len(val_loader.dataset)
        val_acc = val_acc_sum / len(val_loader.dataset)

        print(f"[Epoch {epoch:02d}] "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "dataset/timbre_cnn_slakh_best.pt")

    print("Training done. Best val_acc:", best_val_acc)


if __name__ == "__main__":
    main()
