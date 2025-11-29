import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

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

    unique = np.unique(track_ids)
    val_ids = unique[1::2]
    val_mask = np.isin(track_ids, val_ids)

    X_val, y_val = X[val_mask], y[val_mask]
    print("Val frames:", X_val.shape[0])

    val_loader = DataLoader(PatchDataset(X_val, y_val), batch_size=128, shuffle=False)

    model = TimbreCNN(num_classes=len(CLASS_NAMES)).to(DEVICE)
    state = torch.load("dataset/timbre_cnn_slakh_best.pt", map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    all_emb, all_pred, all_true = [], [], []

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(DEVICE)
            logits, emb = model(xb)
            pred = logits.argmax(1)

            all_emb.append(emb.cpu().numpy())
            all_pred.append(pred.cpu().numpy())
            all_true.append(yb.numpy())

    all_emb = np.concatenate(all_emb, axis=0)
    all_pred = np.concatenate(all_pred, axis=0)
    all_true = np.concatenate(all_true, axis=0)

    print("Embeddings shape:", all_emb.shape)

    # ---- Confusion Matrix ----
    cm = confusion_matrix(all_true, all_pred, labels=list(range(len(CLASS_NAMES))))
    print("=== Confusion Matrix (val) ===")
    print(cm)
    print("\n=== Classification Report (val) ===")
    print(classification_report(all_true, all_pred, target_names=CLASS_NAMES))

    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Slakh TimbreCNN Confusion Matrix (val)")
    plt.tight_layout()
    os.makedirs("dataset", exist_ok=True)
    plt.savefig("dataset/confusion_matrix_slakh_val.png", dpi=200)
    plt.close(fig)

    # ---- PCA / T-SNE ----
    max_points = min(2000, all_emb.shape[0])
    idx = np.random.choice(all_emb.shape[0], size=max_points, replace=False)
    emb_sample = all_emb[idx]
    y_sample = all_true[idx]

    # PCA
    pca = PCA(n_components=2)
    emb_pca = pca.fit_transform(emb_sample)

    plt.figure(figsize=(6, 5))
    for i, name in enumerate(CLASS_NAMES):
        m = (y_sample == i)
        plt.scatter(emb_pca[m, 0], emb_pca[m, 1], s=6, alpha=0.6, label=name)
    plt.legend(markerscale=1.5)
    plt.title("Slakh Timbre Embeddings (PCA, val sample)")
    plt.tight_layout()
    plt.savefig("dataset/embeddings_pca_slakh_val.png", dpi=200)
    plt.close()
    print("Saved PCA plot.")

    # T-SNE
    try:
        tsne = TSNE(
            n_components=2,
            init="pca",
            perplexity=30,
            random_state=0,
        )
        emb_tsne = tsne.fit_transform(emb_sample)

        plt.figure(figsize=(6, 5))
        for i, name in enumerate(CLASS_NAMES):
            m = (y_sample == i)
            plt.scatter(emb_tsne[m, 0], emb_tsne[m, 1], s=6, alpha=0.6, label=name)
        plt.legend(markerscale=1.5)
        plt.title("Slakh Timbre Embeddings (T-SNE, val sample)")
        plt.tight_layout()
        plt.savefig("dataset/embeddings_tsne_slakh_val.png", dpi=200)
        plt.close()
        print("Saved T-SNE plot.")
    except Exception as e:
        print("T-SNE 중 에러 발생, PCA만 사용합니다:", e)


if __name__ == "__main__":
    main()
