import pickle
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
#  Configuration  
# ══════════════════════════════════════════════════════════════════════════════
DATA_PATH        = 'data.pickle'
MODEL_PATH       = 'model.p'

# Model architecture
HIDDEN_SIZE      = 128
NUM_LAYERS       = 2
DROPOUT          = 0.3

# Training
BATCH_SIZE       = 32
EPOCHS           = 80
LR               = 3e-4
WEIGHT_DECAY     = 1e-4
LABEL_SMOOTHING  = 0.05     # 0 = off; 0.05-0.15 helps generalisation
GRAD_CLIP        = 1.0      # max gradient norm
ACCUM_STEPS      = 1        # gradient accumulation steps (increase for tiny batches)

# Schedule
WARMUP_EPOCHS    = 5        # linear LR warm-up before cosine decay

# Early stopping
PATIENCE         = 15       # stop if no val improvement for this many epochs
MIN_DELTA        = 1e-4     # minimum improvement counted as "better"

# Data
TEST_SIZE        = 0.20     # fraction held out for validation
MIN_SAMPLES      = 2        # drop classes with fewer than this many sequences
RANDOM_SEED      = 42

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# ══════════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────────────────────────────────────

class FingerspellDataset(Dataset):
    def __init__(self, sequences, labels):
        self.X = [torch.tensor(s, dtype=torch.float32) for s in sequences]
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
#  Model
# ─────────────────────────────────────────────────────────────────────────────

class FingerspellLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm    = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)          # (B, T, H*2)
        out    = self.norm(out)
        out    = out.mean(dim=1)       # mean-pool over time
        out    = self.dropout(out)
        return self.fc(out)            # (B, C)

    # ── Incremental inference (real-time, one frame at a time) ────────────
    def init_hidden(self, batch_size: int = 1):
        h = torch.zeros(self.lstm.num_layers * 2, batch_size, self.lstm.hidden_size)
        return h, torch.zeros_like(h)

    def step(self, frame, hidden):
        """frame: (1,1,features); returns logits (1,C) and new hidden."""
        out, hidden = self.lstm(frame, hidden)
        logits = self.fc(self.dropout(self.norm(out[:, -1, :])))
        return logits, hidden


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path: str):
    with open(path, 'rb') as f:
        d = pickle.load(f)

    seqs   = np.asarray(d['data'],   dtype=np.float32)
    labels = np.asarray(d['labels'])

    if seqs.ndim != 3:
        raise ValueError(
            f"Expected 3-D array (samples, seq_len, features) in '{path}'. "
            "Run create_dataset.py first."
        )
    if len(seqs) != len(labels):
        raise ValueError(f"Data/label length mismatch: {len(seqs)} vs {len(labels)}.")

    seq_len    = int(d.get('seq_len',    seqs.shape[1]))
    n_features = int(d.get('n_features', seqs.shape[2]))
    return seqs, labels, seq_len, n_features


def filter_rare(seqs, labels, min_samples: int):
    counts = Counter(labels)
    mask   = np.array([counts[l] >= min_samples for l in labels])
    removed = {str(l): int(c) for l, c in counts.items() if c < min_samples}
    return seqs[mask], labels[mask], removed


def make_weighted_sampler(labels_encoded: np.ndarray) -> WeightedRandomSampler:
    """Over-sample minority classes so every class is equally likely per batch."""
    counts      = np.bincount(labels_encoded)
    class_w     = 1.0 / np.where(counts == 0, 1, counts)
    sample_w    = torch.tensor([class_w[y] for y in labels_encoded], dtype=torch.float)
    return WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)


def accuracy(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total   += y.size(0)
    model.train()
    return correct / total if total else 0.0


def get_all_preds(model: nn.Module, loader: DataLoader, device: str):
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for x, y in loader:
            all_preds.append(model(x.to(device)).argmax(1).cpu())
            all_true.append(y)
    model.train()
    return torch.cat(all_preds).numpy(), torch.cat(all_true).numpy()


def make_lr_lambda(warmup: int, total: int):
    """Linear warmup then cosine decay."""
    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        progress = (epoch - warmup) / max(total - warmup, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    return lr_lambda


def scale_sequences(seqs, scaler: StandardScaler):
    return [scaler.transform(s) for s in seqs]


# ─────────────────────────────────────────────────────────────────────────────
#  Plotting  (matplotlib isolated so training works even without a display)
# ─────────────────────────────────────────────────────────────────────────────

def save_curves(losses, train_accs, val_accs, out='training_curves.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    epochs = range(1, len(losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, losses, color='steelblue')
    ax1.set(xlabel='Epoch', ylabel='Loss', title='Training Loss')
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in train_accs], label='Train')
    ax2.plot(epochs, [a * 100 for a in val_accs],   label='Val')
    ax2.set(xlabel='Epoch', ylabel='Accuracy (%)', title='Learning Curves')
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Learning curves  → {out}")


def save_confusion_matrix(y_true, y_pred, class_names, out='confusion_matrix.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    cm   = confusion_matrix(y_true, y_pred)
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    n    = len(class_names)
    size = max(6, n * 0.55)
    fig, ax = plt.subplots(figsize=(size, size))
    disp = ConfusionMatrixDisplay(confusion_matrix=norm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap='Blues', values_format='.2f')
    ax.set_title('Normalised Confusion Matrix')
    plt.xticks(rotation=45, ha='right', fontsize=max(6, 10 - n // 8))
    plt.yticks(fontsize=max(6, 10 - n // 8))
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Confusion matrix → {out}")


def print_per_class_report(y_true, y_pred, class_names):
    from sklearn.metrics import classification_report
    print("\n── Per-class report ─────────────────────────────────────────")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print(f"\n{'═'*60}")
    print("  SIGN LANGUAGE LSTM TRAINER")
    print(f"{'═'*60}")
    print(f"  Device : {DEVICE}")
    print(f"  Data   : {DATA_PATH}")
    print(f"  Output : {MODEL_PATH}\n")

    # ── 1. Load & filter ──────────────────────────────────────────────────
    seqs, raw_labels, seq_len, n_features = load_data(DATA_PATH)
    print(f"  Loaded {len(seqs)} sequences  |  seq_len={seq_len}  features={n_features}")
    print(f"  Class distribution: {dict(Counter(raw_labels))}\n")

    seqs, raw_labels, removed = filter_rare(seqs, raw_labels, MIN_SAMPLES)
    if removed:
        print(f"  Dropped rare classes (<{MIN_SAMPLES} seqs): {removed}\n")

    if len(np.unique(raw_labels)) < 2:
        raise ValueError("Need at least 2 classes after filtering.")

    # ── 2. Encode labels ──────────────────────────────────────────────────
    le             = LabelEncoder()
    encoded        = le.fit_transform(raw_labels)
    num_classes    = len(le.classes_)
    class_names    = le.classes_.tolist()
    print(f"  Classes ({num_classes}): {class_names}\n")

    # ── 3. Train/val split ────────────────────────────────────────────────
    x_tr_raw, x_val_raw, y_tr, y_val = train_test_split(
        seqs, encoded,
        test_size=TEST_SIZE,
        stratify=encoded,
        random_state=RANDOM_SEED,
    )

    # ── 4. Normalise (fit on training frames only) ────────────────────────
    scaler = StandardScaler()
    scaler.fit(np.vstack(x_tr_raw))

    x_tr  = scale_sequences(x_tr_raw,  scaler)
    x_val = scale_sequences(x_val_raw, scaler)

    train_ds = FingerspellDataset(x_tr,  y_tr)
    val_ds   = FingerspellDataset(x_val, y_val)

    sampler      = make_weighted_sampler(y_tr)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)

    # ── 5. Build model ────────────────────────────────────────────────────
    model = FingerspellLSTM(
        n_features, HIDDEN_SIZE, NUM_LAYERS, num_classes, DROPOUT
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {n_params:,}\n")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lr_lambda=make_lr_lambda(WARMUP_EPOCHS, EPOCHS)
    )

    # ── 6. Training loop ──────────────────────────────────────────────────
    train_accs, val_accs, losses = [], [], []

    best_val   = 0.0
    best_state = None
    no_improve = 0

    print(f"  {'Epoch':>6}  {'Loss':>8}  {'Train':>7}  {'Val':>7}  {'LR':>9}  {'Best':>7}")
    print("  " + "─" * 52)

    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        optimiser.zero_grad()

        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss  = criterion(model(x), y) / ACCUM_STEPS
            loss.backward()
            epoch_loss += loss.item() * ACCUM_STEPS * x.size(0)

            if (step + 1) % ACCUM_STEPS == 0:
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimiser.step()
                optimiser.zero_grad()

        scheduler.step()

        avg_loss = epoch_loss / len(train_ds)
        t_acc    = accuracy(model, train_loader, DEVICE)
        v_acc    = accuracy(model, val_loader,   DEVICE)
        cur_lr   = scheduler.get_last_lr()[0]

        train_accs.append(t_acc)
        val_accs.append(v_acc)
        losses.append(avg_loss)

        # ── Early stopping ────────────────────────────────────────────────
        if v_acc > best_val + MIN_DELTA:
            best_val   = v_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            marker     = " ✓"
        else:
            no_improve += 1
            marker     = ""

        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - t_start
            eta     = elapsed / epoch * (EPOCHS - epoch)
            print(
                f"  {epoch:>6}  {avg_loss:>8.4f}  {t_acc*100:>6.1f}%"
                f"  {v_acc*100:>6.1f}%  {cur_lr:>9.2e}  {best_val*100:>6.1f}%{marker}"
                f"  (ETA {eta/60:.1f}m)"
            )

        if no_improve >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs).")
            break

    # ── 7. Restore best weights ───────────────────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n  Best val accuracy: {best_val*100:.2f}%  (restored)")

    # ── 8. Final evaluation ───────────────────────────────────────────────
    y_pred, y_true = get_all_preds(model, val_loader, DEVICE)
    print_per_class_report(y_true, y_pred, class_names)

    # ── 9. Save checkpoint ────────────────────────────────────────────────
    torch.save({
        'model_state':  model.state_dict(),
        'model_config': {
            'input_size':  n_features,
            'hidden_size': HIDDEN_SIZE,
            'num_layers':  NUM_LAYERS,
            'num_classes': num_classes,
            'dropout':     DROPOUT,
        },
        'label_encoder':   le,
        'scaler':          scaler,
        'seq_len':         seq_len,
        'classes':         class_names,
        'removed_classes': removed,
        'best_val_acc':    best_val,
    }, MODEL_PATH)
    print(f"\n  Checkpoint saved → {MODEL_PATH}")

    # ── 10. Plots ─────────────────────────────────────────────────────────
    save_curves(losses, train_accs, val_accs)
    save_confusion_matrix(y_true, y_pred, class_names)

    print(f"\n  Total training time: {(time.time()-t_start)/60:.1f} min")
    print(f"{'═'*60}\n")
