import os
import random
from glob import glob
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

from sklearn.metrics import f1_score, confusion_matrix, accuracy_score, roc_auc_score

import matplotlib.pyplot as plt

# =========================
# 1) CONFIG
# =========================
DATA_ROOT = r"drive/My Drive/Colab Notebooks/input/MSTAR"  # <-- CHANGE THIS
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
LR = 1e-4
SEED = 42

# Split ratios for SEEN classes only
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Thresholding for unseen detection:
# We'll AUTO-CALIBRATE threshold tau using seen validation set distribution.
# Desired false-reject-rate on seen validation (e.g., 5%).
SEEN_FALSE_REJECT_RATE = 0.05

# DataLoader workers:
# Keep 0 for maximum stability across Windows/Linux environments.
NUM_WORKERS = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


# =========================
# 2) REPRODUCIBILITY
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed(SEED)


# =========================
# 3) DATASET UTILITIES
# =========================
def list_class_folders(root):
    folders = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    folders.sort()  # IMPORTANT: last folder after sorting is the unseen class
    return folders

def list_images(folder_path):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob(os.path.join(folder_path, f"*{ext}")))
        files.extend(glob(os.path.join(folder_path, f"*{ext.upper()}")))
    files = sorted(list(set(files)))
    return files

def stratified_split(paths_by_class, train_ratio, val_ratio, test_ratio, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    rng = random.Random(seed)

    train, val, test = [], [], []
    for c, paths in paths_by_class.items():
        paths = paths.copy()
        rng.shuffle(paths)
        n = len(paths)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        # remainder goes to test
        train += [(p, c) for p in paths[:n_train]]
        val   += [(p, c) for p in paths[n_train:n_train+n_val]]
        test  += [(p, c) for p in paths[n_train+n_val:]]
    return train, val, test


class ImagePathDataset(Dataset):
    def __init__(self, items, transform=None):
        """
        items: list of (img_path, label) pairs
        """
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, y = self.items[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, y, path


# =========================
# 4) TRANSFORMS
# =========================
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

test_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# =========================
# 5) BUILD DATA SPLITS
# =========================
class_folders = list_class_folders(DATA_ROOT)
assert len(class_folders) == 10, f"Expected 10 folders, found {len(class_folders)}: {class_folders}"

seen_folders = class_folders[:-1]      # first 9
unseen_folder = class_folders[-1]      # last 1 (unseen)

seen_class_to_idx = {name: i for i, name in enumerate(seen_folders)}
idx_to_seen_class = {i: name for name, i in seen_class_to_idx.items()}

# Collect seen images per class
paths_by_class = defaultdict(list)
for cname in seen_folders:
    cpath = os.path.join(DATA_ROOT, cname)
    imgs = list_images(cpath)
    if len(imgs) == 0:
        raise RuntimeError(f"No images found in class folder: {cpath}")
    paths_by_class[seen_class_to_idx[cname]].extend(imgs)

train_items, val_items, test_items = stratified_split(
    paths_by_class, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, seed=SEED
)

# Unseen items (label = -1)
unseen_path = os.path.join(DATA_ROOT, unseen_folder)
unseen_imgs = list_images(unseen_path)
if len(unseen_imgs) == 0:
    raise RuntimeError(f"No images found in unseen folder: {unseen_path}")
unseen_items = [(p, -1) for p in unseen_imgs]

print("====== DATA SUMMARY ======")
print(f"Seen folders (train classes): {seen_folders}")
print(f"Unseen folder: {unseen_folder}")
print(f"Train size: {len(train_items)} | Val size: {len(val_items)} | Seen Test size: {len(test_items)} | Unseen size: {len(unseen_items)}")
print("==========================")

train_ds = ImagePathDataset(train_items, transform=train_tf)
val_ds   = ImagePathDataset(val_items, transform=test_tf)
test_ds  = ImagePathDataset(test_items, transform=test_tf)
unseen_ds= ImagePathDataset(unseen_items, transform=test_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
unseen_loader= DataLoader(unseen_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)


# =========================
# 6) MODEL: MobileNetV2
# =========================
num_seen_classes = 9

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.last_channel, num_seen_classes)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)


# =========================
# 7) TRAIN / EVAL FUNCTIONS
# =========================
@torch.no_grad()
def predict_with_probs(loader):
    model.eval()
    all_y, all_pred, all_prob = [], [], []
    for x, y, _ in loader:
        x = x.to(DEVICE)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1).cpu().numpy()
        prob = probs.max(dim=1).values.cpu().numpy()  # max softmax confidence
        all_pred.extend(list(pred))
        all_prob.extend(list(prob))
        all_y.extend(list(y.numpy()))
    return np.array(all_y), np.array(all_pred), np.array(all_prob)

def train_one_epoch():
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y, _ in train_loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total

@torch.no_grad()
def eval_seen(loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_y, all_pred = [], []

    for x, y, _ in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)

        correct += (preds == y).sum().item()
        total += x.size(0)

        all_y.extend(list(y.cpu().numpy()))
        all_pred.extend(list(preds.cpu().numpy()))

    acc = correct / total
    f1  = f1_score(all_y, all_pred, average="macro")
    return total_loss / total, acc, f1, np.array(all_y), np.array(all_pred)

def plot_curves(history, out_prefix="training"):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_loss.png", dpi=200)
    plt.show()

    plt.figure()
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_acc.png", dpi=200)
    plt.show()

def plot_confusion(cm, class_names, title, filename):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    thresh = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.show()


# =========================
# 8) TRAIN LOOP
# =========================
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}

best_val_loss = float("inf")
best_state = None

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc = train_one_epoch()
    val_loss, val_acc, val_f1, _, _ = eval_seen(val_loader)

    scheduler.step(val_loss)

    history["train_loss"].append(tr_loss)
    history["train_acc"].append(tr_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["val_f1"].append(val_f1)

    print(f"Epoch {epoch:02d}/{EPOCHS} | "
          f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

# Load best model
if best_state is not None:
    model.load_state_dict(best_state)

# Plot training curves
plot_curves(history, out_prefix="mobilenetv2_seen")


# =========================
# 9) SEEN TEST EVALUATION (Accuracy, F1, Confusion Matrix)
# =========================
test_loss, test_acc, test_f1, y_true_seen, y_pred_seen = eval_seen(test_loader)
print("\n====== SEEN TEST RESULTS ======")
print(f"Seen Test Loss: {test_loss:.4f}")
print(f"Seen Test Accuracy: {test_acc:.4f}")
print(f"Seen Test Macro-F1: {test_f1:.4f}")

cm_seen = confusion_matrix(y_true_seen, y_pred_seen, labels=list(range(num_seen_classes)))
seen_names = [idx_to_seen_class[i] for i in range(num_seen_classes)]
plot_confusion(cm_seen, seen_names, "Confusion Matrix (Seen Test)", "confusion_seen.png")


# =========================
# 10) UNSEEN EVALUATION (Unseen handling)
# =========================
# (A) Calibrate threshold tau using seen validation max softmax probabilities:
y_val, p_val, conf_val = predict_with_probs(val_loader)

# Reject if confidence < tau
tau = np.quantile(conf_val, SEEN_FALSE_REJECT_RATE)
print("\n====== UNSEEN THRESHOLD CALIBRATION ======")
print(f"Chosen tau (from seen val, false reject rate {SEEN_FALSE_REJECT_RATE*100:.1f}%): {tau:.4f}")

# (B) Evaluate on unseen data
y_unseen, pred_unseen_seenclass, conf_unseen = predict_with_probs(unseen_loader)

# Predicted as "unseen" if confidence < tau
pred_is_unseen = (conf_unseen < tau).astype(int)  # 1 means unseen detected
unseen_detection_acc = pred_is_unseen.mean()  # because all are truly unseen
print("\n====== UNSEEN RESULTS ======")
print(f"Unseen detection accuracy (rejection rate): {unseen_detection_acc:.4f}")

# Confusion-like vector: true unseen -> predicted classes or unseen
# We build a 1 x (9+1) matrix: columns are 9 seen classes + unseen
unseen_cols = seen_names + ["UNSEEN"]
counts = np.zeros((1, num_seen_classes + 1), dtype=int)

for i in range(len(conf_unseen)):
    if conf_unseen[i] < tau:
        counts[0, -1] += 1  # predicted UNSEEN
    else:
        counts[0, pred_unseen_seenclass[i]] += 1  # predicted as some seen class

# Plot unseen confusion (1 row)
plt.figure(figsize=(10, 2.5))
plt.imshow(counts, interpolation="nearest")
plt.title("Unseen Confusion (True=UNSEEN → Predicted)")
plt.colorbar()
plt.xticks(np.arange(len(unseen_cols)), unseen_cols, rotation=45, ha="right")
plt.yticks([0], ["UNSEEN"])
for j in range(counts.shape[1]):
    plt.text(j, 0, str(counts[0, j]), ha="center", va="center",
             color="white" if counts[0, j] > counts.max()/2 else "black")
plt.xlabel("Predicted label")
plt.tight_layout()
plt.savefig("confusion_unseen.png", dpi=200)
plt.show()

# (C) Optional: Combined Seen vs Unseen detection metrics (Accuracy, F1, AUROC)
# Build a combined set: seen test (label 0) + unseen set (label 1)
_, _, conf_seen_test = predict_with_probs(test_loader)

y_bin_true = np.concatenate([np.zeros_like(conf_seen_test, dtype=int),
                             np.ones_like(conf_unseen, dtype=int)])

# We classify as unseen if conf < tau
y_bin_pred = np.concatenate([(conf_seen_test < tau).astype(int),
                             (conf_unseen < tau).astype(int)])

bin_acc = accuracy_score(y_bin_true, y_bin_pred)
bin_f1  = f1_score(y_bin_true, y_bin_pred, pos_label=1)  # unseen is positive

# AUROC using score = 1 - confidence (higher means more likely unseen)
scores = np.concatenate([1 - conf_seen_test, 1 - conf_unseen])
bin_auroc = roc_auc_score(y_bin_true, scores)

print("\n====== SEEN-vs-UNSEEN DETECTION (OSR) ======")
print(f"Binary Detection Accuracy (Seen vs Unseen): {bin_acc:.4f}")
print(f"Binary Detection F1 (Unseen as positive): {bin_f1:.4f}")
print(f"AUROC (Unseen detection): {bin_auroc:.4f}")

print("\nSaved figures:")
print("- mobilenetv2_seen_loss.png")
print("- mobilenetv2_seen_acc.png")
print("- confusion_seen.png")
print("- confusion_unseen.png")