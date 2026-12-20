# %% [markdown]
# # COMP4318/5318 Assignment 2: Blood Cell Image Classification
#
# This notebook implements a complete supervised image-classification study on
# BloodMNIST. Four models are compared:
#
# 1. A fully connected neural network (MLP) implemented in PyTorch.
# 2. A convolutional neural network (CNN) implemented in PyTorch.
# 3. A radial-basis-function support vector machine (RBF-SVM).
# 4. A random forest ensemble.
#
# The supplied training split is used for fitting, the validation split is used
# only for hyperparameter selection, and the test split is reserved for the
# final comparison. All random seeds are fixed for reproducibility.
#
# **Dependencies:** Python 3.13, numpy, pandas, matplotlib, seaborn, scipy,
# scikit-learn, PyTorch (CPU), Pillow, and Jupyter/nbconvert. The neural-network
# architectures are defined manually below and do not use pretrained models.

# %%
from __future__ import annotations

import copy
import gc
import json
import os
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from IPython.display import Image, Markdown, display
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(8, os.cpu_count() or 1))

ROOT = Path.cwd()
DATA_PATH = ROOT / "data" / "bloodmnist.npz"
RESULT_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"
RESULT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

CLASS_NAMES = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Immature granulocytes",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet",
]
N_CLASSES = len(CLASS_NAMES)
SHORT_CLASS_NAMES = [
    "Basophil",
    "Eosinophil",
    "Erythroblast",
    "Imm. granulocytes",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
    "Platelet",
]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 140,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    }
)


def save_json(obj, path):
    """Save results while converting NumPy scalar types to native Python types."""

    def convert(value):
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, dict):
            return {str(k): convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        return value

    path.write_text(
        json.dumps(convert(obj), indent=2, ensure_ascii=False), encoding="utf-8"
    )


# %% [markdown]
# ## 1. Data Loading and Validation

# %%
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}. Place bloodmnist.npz in data/ before running."
    )

archive = np.load(DATA_PATH)
required_keys = {
    "train_images",
    "train_labels",
    "val_images",
    "val_labels",
    "test_images",
    "test_labels",
}
if set(archive.files) != required_keys:
    raise ValueError(f"Unexpected NPZ keys: {archive.files}")

splits = {}
for split in ("train", "val", "test"):
    images = archive[f"{split}_images"].astype(np.uint8)
    labels = archive[f"{split}_labels"].reshape(-1).astype(np.int64)
    if images.ndim != 4 or images.shape[1:] != (28, 28, 3):
        raise ValueError(f"Unexpected {split} image shape: {images.shape}")
    if labels.shape[0] != images.shape[0]:
        raise ValueError(f"Image/label count mismatch in {split} split")
    if labels.min() < 0 or labels.max() >= N_CLASSES:
        raise ValueError(f"Unexpected labels in {split} split")
    splits[split] = {"images": images, "labels": labels}

x_train_u8 = splits["train"]["images"]
y_train = splits["train"]["labels"]
x_val_u8 = splits["val"]["images"]
y_val = splits["val"]["labels"]
x_test_u8 = splits["test"]["images"]
y_test = splits["test"]["labels"]

print(
    f"Train: {x_train_u8.shape}, Val: {x_val_u8.shape}, Test: {x_test_u8.shape}; "
    f"dtype={x_train_u8.dtype}, pixel range=[{x_train_u8.min()}, {x_train_u8.max()}]"
)
print(pd.DataFrame({s: np.bincount(splits[s]["labels"], minlength=N_CLASSES)
                    for s in ("train", "val", "test")}, index=CLASS_NAMES))

# %% [markdown]
# ## 2. Exploratory Data Analysis
#
# The dataset is moderately imbalanced: neutrophil images are the largest
# training class and lymphocyte images are the smallest. The images are
# centred and have dark backgrounds. Colour and texture are informative, so
# colour is retained rather than converted to grayscale.

# %%
count_table = pd.DataFrame(
    {
        split: [
            int(np.sum(splits[split]["labels"] == c)) for c in range(N_CLASSES)
        ]
        for split in ("train", "val", "test")
    },
    index=CLASS_NAMES,
)
count_table["train_percent"] = 100 * count_table["train"] / count_table["train"].sum()
count_table.to_csv(RESULT_DIR / "class_distribution.csv")

x_train_float = x_train_u8.astype(np.float32) / 255.0
x_val_float = x_val_u8.astype(np.float32) / 255.0
x_test_float = x_test_u8.astype(np.float32) / 255.0

channel_mean = x_train_float.mean(axis=(0, 1, 2))
channel_std = x_train_float.std(axis=(0, 1, 2))

luminance = x_train_float.mean(axis=3)
yy, xx = np.indices((28, 28), dtype=np.float32)
# Cells are darker than the bright plasma background. Thresholding the
# inverted luminance gives a background-resistant cell-region centroid.
darkness = np.maximum(1.0 - luminance - 0.25, 0.0)
mass = darkness.sum(axis=(1, 2)) + 1e-8
centroid_x = (darkness * xx[None, :, :]).sum(axis=(1, 2)) / mass
centroid_y = (darkness * yy[None, :, :]).sum(axis=(1, 2)) / mass
centroid_offset = np.sqrt((centroid_x - 13.5) ** 2 + (centroid_y - 13.5) ** 2)

central_brightness = luminance[:, 7:21, 7:21].mean(axis=(1, 2))
border_mask = np.ones((28, 28), dtype=bool)
border_mask[5:23, 5:23] = False
border_brightness = luminance[:, border_mask].mean(axis=1)

data_summary = {
    "image_shape": [28, 28, 3],
    "n_classes": N_CLASSES,
    "class_names": CLASS_NAMES,
    "split_counts": {s: int(len(splits[s]["labels"])) for s in ("train", "val", "test")},
    "channel_mean_rgb": channel_mean.tolist(),
    "channel_std_rgb": channel_std.tolist(),
    "train_num_unique_pixels": [int(len(np.unique(x_train_u8[..., c]))) for c in range(3)],
    "mean_cell_region_centroid_offset_px": float(centroid_offset.mean()),
    "median_cell_region_centroid_offset_px": float(np.median(centroid_offset)),
    "mean_central_brightness": float(central_brightness.mean()),
    "mean_border_brightness": float(border_brightness.mean()),
    "imbalance_ratio_max_to_min_train": float(
        count_table["train"].max() / count_table["train"].min()
    ),
}
save_json(data_summary, RESULT_DIR / "data_summary.json")
print(json.dumps(data_summary, indent=2))

# %% [markdown]
# ### Visual summaries

# %%
fig, axes = plt.subplots(4, N_CLASSES, figsize=(10.5, 5.6))
for c in range(N_CLASSES):
    indices = np.where(y_train == c)[0][:4]
    for row, idx in enumerate(indices):
        axes[row, c].imshow(x_train_u8[idx])
        axes[row, c].axis("off")
        if row == 0:
            axes[row, c].set_title(CLASS_NAMES[c], fontsize=7.5, rotation=22, ha="left")
fig.suptitle("Representative training images by blood cell class", fontsize=12)
fig.tight_layout()
sample_path = FIGURE_DIR / "sample_images.png"
fig.savefig(sample_path)
plt.close(fig)

fig = plt.figure(figsize=(10.8, 5.2))
grid = fig.add_gridspec(2, N_CLASSES, height_ratios=[2.3, 1.0], hspace=0.72)
bar_axis = fig.add_subplot(grid[0, :])
count_table[["train", "val", "test"]].plot.bar(ax=bar_axis, width=0.8)
bar_axis.set_title("Class distribution across provided splits")
bar_axis.set_ylabel("Number of images")
bar_axis.set_xlabel("")
bar_axis.set_xticklabels(SHORT_CLASS_NAMES, rotation=18, ha="right")
bar_axis.set_ylim(0, 2850)
bar_axis.legend(frameon=False, ncol=3, loc="upper left")
for c in range(N_CLASSES):
    mean_axis = fig.add_subplot(grid[1, c])
    mean_img = x_train_float[y_train == c].mean(axis=0)
    mean_axis.imshow(mean_img)
    mean_axis.set_title(
        CLASS_NAMES[c].replace(" granulocytes", "\ngranulocytes"),
        fontsize=6.2,
        rotation=0,
        ha="center",
    )
    mean_axis.axis("off")
distribution_path = FIGURE_DIR / "class_distribution_and_means.png"
fig.savefig(distribution_path)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3))
axes[0].hist(x_train_float.reshape(-1), bins=60, color="#4472C4", alpha=0.85)
axes[0].set_title("Training pixel-intensity distribution")
axes[0].set_xlabel("Normalized pixel intensity")
axes[0].set_ylabel("Frequency")
axes[0].set_yscale("log")

sns.boxplot(
    data=pd.DataFrame(
        {
            "Class": np.repeat(CLASS_NAMES, [np.sum(y_train == c) for c in range(N_CLASSES)]),
            "Central brightness": np.concatenate(
                [central_brightness[y_train == c] for c in range(N_CLASSES)]
            ),
        }
    ),
    x="Class",
    y="Central brightness",
    ax=axes[1],
)
axes[1].set_title("Central-region brightness by class")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=35)
fig.tight_layout()
pixel_path = FIGURE_DIR / "pixel_statistics.png"
fig.savefig(pixel_path)
plt.close(fig)

display(Image(filename=str(sample_path)))
display(Image(filename=str(distribution_path)))
display(Image(filename=str(pixel_path)))

# %% [markdown]
# ## 3. Preprocessing
#
# **Neural models.** Pixel values are scaled to `[0, 1]` and standardised per
# RGB channel using training statistics only. During CNN training, random
# horizontal/vertical flips and 90-degree rotations are applied. Blood cells
# have no privileged image orientation, so these label-preserving transforms
# reduce overfitting without altering the biological class.
#
# **SVM and random forest.** Both use the scaled RGB pixels flattened into a
# 2,352-dimensional vector. RBF-SVM applies PCA with 100 components to reduce
# noise and kernel cost; the PCA is fitted on training data only. Random forest
# does not require feature scaling and retains all pixels because axis-aligned
# splits can select informative local colour/spatial features.

# %%
train_mean = channel_mean.astype(np.float32)
train_std = channel_std.astype(np.float32)

x_train_norm = ((x_train_float - train_mean) / train_std).astype(np.float32)
x_val_norm = ((x_val_float - train_mean) / train_std).astype(np.float32)
x_test_norm = ((x_test_float - train_mean) / train_std).astype(np.float32)


def to_nchw(array):
    return torch.from_numpy(np.transpose(array, (0, 3, 1, 2)).copy()).float()


train_images_t = to_nchw(x_train_norm)
val_images_t = to_nchw(x_val_norm)
test_images_t = to_nchw(x_test_norm)
train_labels_t = torch.from_numpy(y_train).long()
val_labels_t = torch.from_numpy(y_val).long()
test_labels_t = torch.from_numpy(y_test).long()

x_train_flat = x_train_float.reshape(len(x_train_float), -1)
x_val_flat = x_val_float.reshape(len(x_val_float), -1)
x_test_flat = x_test_float.reshape(len(x_test_float), -1)

print("Channel mean (RGB):", np.round(train_mean, 4))
print("Channel std  (RGB):", np.round(train_std, 4))
print("Neural tensor shape:", tuple(train_images_t.shape))
print("Flattened feature shape:", x_train_flat.shape)


def classification_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


# %% [markdown]
# ## 4. Model Definitions and Training Utilities

# %%
class MLP(nn.Module):
    """Two-hidden-layer fully connected classifier."""

    def __init__(self, hidden_units=128, dropout=0.2, n_classes=N_CLASSES):
        super().__init__()
        second = max(hidden_units // 2, 16)
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28 * 3, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, second),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(second, n_classes),
        )

    def forward(self, x):
        return self.network(x)


class SmallCNN(nn.Module):
    """Three-block convolutional classifier built from basic PyTorch layers."""

    def __init__(
        self,
        base_channels=32,
        dropout=0.2,
        kernel_size=3,
        n_classes=N_CLASSES,
    ):
        super().__init__()
        padding = kernel_size // 2
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size, padding=padding),
            nn.BatchNorm2d(c1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size, padding=padding),
            nn.BatchNorm2d(c2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, kernel_size, padding=padding),
            nn.BatchNorm2d(c3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 3 * 3, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def augment_blood_batch(images):
    """Apply symmetry transformations valid for non-oriented microscopy images."""

    if torch.rand(1).item() < 0.5:
        images = torch.flip(images, dims=[3])
    if torch.rand(1).item() < 0.5:
        images = torch.flip(images, dims=[2])
    rotations = int(torch.randint(0, 4, (1,)).item())
    if rotations:
        images = torch.rot90(images, rotations, dims=[2, 3])
    return images


def predict_neural(model, images, batch_size=512):
    model.eval()
    all_probabilities = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            logits = model(images[start : start + batch_size])
            all_probabilities.append(torch.softmax(logits, dim=1).cpu())
    probabilities = torch.cat(all_probabilities).numpy()
    predictions = probabilities.argmax(axis=1)
    return predictions, probabilities


def train_neural_model(
    model,
    train_images,
    train_labels,
    val_images,
    val_labels,
    epochs,
    learning_rate,
    batch_size,
    augment=False,
):
    """Train with Adam and restore the epoch with the best validation accuracy."""

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_state = copy.deepcopy(model.state_dict())
    best_val_accuracy = -1.0
    best_epoch = 1

    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch_images, batch_labels in train_loader:
            if augment:
                batch_images = augment_blood_batch(batch_images)
            optimizer.zero_grad()
            logits = model(batch_images)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(batch_labels)
            seen += len(batch_labels)

        train_loss = running_loss / seen
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            for start in range(0, len(val_images), 512):
                batch_x = val_images[start : start + 512]
                batch_y = val_labels[start : start + 512]
                logits = model(batch_x)
                val_loss_sum += criterion(logits, batch_y).item() * len(batch_y)
                val_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
                val_count += len(batch_y)

        val_loss = val_loss_sum / val_count
        val_accuracy = val_correct / val_count
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    fit_seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    return model, history, fit_seconds, best_epoch


def count_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


# %% [markdown]
# ## 5. Hyperparameter Search
#
# We use exhaustive grid search for each model and track validation macro-F1
# and wall-clock fitting time for every configuration. Macro-F1 is the primary
# selection criterion because the class counts are uneven. The test split is
# never used in this section.

# %% [markdown]
# ### 5.1 MLP search
#
# Tuned hyperparameters: hidden units, dropout probability, and learning rate
# (12 combinations). Search runs use 10 epochs to keep the notebook practical.

# %%
mlp_configs = [
    {"hidden_units": h, "dropout": d, "learning_rate": lr}
    for h in (64, 128, 256)
    for d in (0.1, 0.3)
    for lr in (0.001, 0.003)
]
mlp_search_rows = []
for index, config in enumerate(mlp_configs, start=1):
    torch.manual_seed(SEED + index)
    model = MLP(hidden_units=config["hidden_units"], dropout=config["dropout"])
    model, history, fit_seconds, best_epoch = train_neural_model(
        model,
        train_images_t,
        train_labels_t,
        val_images_t,
        val_labels_t,
        epochs=10,
        learning_rate=config["learning_rate"],
        batch_size=256,
        augment=False,
    )
    val_predictions, _ = predict_neural(model, val_images_t)
    metrics = classification_metrics(y_val, val_predictions)
    mlp_search_rows.append(
        {
            **config,
            **metrics,
            "fit_seconds": fit_seconds,
            "best_epoch": best_epoch,
            "parameters": count_parameters(model),
        }
    )
    print(
        f"MLP {index:02d}/{len(mlp_configs)} val_acc={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} time={fit_seconds:.1f}s"
    )

mlp_search = pd.DataFrame(mlp_search_rows).sort_values(
    ["macro_f1", "accuracy"], ascending=False
)
mlp_search.to_csv(RESULT_DIR / "tuning_mlp.csv", index=False)
display(mlp_search.head(5))

# %% [markdown]
# ### 5.2 CNN search
#
# Tuned hyperparameters: base channel width, dropout probability, and learning
# rate (8 combinations). Search runs use 6 epochs; the selected configuration
# is retrained for longer in the final-model section.

# %%
cnn_configs = [
    {"base_channels": c, "dropout": d, "learning_rate": lr}
    for c in (16, 32)
    for d in (0.1, 0.3)
    for lr in (0.001, 0.003)
]
cnn_search_rows = []
for index, config in enumerate(cnn_configs, start=1):
    torch.manual_seed(100 + index)
    model = SmallCNN(
        base_channels=config["base_channels"],
        dropout=config["dropout"],
        kernel_size=3,
    )
    model, history, fit_seconds, best_epoch = train_neural_model(
        model,
        train_images_t,
        train_labels_t,
        val_images_t,
        val_labels_t,
        epochs=6,
        learning_rate=config["learning_rate"],
        batch_size=128,
        augment=True,
    )
    val_predictions, _ = predict_neural(model, val_images_t)
    metrics = classification_metrics(y_val, val_predictions)
    cnn_search_rows.append(
        {
            **config,
            **metrics,
            "fit_seconds": fit_seconds,
            "best_epoch": best_epoch,
            "parameters": count_parameters(model),
        }
    )
    print(
        f"CNN {index:02d}/{len(cnn_configs)} val_acc={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} time={fit_seconds:.1f}s"
    )

cnn_search = pd.DataFrame(cnn_search_rows).sort_values(
    ["macro_f1", "accuracy"], ascending=False
)
cnn_search.to_csv(RESULT_DIR / "tuning_cnn.csv", index=False)
display(cnn_search.head(5))

# %% [markdown]
# ### 5.3 RBF-SVM search
#
# Tuned hyperparameters: regularisation strength `C` and kernel width `gamma`
# (9 combinations). PCA with 100 components is fitted once on the training
# split; the same fixed preprocessing is used for every SVM configuration.

# %%
pca = PCA(n_components=100, random_state=SEED)
svm_train_started = time.perf_counter()
pca_train = pca.fit_transform(x_train_flat)
pca_fit_seconds = time.perf_counter() - svm_train_started
pca_val = pca.transform(x_val_flat)
pca_test = pca.transform(x_test_flat)
print(
    f"PCA-100 explained variance: {pca.explained_variance_ratio_.sum():.4f} "
    f"(fit {pca_fit_seconds:.2f}s)"
)

svm_search_rows = []
svm_configs = [
    {"C": c, "gamma": g}
    for c in (0.5, 1.0, 5.0)
    for g in ("scale", 0.02, 0.05)
]
for config in svm_configs:
    started = time.perf_counter()
    svm = SVC(
        kernel="rbf",
        C=config["C"],
        gamma=config["gamma"],
        cache_size=1000,
    )
    svm.fit(pca_train, y_train)
    fit_seconds = time.perf_counter() - started
    val_predictions = svm.predict(pca_val)
    metrics = classification_metrics(y_val, val_predictions)
    svm_search_rows.append(
        {
            **config,
            **metrics,
            "fit_seconds": fit_seconds,
            "support_vectors": int(svm.n_support_.sum()),
        }
    )
    print(
        f"SVM C={config['C']:g} gamma={config['gamma']} "
        f"val_acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"time={fit_seconds:.1f}s"
    )

svm_search = pd.DataFrame(svm_search_rows).sort_values(
    ["macro_f1", "accuracy"], ascending=False
)
svm_search.to_csv(RESULT_DIR / "tuning_svm.csv", index=False)
display(svm_search.head(5))

# %% [markdown]
# ### 5.4 Random forest search
#
# Tuned hyperparameters: number of trees, maximum depth, and number of features
# considered at each split (8 combinations). Random forest is the required
# ensemble method.

# %%
rf_configs = [
    {"n_estimators": n, "max_depth": depth, "max_features": max_features}
    for n in (100, 200)
    for depth in (None, 20)
    for max_features in ("sqrt", "log2")
]
rf_search_rows = []
for config in rf_configs:
    started = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        max_features=config["max_features"],
        n_jobs=-1,
        random_state=SEED,
    )
    rf.fit(x_train_flat, y_train)
    fit_seconds = time.perf_counter() - started
    val_predictions = rf.predict(x_val_flat)
    metrics = classification_metrics(y_val, val_predictions)
    rf_search_rows.append(
        {
            **config,
            "max_depth": "None" if config["max_depth"] is None else config["max_depth"],
            **metrics,
            "fit_seconds": fit_seconds,
        }
    )
    print(
        f"RF n={config['n_estimators']} depth={config['max_depth']} "
        f"max_features={config['max_features']} "
        f"val_acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"time={fit_seconds:.1f}s"
    )

rf_search = pd.DataFrame(rf_search_rows).sort_values(
    ["macro_f1", "accuracy"], ascending=False
)
rf_search.to_csv(RESULT_DIR / "tuning_rf.csv", index=False)
display(rf_search.head(5))

# %% [markdown]
# ### Search summary and visualisation

# %%
best_params = {
    "mlp": {
        "hidden_units": int(mlp_search.iloc[0]["hidden_units"]),
        "dropout": float(mlp_search.iloc[0]["dropout"]),
        "learning_rate": float(mlp_search.iloc[0]["learning_rate"]),
    },
    "cnn": {
        "base_channels": int(cnn_search.iloc[0]["base_channels"]),
        "dropout": float(cnn_search.iloc[0]["dropout"]),
        "learning_rate": float(cnn_search.iloc[0]["learning_rate"]),
    },
    "svm": {
        "C": float(svm_search.iloc[0]["C"]),
        "gamma": svm_search.iloc[0]["gamma"]
        if isinstance(svm_search.iloc[0]["gamma"], str)
        else float(svm_search.iloc[0]["gamma"]),
    },
    "rf": {
        "n_estimators": int(rf_search.iloc[0]["n_estimators"]),
        "max_depth": None
        if str(rf_search.iloc[0]["max_depth"]) == "None"
        else int(rf_search.iloc[0]["max_depth"]),
        "max_features": rf_search.iloc[0]["max_features"]
        if isinstance(rf_search.iloc[0]["max_features"], str)
        else float(rf_search.iloc[0]["max_features"]),
    },
}
save_json(best_params, RESULT_DIR / "best_params.json")
print("Selected configurations (highest validation macro-F1):")
print(json.dumps(best_params, indent=2))

fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
search_frames = {
    "MLP": mlp_search,
    "CNN": cnn_search,
    "RBF-SVM": svm_search,
    "Random forest": rf_search,
}
for ax, (name, frame) in zip(axes.ravel(), search_frames.items()):
    scatter = ax.scatter(
        frame["fit_seconds"],
        frame["macro_f1"],
        c=frame["accuracy"],
        cmap="viridis",
        s=60,
        edgecolor="black",
        linewidth=0.4,
    )
    best_row = frame.iloc[0]
    ax.scatter(
        best_row["fit_seconds"],
        best_row["macro_f1"],
        s=130,
        facecolors="none",
        edgecolors="#D62728",
        linewidth=1.8,
        label="Selected",
    )
    ax.set_title(name)
    ax.set_xlabel("Fit time (s)")
    ax.set_ylabel("Validation macro-F1")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
fig.suptitle("Hyperparameter search: validation macro-F1 versus training time", fontsize=12)
fig.tight_layout()
tuning_plot_path = FIGURE_DIR / "tuning_accuracy_vs_time.png"
fig.savefig(tuning_plot_path)
plt.close(fig)
display(Image(filename=str(tuning_plot_path)))

# %% [markdown]
# ## 6. Final Models
#
# The selected configurations are retrained independently of the search cells.
# If the search cells are skipped, the saved `results/best_params.json` (or the
# fallback values below) supplies the selected hyperparameters.

# %%
BEST_PARAMS_FALLBACK = {
    "mlp": {"hidden_units": 256, "dropout": 0.1, "learning_rate": 0.001},
    "cnn": {"base_channels": 32, "dropout": 0.3, "learning_rate": 0.001},
    "svm": {"C": 5.0, "gamma": "scale"},
    "rf": {"n_estimators": 100, "max_depth": None, "max_features": "sqrt"},
}
best_params_path = RESULT_DIR / "best_params.json"
if best_params_path.exists():
    final_best_params = json.loads(best_params_path.read_text(encoding="utf-8"))
elif BEST_PARAMS_FALLBACK:
    final_best_params = BEST_PARAMS_FALLBACK
else:
    raise FileNotFoundError(
        "Run the search cells once or provide BEST_PARAMS_FALLBACK before skipping them."
    )

# %%
# Final MLP
torch.manual_seed(200)
final_mlp = MLP(
    hidden_units=final_best_params["mlp"]["hidden_units"],
    dropout=final_best_params["mlp"]["dropout"],
)
final_mlp, mlp_history, mlp_fit_seconds, mlp_best_epoch = train_neural_model(
    final_mlp,
    train_images_t,
    train_labels_t,
    val_images_t,
    val_labels_t,
    epochs=18,
    learning_rate=final_best_params["mlp"]["learning_rate"],
    batch_size=256,
    augment=False,
)
mlp_inference_started = time.perf_counter()
mlp_test_predictions, mlp_test_probabilities = predict_neural(final_mlp, test_images_t)
mlp_inference_seconds = time.perf_counter() - mlp_inference_started
print(
    f"Final MLP: best val epoch={mlp_best_epoch}, fit={mlp_fit_seconds:.1f}s, "
    f"inference={mlp_inference_seconds:.2f}s"
)

# Final CNN
torch.manual_seed(300)
final_cnn = SmallCNN(
    base_channels=final_best_params["cnn"]["base_channels"],
    dropout=final_best_params["cnn"]["dropout"],
    kernel_size=3,
)
final_cnn, cnn_history, cnn_fit_seconds, cnn_best_epoch = train_neural_model(
    final_cnn,
    train_images_t,
    train_labels_t,
    val_images_t,
    val_labels_t,
    epochs=12,
    learning_rate=final_best_params["cnn"]["learning_rate"],
    batch_size=128,
    augment=True,
)
cnn_inference_started = time.perf_counter()
cnn_test_predictions, cnn_test_probabilities = predict_neural(final_cnn, test_images_t)
cnn_inference_seconds = time.perf_counter() - cnn_inference_started
print(
    f"Final CNN: best val epoch={cnn_best_epoch}, fit={cnn_fit_seconds:.1f}s, "
    f"inference={cnn_inference_seconds:.2f}s"
)

# %%
# Final RBF-SVM (PCA is part of the fitted pipeline)
torch.set_num_threads(1)
gc.collect()
time.sleep(1.0)
svm_train_started = time.perf_counter()
final_pca = PCA(n_components=100, random_state=SEED)
final_pca_train = final_pca.fit_transform(x_train_flat)
final_svm = SVC(
    kernel="rbf",
    C=final_best_params["svm"]["C"],
    gamma=final_best_params["svm"]["gamma"],
    cache_size=1000,
)
final_svm.fit(final_pca_train, y_train)
svm_fit_seconds = time.perf_counter() - svm_train_started
svm_inference_started = time.perf_counter()
svm_test_predictions = final_svm.predict(final_pca.transform(x_test_flat))
svm_inference_seconds = time.perf_counter() - svm_inference_started
print(
    f"Final RBF-SVM: support vectors={final_svm.n_support_.sum()}, "
    f"fit={svm_fit_seconds:.1f}s, inference={svm_inference_seconds:.2f}s"
)

# Final random forest
rf_train_started = time.perf_counter()
final_rf = RandomForestClassifier(
    n_estimators=final_best_params["rf"]["n_estimators"],
    max_depth=final_best_params["rf"]["max_depth"],
    max_features=final_best_params["rf"]["max_features"],
    n_jobs=-1,
    random_state=SEED,
)
final_rf.fit(x_train_flat, y_train)
rf_fit_seconds = time.perf_counter() - rf_train_started
rf_inference_started = time.perf_counter()
rf_test_predictions = final_rf.predict(x_test_flat)
rf_inference_seconds = time.perf_counter() - rf_inference_started
rf_test_probabilities = final_rf.predict_proba(x_test_flat)
print(
    f"Final random forest: fit={rf_fit_seconds:.1f}s, "
    f"inference={rf_inference_seconds:.2f}s"
)

# %% [markdown]
# ## 7. Evaluation and Comparison on the Held-Out Test Set

# %%
model_predictions = {
    "MLP": mlp_test_predictions,
    "CNN": cnn_test_predictions,
    "RBF-SVM": svm_test_predictions,
    "Random forest": rf_test_predictions,
}
model_probabilities = {
    "MLP": mlp_test_probabilities,
    "CNN": cnn_test_probabilities,
    "RBF-SVM": final_svm.decision_function(final_pca.transform(x_test_flat)),
    "Random forest": rf_test_probabilities,
}
fit_times = {
    "MLP": mlp_fit_seconds,
    "CNN": cnn_fit_seconds,
    "RBF-SVM": svm_fit_seconds,
    "Random forest": rf_fit_seconds,
}
inference_times = {
    "MLP": mlp_inference_seconds,
    "CNN": cnn_inference_seconds,
    "RBF-SVM": svm_inference_seconds,
    "Random forest": rf_inference_seconds,
}
model_notes = {
    "MLP": f"h={final_best_params['mlp']['hidden_units']}, "
    f"dropout={final_best_params['mlp']['dropout']:g}, "
    f"lr={final_best_params['mlp']['learning_rate']:g}",
    "CNN": f"channels={final_best_params['cnn']['base_channels']}, "
    f"dropout={final_best_params['cnn']['dropout']:g}, "
    f"lr={final_best_params['cnn']['learning_rate']:g}",
    "RBF-SVM": f"PCA=100, C={final_best_params['svm']['C']:g}, "
    f"gamma={final_best_params['svm']['gamma']}",
    "Random forest": f"trees={final_best_params['rf']['n_estimators']}, "
    f"depth={final_best_params['rf']['max_depth']}, "
    f"max_features={final_best_params['rf']['max_features']}",
}

comparison_rows = []
per_class_rows = []
for name, predictions in model_predictions.items():
    metrics = classification_metrics(y_test, predictions)
    comparison_rows.append(
        {
            "Model": name,
            "Selected hyperparameters": model_notes[name],
            **metrics,
            "Train time (s)": fit_times[name],
            "Inference time (s)": inference_times[name],
        }
    )
    class_f1 = f1_score(
        y_test, predictions, labels=np.arange(N_CLASSES), average=None, zero_division=0
    )
    for class_index, value in enumerate(class_f1):
        per_class_rows.append(
            {
                "Model": name,
                "Class": CLASS_NAMES[class_index],
                "F1": value,
            }
        )
comparison = pd.DataFrame(comparison_rows).sort_values("macro_f1", ascending=False)
per_class_f1 = pd.DataFrame(per_class_rows)
comparison.to_csv(RESULT_DIR / "final_comparison.csv", index=False)
per_class_f1.to_csv(RESULT_DIR / "per_class_f1.csv", index=False)
np.savez_compressed(
    RESULT_DIR / "test_predictions.npz",
    y_test=y_test,
    **{name.replace(" ", "_"): pred for name, pred in model_predictions.items()},
)

compact_comparison = comparison.rename(
    columns={
        "accuracy": "Acc.",
        "macro_f1": "Macro F1",
        "Train time (s)": "Train s",
        "Inference time (s)": "Infer s",
    }
)[["Model", "Acc.", "Macro F1", "Train s", "Infer s"]]
display(
    compact_comparison.style.format(
        {"Acc.": "{:.4f}", "Macro F1": "{:.4f}", "Train s": "{:.2f}", "Infer s": "{:.3f}"}
    ).hide(axis="index")
)
detail_comparison = comparison.rename(
    columns={
        "macro_precision": "Macro prec.",
        "macro_recall": "Macro rec.",
        "weighted_f1": "Weighted F1",
    }
)[["Model", "Macro prec.", "Macro rec.", "Weighted F1"]]
display(
    detail_comparison.style.format(
        {"Macro prec.": "{:.4f}", "Macro rec.": "{:.4f}", "Weighted F1": "{:.4f}"}
    ).hide(axis="index")
)

# %%
# Per-class F1
pivot_f1 = per_class_f1.pivot(index="Class", columns="Model", values="F1").loc[CLASS_NAMES]
pivot_f1 = pivot_f1[["MLP", "CNN", "RBF-SVM", "Random forest"]]
pivot_f1.to_csv(RESULT_DIR / "per_class_f1_pivot.csv")
display(pivot_f1.style.format("{:.4f}"))

# Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))
for ax, name in zip(axes.ravel(), ["MLP", "CNN", "RBF-SVM", "Random forest"]):
    matrix = confusion_matrix(y_test, model_predictions[name], labels=np.arange(N_CLASSES))
    normalized = matrix / matrix.sum(axis=1, keepdims=True)
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        cbar=False,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        annot_kws={"fontsize": 6.5},
    )
    ax.set_title(f"{name} (accuracy={accuracy_score(y_test, model_predictions[name]):.3f})")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.tick_params(axis="x", rotation=45, labelsize=6.5)
    ax.tick_params(axis="y", rotation=0, labelsize=6.5)
fig.tight_layout()
confusion_path = FIGURE_DIR / "confusion_matrices.png"
fig.savefig(confusion_path)
plt.close(fig)
display(Image(filename=str(confusion_path)))

# %%
# Per-class F1 comparison
fig, ax = plt.subplots(figsize=(10.2, 3.9))
plot_frame = per_class_f1.copy()
sns.barplot(
    data=plot_frame,
    x="Class",
    y="F1",
    hue="Model",
    hue_order=["MLP", "CNN", "RBF-SVM", "Random forest"],
    palette="Set2",
    ax=ax,
)
ax.set_ylim(0, 1.03)
ax.set_ylabel("Test F1-score")
ax.set_xlabel("")
ax.set_xticks(range(N_CLASSES))
ax.tick_params(axis="x", rotation=25)
ax.set_xticklabels(SHORT_CLASS_NAMES, rotation=20, ha="right")
ax.legend(
    frameon=False,
    ncol=4,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.14),
)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
per_class_plot_path = FIGURE_DIR / "per_class_f1.png"
fig.savefig(per_class_plot_path)
plt.close(fig)
display(Image(filename=str(per_class_plot_path)))

# %%
# Learning curves of the final neural models
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
for ax, name, history in [
    (axes[0], "MLP", mlp_history),
    (axes[1], "CNN", cnn_history),
]:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], marker="o", ms=3, label="Train loss")
    ax.plot(epochs, history["val_loss"], marker="o", ms=3, label="Validation loss")
    ax.set_title(name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.grid(alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(
        epochs,
        history["val_accuracy"],
        color="#2CA02C",
        linestyle="--",
        label="Validation accuracy",
    )
    ax2.set_ylabel("Validation accuracy")
    ax2.set_ylim(0, 1.02)
fig.tight_layout(rect=[0, 0.10, 1, 1])
fig.legend(
    [
        plt.Line2D([0], [0], color="#1F77B4", marker="o", ms=3),
        plt.Line2D([0], [0], color="#FF7F0E", marker="o", ms=3),
        plt.Line2D([0], [0], color="#2CA02C", linestyle="--"),
    ],
    ["Train loss", "Validation loss", "Validation accuracy"],
    loc="lower center",
    ncol=3,
    frameon=False,
)
learning_curve_path = FIGURE_DIR / "learning_curves.png"
fig.savefig(learning_curve_path)
plt.close(fig)
display(Image(filename=str(learning_curve_path)))

# %%
# CNN misclassified test examples
wrong_indices = np.where(cnn_test_predictions != y_test)[0]
selected = wrong_indices[:16]
fig, axes = plt.subplots(2, 8, figsize=(10.5, 3.0))
for ax in axes.ravel():
    ax.axis("off")
for ax, index in zip(axes.ravel(), selected):
    ax.imshow(x_test_u8[index])
    ax.set_title(
        f"True: {CLASS_NAMES[y_test[index]]}\nPred: {CLASS_NAMES[cnn_test_predictions[index]]}",
        fontsize=5.6,
    )
fig.suptitle("Representative CNN misclassifications on the test split", fontsize=11)
fig.tight_layout()
misclassified_path = FIGURE_DIR / "cnn_misclassified.png"
fig.savefig(misclassified_path)
plt.close(fig)
display(Image(filename=str(misclassified_path)))

# %% [markdown]
# ## 8. Saved Experimental Summary

# %%
misclassification_rates = {}
for name, predictions in model_predictions.items():
    matrix = confusion_matrix(y_test, predictions, labels=np.arange(N_CLASSES))
    row_off_diagonal = []
    for c in range(N_CLASSES):
        denominator = matrix[c].sum()
        if denominator:
            row_off_diagonal.append((matrix[c].sum() - matrix[c, c]) / denominator)
    misclassification_rates[name] = float(np.mean(row_off_diagonal))

summary = {
    "best_params": final_best_params,
    "final_comparison": comparison.to_dict(orient="records"),
    "per_class_f1": pivot_f1.to_dict(orient="index"),
    "pca_explained_variance": float(final_pca.explained_variance_ratio_.sum()),
    "mlp_best_epoch": int(mlp_best_epoch),
    "cnn_best_epoch": int(cnn_best_epoch),
    "cnn_test_errors": int(len(wrong_indices)),
    "mean_class_misclassification_rate": misclassification_rates,
}
save_json(summary, RESULT_DIR / "experiment_summary.json")
display(Markdown("All final tables and figures have been saved under `results/` and `figures/`."))
print(json.dumps(summary, indent=2))
