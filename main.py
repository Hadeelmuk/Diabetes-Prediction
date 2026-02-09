"""
CT118-3-3 Optimisation and Deep Learning (CT118-3-3)
Individual Assignment (100 marks)

Diabetes Prediction using Healthcare Features (Binary Classification)

A+ Improvements added:
- Proper metrics for imbalanced classification: PR-AUC + ROC-AUC + Precision + Recall
- Keras Tuner objective changed to val_pr_auc (better than val_accuracy for imbalance)
- Added Precision-Recall curve + PR-AUC evaluation
- Added simple threshold tuning (0.3/0.4/0.5) for clinical sensitivity discussion
- Kept strict no-leakage preprocessing (fit on train only)
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    precision_recall_curve,
    average_precision_score,
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# =============================================================================
# Global configuration (reproducibility + plotting)
# =============================================================================
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.keras.utils.set_random_seed(RANDOM_STATE)

sns.set_theme(style="whitegrid", context="talk")
warnings.filterwarnings("ignore", category=UserWarning)

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def savefig(path: str) -> None:
    """Save current matplotlib figure with report-friendly settings."""
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


# =============================================================================
# Deep Learning metrics (A+ for imbalanced data)
# =============================================================================
DL_METRICS = [
    keras.metrics.BinaryAccuracy(name="acc"),
    keras.metrics.Precision(name="precision"),
    keras.metrics.Recall(name="recall"),
    keras.metrics.AUC(name="roc_auc"),
    keras.metrics.AUC(name="pr_auc", curve="PR"),
]


# =============================================================================
# STEP 1 — LOAD & UNDERSTAND DATASET
# =============================================================================
df = pd.read_csv("Diabetes prediction dataset.csv")

TARGET_COL = "diabetes"
if TARGET_COL not in df.columns:
    raise ValueError(f"Expected target column {TARGET_COL!r}, but got {list(df.columns)}")


# =============================================================================
# STEP 2 — EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
missing = df.isnull().sum()
print("Missing values per column:\n", missing)

# Target is already encoded as 0/1
df["target"] = df[TARGET_COL].astype(int)

class_counts = df["target"].value_counts().sort_index()
class_names = {0: "No Diabetes", 1: "Diabetes"}
imbalance_ratio = float(class_counts.max() / class_counts.min())

print("\nClass distribution (counts):")
for k, v in class_counts.items():
    print(f"- {class_names[int(k)]}: {int(v):,}")
print(f"\nClass imbalance ratio (majority/minority): {imbalance_ratio:.2f}:1")

# Plot: class distribution
plt.figure(figsize=(8, 5))
ax = sns.countplot(x="target", data=df, order=[0, 1])
ax.set_xticklabels([class_names[0], class_names[1]], rotation=10, ha="right")
ax.set_xlabel("Class")
ax.set_ylabel("Count")
ax.set_title("Class Distribution (No Diabetes vs Diabetes)")
savefig(os.path.join(FIG_DIR, "step2_class_distribution.png"))


# =============================================================================
# STEP 3 — DATA PREPROCESSING + EDA (numeric distributions + heatmap + categorical)
# =============================================================================
numeric_cols = ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"]
categorical_cols = ["gender", "smoking_history"]

# Defensive: keep only existing
numeric_cols = [c for c in numeric_cols if c in df.columns]
categorical_cols = [c for c in categorical_cols if c in df.columns]

feat = df[numeric_cols + categorical_cols].copy()

# ---- Numeric distributions
NUMERIC_FOR_PLOTS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
NUMERIC_FOR_PLOTS = [c for c in NUMERIC_FOR_PLOTS if c in feat.columns]

plot_df = feat[NUMERIC_FOR_PLOTS].copy()
if len(plot_df) > 120_000:
    plot_df = plot_df.sample(n=120_000, random_state=RANDOM_STATE)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
for i, col in enumerate(NUMERIC_FOR_PLOTS):
    ax = axes[i]
    x = plot_df[col].to_numpy()
    cap = np.percentile(x, 99)
    x = np.clip(x, None, cap)
    ax.set_title(f"{col} (capped at 99th pct)")
    sns.histplot(x, bins=50, kde=True, ax=ax)
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
for j in range(i + 1, len(axes)):
    axes[j].axis("off")
fig.suptitle("Distributions of Selected Numeric Healthcare Features", y=1.02)
savefig(os.path.join(FIG_DIR, "step2_numeric_feature_distributions.png"))

# ---- Correlation heatmap
corr = feat[numeric_cols].corr(numeric_only=True)
plt.figure(figsize=(12, 10))
ax = sns.heatmap(
    corr,
    center=0.0,
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": 0.8},
    annot=True,
    fmt=".2f",
)
ax.set_title("Correlation Heatmap (Numeric Healthcare Features)")
savefig(os.path.join(FIG_DIR, "step2_correlation_heatmap.png"))

# ---- Categorical: Gender distribution
if "gender" in feat.columns:
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(x="gender", data=feat)
    ax.set_xlabel("Gender")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Gender")
    savefig(os.path.join(FIG_DIR, "step2_gender_distribution.png"))

# ---- Gender by class
if "gender" in feat.columns:
    feat_with_target = feat.copy()
    feat_with_target["target"] = df["target"].values
    gender_target_cross = pd.crosstab(feat_with_target["gender"], feat_with_target["target"])
    gender_target_cross.columns = [class_names[0], class_names[1]]

    plt.figure(figsize=(10, 6))
    gender_target_cross.plot(kind="bar", stacked=True, ax=plt.gca())
    plt.xlabel("Gender")
    plt.ylabel("Count")
    plt.title("Gender Distribution by Class")
    plt.legend(title="Class")
    plt.xticks(rotation=0)
    savefig(os.path.join(FIG_DIR, "step2_gender_by_class.png"))


# =============================================================================
# Step 3 requirements: encoding, scaling, imbalance, splitting
# =============================================================================
y = df["target"].astype(np.int64).to_numpy()

X_num = feat[numeric_cols].astype(np.float32)
X_cat = feat[categorical_cols].astype(str)

# Stratified train/val/test split (~70/15/15)
X_num_trainval, X_num_test, X_cat_trainval, X_cat_test, y_trainval, y_test = train_test_split(
    X_num, X_cat, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y
)
X_num_train, X_num_val, X_cat_train, X_cat_val, y_train, y_val = train_test_split(
    X_num_trainval, X_cat_trainval, y_trainval,
    test_size=0.1765, random_state=RANDOM_STATE, stratify=y_trainval
)

print("\nSplit sizes:")
print(f"- Train: {len(y_train):,}")
print(f"- Val:   {len(y_val):,}")
print(f"- Test:  {len(y_test):,}")

# Standardize numeric (fit on train only)
scaler = StandardScaler()
X_num_train_s = scaler.fit_transform(X_num_train)
X_num_val_s = scaler.transform(X_num_val)
X_num_test_s = scaler.transform(X_num_test)

# One-hot encode categorical (fit on train only)
# Compatibility: sparse_output=False (new) vs sparse=False (old)
try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

X_cat_train_ohe = ohe.fit_transform(X_cat_train)
X_cat_val_ohe = ohe.transform(X_cat_val)
X_cat_test_ohe = ohe.transform(X_cat_test)

# Combine numeric + categorical for MLP
X_train = np.hstack([X_num_train_s, X_cat_train_ohe]).astype(np.float32)
X_val = np.hstack([X_num_val_s, X_cat_val_ohe]).astype(np.float32)
X_test = np.hstack([X_num_test_s, X_cat_test_ohe]).astype(np.float32)

print("\nFinal feature shapes:")
print("X_train:", X_train.shape, "y_train:", y_train.shape)
print("X_val:  ", X_val.shape, "y_val:  ", y_val.shape)
print("X_test: ", X_test.shape, "y_test:", y_test.shape)

# Class weights (for imbalance)
n_neg = int((y_train == 0).sum())
n_pos = int((y_train == 1).sum())
class_weight = {
    0: (len(y_train) / (2.0 * n_neg)),
    1: (len(y_train) / (2.0 * n_pos)),
}
print("\nClass weights:", class_weight)

# Save preprocessed data (optional but good)
DATA_DIR = "preprocessed_data"
os.makedirs(DATA_DIR, exist_ok=True)
np.savez_compressed(os.path.join(DATA_DIR, "train_data.npz"), X_train=X_train, y_train=y_train)
np.savez_compressed(os.path.join(DATA_DIR, "val_data.npz"), X_val=X_val, y_val=y_val)
np.savez_compressed(os.path.join(DATA_DIR, "test_data.npz"), X_test=X_test, y_test=y_test)


# =============================================================================
# STEP 4 — BASELINE MLP
# =============================================================================
def build_baseline_mlp(input_dim: int) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(128, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="baseline_mlp",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics=DL_METRICS,
    )
    return model


baseline = build_baseline_mlp(X_train.shape[1])
baseline.summary()

early_stop_loss = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=3, restore_best_weights=True
)

history_base = baseline.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=1024,
    class_weight=class_weight,
    callbacks=[early_stop_loss],
    verbose=2,
)

# Plot baseline curves
plt.figure(figsize=(9, 5))
plt.plot(history_base.history["loss"], label="Train loss")
plt.plot(history_base.history["val_loss"], label="Val loss")
plt.xlabel("Epoch"); plt.ylabel("Binary cross-entropy")
plt.title("Baseline MLP: Training vs Validation Loss")
plt.legend()
savefig(os.path.join(FIG_DIR, "step4_baseline_loss.png"))

plt.figure(figsize=(9, 5))
plt.plot(history_base.history["acc"], label="Train acc")
plt.plot(history_base.history["val_acc"], label="Val acc")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.title("Baseline MLP: Training vs Validation Accuracy")
plt.legend()
savefig(os.path.join(FIG_DIR, "step4_baseline_accuracy.png"))


# =============================================================================
# STEP 5 — IMPROVED MLP
# =============================================================================
def build_improved_mlp(input_dim: int) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(256),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(0.30),
            layers.Dense(128),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(0.20),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="improved_mlp",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=DL_METRICS,
    )
    return model


improved = build_improved_mlp(X_train.shape[1])
improved.summary()

history_imp = improved.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=1024,
    class_weight=class_weight,
    callbacks=[early_stop_loss],
    verbose=2,
)

plt.figure(figsize=(9, 5))
plt.plot(history_imp.history["loss"], label="Train loss")
plt.plot(history_imp.history["val_loss"], label="Val loss")
plt.xlabel("Epoch"); plt.ylabel("Binary cross-entropy")
plt.title("Improved MLP: Training vs Validation Loss")
plt.legend()
savefig(os.path.join(FIG_DIR, "step5_improved_loss.png"))

plt.figure(figsize=(9, 5))
plt.plot(history_imp.history["acc"], label="Train acc")
plt.plot(history_imp.history["val_acc"], label="Val acc")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.title("Improved MLP: Training vs Validation Accuracy")
plt.legend()
savefig(os.path.join(FIG_DIR, "step5_improved_accuracy.png"))


# =============================================================================
# STEP 6 — HYPERPARAMETER OPTIMISATION (Keras Tuner)  [A+ tuned objective]
# =============================================================================
try:
    import keras_tuner as kt
except ImportError:
    kt = None

best_model = improved
history_tuned = None

if kt is not None:
    def build_tunable_model(hp: kt.HyperParameters) -> keras.Model:
        units1 = hp.Int("units1", min_value=64, max_value=512, step=64)
        units2 = hp.Int("units2", min_value=32, max_value=256, step=32)
        dropout1 = hp.Float("dropout1", min_value=0.1, max_value=0.5, step=0.1)
        dropout2 = hp.Float("dropout2", min_value=0.0, max_value=0.4, step=0.1)
        lr = hp.Choice("learning_rate", values=[1e-4, 3e-4, 1e-3, 3e-3])

        model = keras.Sequential(name="tuned_mlp")
        model.add(layers.Input(shape=(X_train.shape[1],)))
        model.add(layers.Dense(units1))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        model.add(layers.Dropout(dropout1))

        model.add(layers.Dense(units2))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        model.add(layers.Dropout(dropout2))

        model.add(layers.Dense(1, activation="sigmoid"))

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss="binary_crossentropy",
            metrics=DL_METRICS,
        )
        return model

    tuner_dir = "kt_tuner"
    tuner = kt.Hyperband(
        build_tunable_model,
        objective=kt.Objective("val_pr_auc", direction="max"),
        max_epochs=15,
        factor=3,
        directory=tuner_dir,
        project_name="diabetes_prediction_mlp",
        overwrite=True,
    )

    tuner_early_stop = keras.callbacks.EarlyStopping(
        monitor="val_pr_auc",
        mode="max",
        patience=5,
        restore_best_weights=True
    )

    tuner.search(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=15,
        batch_size=1024,
        class_weight=class_weight,
        callbacks=[tuner_early_stop],
        verbose=2,
    )

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    print("\nBest hyperparameters found:")
    for k in best_hp.values.keys():
        print(f"- {k}: {best_hp.get(k)}")

    best_model = tuner.hypermodel.build(best_hp)

    history_tuned = best_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=1024,
        class_weight=class_weight,
        callbacks=[tuner_early_stop],
        verbose=2,
    )

    plt.figure(figsize=(9, 5))
    plt.plot(history_tuned.history["loss"], label="Train loss")
    plt.plot(history_tuned.history["val_loss"], label="Val loss")
    plt.xlabel("Epoch"); plt.ylabel("Binary cross-entropy")
    plt.title("Tuned MLP: Training vs Validation Loss")
    plt.legend()
    savefig(os.path.join(FIG_DIR, "step6_tuned_loss.png"))

    plt.figure(figsize=(9, 5))
    plt.plot(history_tuned.history["pr_auc"], label="Train PR-AUC")
    plt.plot(history_tuned.history["val_pr_auc"], label="Val PR-AUC")
    plt.xlabel("Epoch"); plt.ylabel("PR-AUC")
    plt.title("Tuned MLP: Training vs Validation PR-AUC")
    plt.legend()
    savefig(os.path.join(FIG_DIR, "step6_tuned_pr_auc.png"))


# =============================================================================
# STEP 7 — MODEL EVALUATION (Test set) + PR curve + Threshold tuning
# =============================================================================
y_proba = best_model.predict(X_test, batch_size=2048).ravel()
y_pred = (y_proba >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

print("\n=== Test Metrics (threshold=0.5) ===")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")
print(f"PR-AUC   : {pr_auc:.4f}\n")

print(classification_report(y_test, y_pred, target_names=[class_names[0], class_names[1]], digits=4))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
disp = ConfusionMatrixDisplay(cm, display_labels=[class_names[0], class_names[1]])
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
plt.title("Confusion Matrix (Test Set)")
savefig(os.path.join(FIG_DIR, "step7_confusion_matrix.png"))

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Test Set)")
plt.legend(loc="lower right")
savefig(os.path.join(FIG_DIR, "step7_roc_curve.png"))

# PR curve (important for imbalanced data)
prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
plt.figure(figsize=(7, 6))
plt.plot(rec_curve, prec_curve, label=f"PR (AUC = {pr_auc:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (Test Set)")
plt.legend(loc="lower left")
savefig(os.path.join(FIG_DIR, "step7_pr_curve.png"))

# Threshold tuning (simple analysis at t=0.3, 0.4, 0.5)
print("=== Threshold Tuning (Precision, Recall, F1) ===")
for t in [0.3, 0.4, 0.5]:
    y_pred_t = (y_proba >= t).astype(int)
    p = precision_score(y_test, y_pred_t, zero_division=0)
    r = recall_score(y_test, y_pred_t, zero_division=0)
    f = f1_score(y_test, y_pred_t, zero_division=0)
    print(f"t={t:.1f} -> Precision={p:.4f}, Recall={r:.4f}, F1={f:.4f}")

