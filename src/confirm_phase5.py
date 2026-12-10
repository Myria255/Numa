"""Phase 5 — Confirmation ResNet50 vs DenseNet121 sur 5 graines stratifiées.

Analyse de sensibilité aux splits (80/20 de dataset/train) sur les graines :
42, 123, 2026, 77, 99.
Utilise la normalisation officielle de chaque architecture (y compris RGB->BGR
Caffe pour ResNet50 et ImageNet Torch pour DenseNet121).
Ne touche ni à dataset/test, ni aux modèles existants, ni à l'interface.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.preprocessing import IMAGE_SIZE, load_and_preprocess_image

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "dataset" / "train"
MODELS_DIR = BASE_DIR / "models" / "phase5_confirmation"
RESULTS_DIR = BASE_DIR / "results" / "phase5_confirmation"

EXPECTED_CLASSES = ["1000", "10000", "2000", "500", "5000"]
SEEDS = [42, 123, 2026, 77, 99]
ARCHITECTURES = [("resnet50", "ResNet50"), ("densenet121", "DenseNet121")]

BATCH_SIZE = 8
VALIDATION_SPLIT = 0.2
PHASE1_EPOCHS = 10
PHASE1_LR = 1e-3
PHASE2_EPOCHS = 10
PHASE2_LR = 5e-5
UNFREEZE_LAST_N = 30


@keras.saving.register_keras_serializable(package="numa")
class OfficialResNet50Preprocess(layers.Layer):
    """Prétraitement officiel ResNet50 (RGB -> BGR + centrage Caffe ImageNet)."""

    def call(self, inputs):
        return tf.keras.applications.resnet50.preprocess_input(inputs)


def load_all_train_images():
    """Charge une seule fois les 100 images de dataset/train (EXIF + RGB + padding 224x224)."""
    images, labels, paths = [], [], []
    for class_idx, class_name in enumerate(EXPECTED_CLASSES):
        for img_path in sorted((TRAIN_DIR / class_name).iterdir()):
            if img_path.is_file():
                paths.append(img_path)
                images.append(
                    load_and_preprocess_image(
                        img_path,
                        image_size=IMAGE_SIZE,
                        preserve_aspect_ratio=True,
                        add_batch_dim=False,
                    )
                )
                labels.append(class_idx)
    return np.stack(images, axis=0), np.array(labels, dtype=np.int32), paths


def build_model(arch_key: str, num_classes: int):
    augmentation = models.Sequential(
        [
            layers.RandomRotation(0.12),
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.08, 0.08),
            layers.RandomContrast(0.15),
            layers.RandomBrightness(0.15),
        ],
        name="augmentation",
    )

    input_shape = (IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    inputs = layers.Input(shape=input_shape)
    x = augmentation(inputs)

    if arch_key == "resnet50":
        x = OfficialResNet50Preprocess(name="resnet50_preprocess")(x)
        base_model = tf.keras.applications.ResNet50(
            weights="imagenet", include_top=False, input_shape=input_shape
        )
    elif arch_key == "densenet121":
        x = layers.Rescaling(scale=1.0 / 255.0)(x)
        x = layers.Normalization(
            mean=[0.485, 0.456, 0.406],
            variance=[0.229**2, 0.224**2, 0.225**2],
        )(x)
        base_model = tf.keras.applications.DenseNet121(
            weights="imagenet", include_top=False, input_shape=input_shape
        )
    else:
        raise ValueError(arch_key)

    base_model.trainable = False
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=f"numa_p5_{arch_key}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_phase2(model: tf.keras.Model, base_model: tf.keras.Model) -> None:
    base_model.trainable = True
    freeze_until = max(0, len(base_model.layers) - UNFREEZE_LAST_N)
    for idx, layer in enumerate(base_model.layers):
        if idx < freeze_until or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def run_one(arch_key: str, arch_label: str, seed: int, x_all, y_all, paths) -> dict:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    idx_tr, idx_val = train_test_split(
        np.arange(len(paths)),
        test_size=VALIDATION_SPLIT,
        random_state=seed,
        stratify=y_all,
    )
    x_tr, y_tr = x_all[idx_tr], y_all[idx_tr]
    x_val, y_val = x_all[idx_val], y_all[idx_val]
    val_paths = [paths[i] for i in idx_val]

    run_dir = MODELS_DIR / arch_key / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "best_model.keras"
    hist_path = run_dir / "history.json"

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_tr, y_tr))
        .shuffle(buffer_size=len(x_tr), seed=seed)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    t0 = time.perf_counter()
    model, base_model = build_model(arch_key, len(EXPECTED_CLASSES))
    cb1 = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(filepath=str(model_path), monitor="val_loss", save_best_only=True),
    ]
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=PHASE1_EPOCHS, callbacks=cb1, verbose=0)

    unfreeze_phase2(model, base_model)
    cb2 = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(filepath=str(model_path), monitor="val_loss", save_best_only=True),
    ]
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=PHASE2_EPOCHS, callbacks=cb2, verbose=0)
    train_s = time.perf_counter() - t0

    hist_data = {
        "phase1": {k: [float(v) for v in vals] for k, vals in h1.history.items()},
        "phase2": {k: [float(v) for v in vals] for k, vals in h2.history.items()},
    }
    hist_path.write_text(json.dumps(hist_data, indent=4), encoding="utf-8")

    best_model = tf.keras.models.load_model(model_path)
    # Mesure inférence CPU vectorisée (1 passe sur les 20 images de validation)
    t_inf = time.perf_counter()
    probs = best_model.predict(x_val, batch_size=len(x_val), verbose=0)
    avg_inf_ms = ((time.perf_counter() - t_inf) / len(x_val)) * 1000.0

    preds = np.argmax(probs, axis=1)
    val_acc = float(accuracy_score(y_val, preds))
    val_loss = float(tf.keras.losses.sparse_categorical_crossentropy(y_val, probs).numpy().mean())
    rep = classification_report(
        y_val, preds, labels=list(range(len(EXPECTED_CLASSES))),
        target_names=EXPECTED_CLASSES, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(y_val, preds, labels=list(range(len(EXPECTED_CLASSES))))
    size_mb = model_path.stat().st_size / (1024 * 1024)

    # Compter confusions 5000 <-> 10000
    idx_5000 = EXPECTED_CLASSES.index("5000")
    idx_10000 = EXPECTED_CLASSES.index("10000")
    conf_5k_10k = int(cm[idx_5000, idx_10000] + cm[idx_10000, idx_5000])

    print(
        f"  [{arch_label} | seed={seed}] val_acc={val_acc*100:.1f}% | val_loss={val_loss:.4f} | "
        f"macro_f1={rep['macro avg']['f1-score']:.3f} | 5k<->10k={conf_5k_10k} | "
        f"train={train_s:.1f}s | inf={avg_inf_ms:.1f}ms | size={size_mb:.1f}MB",
        flush=True,
    )

    return {
        "arch_key": arch_key,
        "arch": arch_label,
        "seed": seed,
        "train_acc": round(float(hist_data["phase2"]["accuracy"][-1]) * 100, 2),
        "train_loss": round(float(hist_data["phase2"]["loss"][-1]), 4),
        "val_acc": round(val_acc * 100, 2),
        "val_loss": round(val_loss, 4),
        "macro_precision": round(float(rep["macro avg"]["precision"]), 4),
        "macro_recall": round(float(rep["macro avg"]["recall"]), 4),
        "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
        "conf_5k_10k": conf_5k_10k,
        "train_s": round(train_s, 1),
        "inf_ms": round(avg_inf_ms, 1),
        "size_mb": round(size_mb, 2),
        "per_class": {
            c: {
                "p": round(float(rep[c]["precision"]), 3),
                "r": round(float(rep[c]["recall"]), 3),
                "f1": round(float(rep[c]["f1-score"]), 3),
            }
            for c in EXPECTED_CLASSES
        },
        "cm": cm.tolist(),
        "history": hist_data,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    x_all, y_all, paths = load_all_train_images()

    runs = []
    for seed in SEEDS:
        for arch_key, arch_label in ARCHITECTURES:
            runs.append(run_one(arch_key, arch_label, seed, x_all, y_all, paths))

    # CSV par graine
    with open(RESULTS_DIR / "metrics_by_seed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "arch", "seed", "train_acc", "train_loss", "val_acc", "val_loss",
            "macro_precision", "macro_recall", "macro_f1", "conf_5k_10k",
            "train_s", "inf_ms", "size_mb",
        ])
        for r in runs:
            w.writerow([
                r["arch"], r["seed"], r["train_acc"], r["train_loss"], r["val_acc"],
                r["val_loss"], r["macro_precision"], r["macro_recall"], r["macro_f1"],
                r["conf_5k_10k"], r["train_s"], r["inf_ms"], r["size_mb"],
            ])

    # Agrégats (moyenne, écart-type, min, max)
    aggregates = {}
    for arch_key, arch_label in ARCHITECTURES:
        sub = [r for r in runs if r["arch_key"] == arch_key]
        metrics_keys = ["val_acc", "val_loss", "macro_precision", "macro_recall", "macro_f1", "train_s", "inf_ms", "size_mb"]
        stats = {}
        for mk in metrics_keys:
            vals = [r[mk] for r in sub]
            stats[mk] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }
        cm_sum = np.sum([np.array(r["cm"]) for r in sub], axis=0)
        stats["total_conf_5k_10k"] = int(sum(r["conf_5k_10k"] for r in sub))
        stats["cm_sum"] = cm_sum.tolist()
        aggregates[arch_label] = stats

    summary = {
        "seeds": SEEDS,
        "aggregates": aggregates,
        "runs": [{k: v for k, v in r.items() if k != "history"} for r in runs],
    }
    (RESULTS_DIR / "confirmation_summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    # Matrices de confusion cumulées sur les 5 graines (100 prédictions val au total par archi)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (_, arch_label) in zip(axes, ARCHITECTURES):
        cm_sum = np.array(aggregates[arch_label]["cm_sum"])
        ConfusionMatrixDisplay(cm_sum, display_labels=EXPECTED_CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
        m_acc = aggregates[arch_label]["val_acc"]["mean"]
        s_acc = aggregates[arch_label]["val_acc"]["std"]
        ax.set_title(f"{arch_label} (cumul 5 graines)\nval_acc={m_acc:.1f}% ± {s_acc:.1f}%")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=170)
    plt.close()

    # Courbes moyennes de validation
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (_, arch_label), col in zip(ARCHITECTURES, ["#123C32", "#98432C"]):
        sub = [r for r in runs if r["arch"] == arch_label]
        for r in sub:
            va = r["history"]["phase1"]["val_accuracy"] + r["history"]["phase2"]["val_accuracy"]
            vl = r["history"]["phase1"]["val_loss"] + r["history"]["phase2"]["val_loss"]
            axes[0].plot(va, color=col, alpha=0.35, linewidth=1.2)
            axes[1].plot(vl, color=col, alpha=0.35, linewidth=1.2)
        axes[0].plot([], [], color=col, label=arch_label, linewidth=2)
        axes[1].plot([], [], color=col, label=arch_label, linewidth=2)
    axes[0].set_title("Validation Accuracy (5 graines)")
    axes[0].set_xlabel("Époque")
    axes[0].legend()
    axes[1].set_title("Validation Loss (5 graines)")
    axes[1].set_xlabel("Époque")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "learning_curves.png", dpi=170)
    plt.close()

    print("\nPHASE5_CONFIRMATION=OK", flush=True)


if __name__ == "__main__":
    main()
