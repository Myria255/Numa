"""Phase 4 — Benchmark comparatif multi-architectures pour Numa.

Compare séquentiellement 5 architectures ImageNet sur le même split stratifié
80/20 (SEED=42) de dataset/train avec padding bilinéaire 224x224 :
1. MobileNetV2
2. EfficientNetB0
3. ResNet50
4. DenseNet121
5. InceptionV3

Ne touche ni à dataset/test, ni aux modèles existants, ni à l'interface.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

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
BENCH_MODELS_DIR = BASE_DIR / "models" / "benchmark"
RESULTS_DIR = BASE_DIR / "results" / "phase4_benchmark"

EXPECTED_CLASSES = ["1000", "10000", "2000", "500", "5000"]
BATCH_SIZE = 8
VALIDATION_SPLIT = 0.2
SEED = 42

PHASE1_EPOCHS = 12
PHASE1_LR = 1e-3
PHASE2_EPOCHS = 12
PHASE2_LR = 5e-5
UNFREEZE_LAST_N = 30

ARCHITECTURES = [
    ("mobilenetv2", "MobileNetV2"),
    ("efficientnetb0", "EfficientNetB0"),
    ("resnet50", "ResNet50"),
    ("densenet121", "DenseNet121"),
    ("inceptionv3", "InceptionV3"),
]


def load_stratified_split():
    """Charge dataset/train (padding 224x224) avec split stratifié 80/20."""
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

    x_all = np.stack(images, axis=0)
    y_all = np.array(labels, dtype=np.int32)
    idx_tr, idx_val = train_test_split(
        np.arange(len(paths)),
        test_size=VALIDATION_SPLIT,
        random_state=SEED,
        stratify=y_all,
    )
    return (
        x_all[idx_tr],
        y_all[idx_tr],
        x_all[idx_val],
        y_all[idx_val],
        [paths[i] for i in idx_val],
    )


def _apply_arch_preprocessing(arch_key: str, x: tf.Tensor) -> tf.Tensor:
    """Applique la normalisation attendue par chaque architecture."""
    if arch_key in ("mobilenetv2", "inceptionv3"):
        return layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(x)
    if arch_key == "efficientnetb0":
        return x  # Normalisation [0, 255] intégrée dans EfficientNetB0
    if arch_key == "densenet121":
        x = layers.Rescaling(scale=1.0 / 255.0)(x)
        return layers.Normalization(
            mean=[0.485, 0.456, 0.406],
            variance=[0.229**2, 0.224**2, 0.225**2],
        )(x)
    if arch_key == "resnet50":
        # Centrage ImageNet (canaux RGB) sans Lambda non sérialisable
        return layers.Normalization(
            mean=[123.68, 116.779, 103.939],
            variance=[1.0, 1.0, 1.0],
        )(x)
    raise ValueError(f"Architecture inconnue : {arch_key}")


def build_arch_model(arch_key: str, num_classes: int):
    """Construit le modèle complet avec augmentation réaliste et backbone gelé."""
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
    builders = {
        "mobilenetv2": tf.keras.applications.MobileNetV2,
        "efficientnetb0": tf.keras.applications.EfficientNetB0,
        "resnet50": tf.keras.applications.ResNet50,
        "densenet121": tf.keras.applications.DenseNet121,
        "inceptionv3": tf.keras.applications.InceptionV3,
    }
    base_model = builders[arch_key](
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = augmentation(inputs)
    x = _apply_arch_preprocessing(arch_key, x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=f"numa_{arch_key}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_for_phase2(model: tf.keras.Model, base_model: tf.keras.Model) -> None:
    """Dégèle les 30 dernières couches (BatchNormalization maintenues gelées)."""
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


def run_single_architecture(
    arch_key: str,
    arch_label: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    val_paths: list[Path],
) -> dict:
    """Entraîne, sauvegarde et évalue une architecture sur le split validation."""
    print(f"\n==================== {arch_label} ====================")
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    arch_dir = BENCH_MODELS_DIR / arch_key
    arch_dir.mkdir(parents=True, exist_ok=True)
    model_path = arch_dir / "best_model.keras"
    hist_path = arch_dir / "history.json"

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=len(x_train), seed=SEED)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    t0 = time.perf_counter()
    model, base_model = build_arch_model(arch_key, len(EXPECTED_CLASSES))

    cb1 = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ModelCheckpoint(filepath=str(model_path), monitor="val_loss", save_best_only=True),
    ]
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=PHASE1_EPOCHS, callbacks=cb1, verbose=0)

    unfreeze_for_phase2(model, base_model)
    cb2 = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ModelCheckpoint(filepath=str(model_path), monitor="val_loss", save_best_only=True),
    ]
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=PHASE2_EPOCHS, callbacks=cb2, verbose=0)
    train_seconds = time.perf_counter() - t0

    history_data = {
        "phase1": {k: [float(v) for v in vals] for k, vals in h1.history.items()},
        "phase2": {k: [float(v) for v in vals] for k, vals in h2.history.items()},
    }
    hist_path.write_text(json.dumps(history_data, indent=4), encoding="utf-8")

    # Rechargement du meilleur modèle sauvegardé et mesure inférence
    best_model = tf.keras.models.load_model(model_path)
    _ = best_model.predict(x_val[:1], verbose=0)  # warm-up
    t_inf = time.perf_counter()
    probs = best_model.predict(x_val, batch_size=1, verbose=0)
    avg_inf_ms = ((time.perf_counter() - t_inf) / len(x_val)) * 1000.0

    preds = np.argmax(probs, axis=1)
    val_acc = float(accuracy_score(y_val, preds))
    val_loss = float(tf.keras.losses.sparse_categorical_crossentropy(y_val, probs).numpy().mean())

    report_dict = classification_report(
        y_val,
        preds,
        labels=list(range(len(EXPECTED_CLASSES))),
        target_names=EXPECTED_CLASSES,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_val, preds, labels=list(range(len(EXPECTED_CLASSES))))
    size_mb = model_path.stat().st_size / (1024 * 1024)

    train_acc_last = float(history_data["phase2"]["accuracy"][-1])
    train_loss_last = float(history_data["phase2"]["loss"][-1])

    errors = []
    for i, (t, p) in enumerate(zip(y_val, preds)):
        if t != p:
            errors.append({
                "file": val_paths[i].name,
                "true": EXPECTED_CLASSES[int(t)],
                "pred": EXPECTED_CLASSES[int(p)],
                "conf": round(float(probs[i, p]) * 100, 2),
            })

    print(
        f"  {arch_label}: val_acc={val_acc*100:.1f}% | val_loss={val_loss:.4f} | "
        f"macro_f1={report_dict['macro avg']['f1-score']:.3f} | "
        f"train={train_seconds:.1f}s | inf={avg_inf_ms:.1f}ms | size={size_mb:.1f}MB"
    )

    return {
        "key": arch_key,
        "name": arch_label,
        "train_acc": round(train_acc_last * 100, 2),
        "train_loss": round(train_loss_last, 4),
        "val_acc": round(val_acc * 100, 2),
        "val_loss": round(val_loss, 4),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "train_seconds": round(train_seconds, 1),
        "avg_inf_ms": round(avg_inf_ms, 1),
        "size_mb": round(size_mb, 2),
        "per_class": {
            c: {
                "precision": round(float(report_dict[c]["precision"]), 3),
                "recall": round(float(report_dict[c]["recall"]), 3),
                "f1": round(float(report_dict[c]["f1-score"]), 3),
            }
            for c in EXPECTED_CLASSES
        },
        "cm": cm.tolist(),
        "errors": errors,
        "history": history_data,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_val, y_val, val_paths = load_stratified_split()
    all_results = []

    for arch_key, arch_label in ARCHITECTURES:
        res = run_single_architecture(
            arch_key, arch_label, x_train, y_train, x_val, y_val, val_paths
        )
        all_results.append(res)

    # 1. CSV comparatif
    csv_path = RESULTS_DIR / "metrics_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "architecture", "train_acc_pct", "train_loss", "val_acc_pct", "val_loss",
            "macro_f1", "train_seconds", "avg_inf_ms", "size_mb",
        ])
        for r in all_results:
            writer.writerow([
                r["name"], r["train_acc"], r["train_loss"], r["val_acc"], r["val_loss"],
                r["macro_f1"], r["train_seconds"], r["avg_inf_ms"], r["size_mb"],
            ])

    # 2. JSON complet (sans doublonner les historiques complets)
    summary_clean = [{k: v for k, v in r.items() if k != "history"} for r in all_results]
    (RESULTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(summary_clean, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Matrices de confusion (1x5)
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2))
    for ax, r in zip(axes, all_results):
        ConfusionMatrixDisplay(np.array(r["cm"]), display_labels=EXPECTED_CLASSES).plot(
            ax=ax, cmap="Blues", colorbar=False
        )
        ax.set_title(f"{r['name']}\nval_acc={r['val_acc']}% | F1={r['macro_f1']:.2f}", fontsize=10)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=170)
    plt.close()

    # 4. Courbes d'apprentissage
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = ["#123C32", "#98432C", "#2B5B84", "#B8860B", "#6A4C93"]
    for r, col in zip(all_results, colors):
        h = r["history"]
        va = h["phase1"]["val_accuracy"] + h["phase2"]["val_accuracy"]
        vl = h["phase1"]["val_loss"] + h["phase2"]["val_loss"]
        axes[0].plot(va, label=r["name"], color=col, linewidth=2)
        axes[1].plot(vl, label=r["name"], color=col, linewidth=2)
    axes[0].set_title("Validation Accuracy (Phase 1 + Phase 2)")
    axes[0].set_xlabel("Époque")
    axes[0].legend()
    axes[1].set_title("Validation Loss (Phase 1 + Phase 2)")
    axes[1].set_xlabel("Époque")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "learning_curves.png", dpi=170)
    plt.close()

    print("\nBENCHMARK_PHASE4=OK")


if __name__ == "__main__":
    main()
