"""Entraînement en deux phases de MobileNetV2 (candidat v2) pour Numa.

- Préserve intégralement models/fcfa_mobilenetv2.keras (v1).
- Sauvegarde le modèle candidat sous models/fcfa_mobilenetv2_v2.keras.
- Enregistre l'historique sous results/training_history_v2.json.
- Utilise le prétraitement unifié src/preprocessing.py (EXIF + RGB +
  redimensionnement bilinéaire avec padding).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.preprocessing import IMAGE_SIZE, load_and_preprocess_image

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "dataset" / "train"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Protection du modèle v1 : le candidat est sauvegardé séparément
MODEL_V2_PATH = MODEL_DIR / "fcfa_mobilenetv2_v2.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
HISTORY_V2_PATH = RESULTS_DIR / "training_history_v2.json"

BATCH_SIZE = 8
VALIDATION_SPLIT = 0.2
SEED = 42
PRESERVE_ASPECT_RATIO = True

# Phase 1 : tête de classification (backbone gelé)
PHASE1_EPOCHS = 15
PHASE1_LR = 1e-3

# Phase 2 : fine-tuning progressif des dernières couches (BatchNorm gelées)
PHASE2_EPOCHS = 15
PHASE2_LR = 5e-5
UNFREEZE_LAST_N_LAYERS = 30

EXPECTED_CLASSES = ["1000", "10000", "2000", "500", "5000"]


# ============================================================
# 2. CHARGEMENT DES DONNEES (PRETRAITEMENT UNIFIE)
# ============================================================

def load_datasets():
    """Charge dataset/train avec prétraitement unifié et split stratifié 80/20."""
    class_names = sorted(
        d.name for d in TRAIN_DIR.iterdir() if d.is_dir()
    )
    if class_names != EXPECTED_CLASSES:
        raise ValueError(
            f"Classes inattendues : {class_names}. "
            f"Classes attendues : {EXPECTED_CLASSES}"
        )

    images = []
    labels = []
    for class_idx, class_name in enumerate(class_names):
        class_dir = TRAIN_DIR / class_name
        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file():
                images.append(
                    load_and_preprocess_image(
                        img_path,
                        image_size=IMAGE_SIZE,
                        preserve_aspect_ratio=PRESERVE_ASPECT_RATIO,
                        add_batch_dim=False,
                    )
                )
                labels.append(class_idx)

    x_all = np.stack(images, axis=0)
    y_all = np.array(labels, dtype=np.int32)

    x_train, x_val, y_train, y_val = train_test_split(
        x_all,
        y_all,
        test_size=VALIDATION_SPLIT,
        random_state=SEED,
        stratify=y_all,
    )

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

    return train_ds, val_ds, class_names


# ============================================================
# 3. CONSTRUCTION DU MODELE (AUGMENTATION REALISTE + MOBILENETV2)
# ============================================================

def build_model(number_of_classes: int):
    """Construit MobileNetV2 avec augmentation réaliste et normalisation [-1, 1]."""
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

    base_model = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    x = augmentation(inputs)
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(number_of_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="fcfa_mobilenetv2_v2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def configure_phase2_fine_tuning(model: tf.keras.Model, base_model: tf.keras.Model) -> None:
    """Dégèle les dernières couches du backbone tout en gardant BatchNorm gelées."""
    base_model.trainable = True
    freeze_until = max(0, len(base_model.layers) - UNFREEZE_LAST_N_LAYERS)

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


# ============================================================
# 4. ENTRAINEMENT EN DEUX PHASES
# ============================================================

def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nChargement du dataset (prétraitement unifié avec padding)...")
    train_ds, val_ds, class_names = load_datasets()
    print("Classes :", class_names)

    model, base_model = build_model(len(class_names))

    # --- PHASE 1 : Tête de classification (backbone gelé) ---
    print(f"\n=== PHASE 1 : Backbone gelé ({PHASE1_EPOCHS} époques max, lr={PHASE1_LR}) ===")
    phase1_callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=str(MODEL_V2_PATH),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]
    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        callbacks=phase1_callbacks,
    )

    # --- PHASE 2 : Fine-tuning progressif ---
    print(
        f"\n=== PHASE 2 : Fine-tuning ({UNFREEZE_LAST_N_LAYERS} dernières couches, "
        f"BatchNorm gelées, lr={PHASE2_LR}) ==="
    )
    configure_phase2_fine_tuning(model, base_model)
    phase2_callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=str(MODEL_V2_PATH),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]
    hist2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE2_EPOCHS,
        callbacks=phase2_callbacks,
    )

    # Sauvegarde séparée de l'historique v2
    history_payload = {
        "config": {
            "preserve_aspect_ratio": PRESERVE_ASPECT_RATIO,
            "batch_size": BATCH_SIZE,
            "validation_split": VALIDATION_SPLIT,
            "seed": SEED,
            "phase1_lr": PHASE1_LR,
            "phase2_lr": PHASE2_LR,
            "unfreeze_last_n_layers": UNFREEZE_LAST_N_LAYERS,
        },
        "phase1": {
            k: [float(v) for v in vals] for k, vals in hist1.history.items()
        },
        "phase2": {
            k: [float(v) for v in vals] for k, vals in hist2.history.items()
        },
    }
    with open(HISTORY_V2_PATH, "w", encoding="utf-8") as file:
        json.dump(history_payload, file, indent=4)

    print("\n====================================")
    print("ENTRAINEMENT V2 TERMINE")
    print("====================================")
    print(f"Modèle candidat : {MODEL_V2_PATH}")
    print(f"Historique v2   : {HISTORY_V2_PATH}")


if __name__ == "__main__":
    main()
