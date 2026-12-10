"""Entraînement en deux phases du modèle ResNet50 pour NUMA.

Aligné sur le protocole validé en Phase 5 (prétraitement officiel ResNet50,
padding bilinéaire 224x224, split stratifié 80/20, fine-tuning avec
BatchNormalization gelées). Les sorties sont enregistrées sous un nom dédié
pour ne pas écraser le modèle final déjà validé (models/fcfa_resnet50.keras).
"""

from __future__ import annotations

import os

# Désactive oneDNN avant l'import TensorFlow (cohérent avec predire.py).
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.preprocessing import (
    IMAGE_SIZE,
    OfficialResNet50Preprocess,
    load_and_preprocess_image,
)

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "dataset" / "train"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Chemin dédié pour ne jamais écraser models/fcfa_resnet50.keras
MODEL_OUTPUT_PATH = MODEL_DIR / "fcfa_resnet50_retrained.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
HISTORY_OUTPUT_PATH = RESULTS_DIR / "training_history_resnet50.json"

BATCH_SIZE = 8
VALIDATION_SPLIT = 0.2
SEED = 42
PRESERVE_ASPECT_RATIO = True

# Paramètres issus du protocole ResNet50 validé (Phase 5)
PHASE1_EPOCHS = 10
PHASE1_LR = 1e-3

PHASE2_EPOCHS = 10
PHASE2_LR = 5e-5
UNFREEZE_LAST_N_LAYERS = 30

EXPECTED_CLASSES = ["1000", "10000", "2000", "500", "5000"]


# Chargement des données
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


# Construction du modèle ResNet50
def build_model(number_of_classes: int):
    """Construit ResNet50 avec augmentation réaliste et prétraitement officiel Caffe."""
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
    base_model = tf.keras.applications.ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = augmentation(inputs)
    x = OfficialResNet50Preprocess(name="resnet50_preprocess")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(number_of_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="fcfa_resnet50")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def configure_phase2_fine_tuning(model: tf.keras.Model, base_model: tf.keras.Model) -> None:
    """Dégèle les dernières couches de ResNet50 en gardant les BatchNormalization gelées."""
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


# Entraînement en deux phases
def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nChargement du dataset (prétraitement unifié avec padding)...")
    train_ds, val_ds, class_names = load_datasets()
    print("Classes :", class_names)

    model, base_model = build_model(len(class_names))

    # Phase 1 : tête de classification (backbone gelé)
    print(f"\nPhase 1 : backbone gelé ({PHASE1_EPOCHS} époques max, lr={PHASE1_LR})")
    phase1_callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=str(MODEL_OUTPUT_PATH),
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

    # Phase 2 : fine-tuning progressif
    print(
        f"\nPhase 2 : fine-tuning ({UNFREEZE_LAST_N_LAYERS} dernières couches, "
        f"BatchNorm gelées, lr={PHASE2_LR})"
    )
    configure_phase2_fine_tuning(model, base_model)
    phase2_callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=str(MODEL_OUTPUT_PATH),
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

    # Export allégé sans optimiseur (cohérent avec la limite GitHub < 100 Mo)
    best_model = tf.keras.models.load_model(
        MODEL_OUTPUT_PATH,
        custom_objects={"OfficialResNet50Preprocess": OfficialResNet50Preprocess},
        compile=False,
    )
    best_model.save(MODEL_OUTPUT_PATH, include_optimizer=False)

    # Sauvegarde séparée de l'historique ResNet50
    history_payload = {
        "config": {
            "architecture": "ResNet50",
            "preserve_aspect_ratio": PRESERVE_ASPECT_RATIO,
            "batch_size": BATCH_SIZE,
            "validation_split": VALIDATION_SPLIT,
            "seed": SEED,
            "phase1_epochs": PHASE1_EPOCHS,
            "phase1_lr": PHASE1_LR,
            "phase2_epochs": PHASE2_EPOCHS,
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
    with open(HISTORY_OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(history_payload, file, indent=4)

    print("\nEntraînement ResNet50 terminé.")
    print(f"Modèle généré : {MODEL_OUTPUT_PATH}")
    print(f"Historique    : {HISTORY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
