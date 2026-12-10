
import os

# Désactive oneDNN avant l'import TensorFlow (évite une latence élevée sur batch=1 CPU Windows).
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.preprocessing import (
    IMAGE_SIZE,
    OfficialResNet50Preprocess,
    load_and_preprocess_image,
)


# Configuration

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fcfa_resnet50.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"
PRESERVE_ASPECT_RATIO = True

# Seuil minimal de confiance pour valider une prédiction
CONFIDENCE_THRESHOLD = 0.70

_MODEL_CACHE = None
_INFER_FN_CACHE = None


# Chargement du modèle et cache d'inférence

def load_model_and_classes():

    global _MODEL_CACHE

    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modèle introuvable.")

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError("Fichier des classes introuvable.")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"OfficialResNet50Preprocess": OfficialResNet50Preprocess},
        compile=False,
    )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    _MODEL_CACHE = (model, class_names)
    return _MODEL_CACHE


def _get_infer_fn(model):

    global _INFER_FN_CACHE

    if _INFER_FN_CACHE is None:
        @tf.function(
            input_signature=[
                tf.TensorSpec(
                    shape=(1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                    dtype=tf.float32,
                )
            ]
        )
        def _infer(inputs):
            return model(inputs, training=False)

        _INFER_FN_CACHE = _infer

    return _INFER_FN_CACHE


# Prétraitement de l'image

def prepare_image(image_path, preserve_aspect_ratio=PRESERVE_ASPECT_RATIO):

    return load_and_preprocess_image(
        image_path,
        image_size=IMAGE_SIZE,
        preserve_aspect_ratio=preserve_aspect_ratio,
        add_batch_dim=True,
    )


# Prédiction

def predict_banknote(image_path):

    model, class_names = load_model_and_classes()
    infer_fn = _get_infer_fn(model)

    image = prepare_image(image_path)

    predictions = infer_fn(
        tf.convert_to_tensor(image, dtype=tf.float32)
    ).numpy()[0]

    predicted_index = int(np.argmax(predictions))

    confidence = float(predictions[predicted_index])

    predicted_class = class_names[predicted_index]

    if confidence < CONFIDENCE_THRESHOLD:

        print("\nReprends la photo")
        print(f"Confiance obtenue : {confidence * 100:.2f} %")

        return {
            "status": "low_confidence",
            "denomination": None,
            "predicted_class": predicted_class,
            "confidence": confidence,
        }

    else:

        denomination = f"{int(predicted_class):,}".replace(",", " ")

        print(f"\nBillet détecté : {denomination} FCFA")
        print(f"Confiance : {confidence * 100:.2f} %")

        return {
            "status": "detected",
            "denomination": denomination,
            "predicted_class": predicted_class,
            "confidence": confidence,
        }


# Exécution en ligne de commande

if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Utilisation : python predire.py photo.jpg")
        sys.exit(1)

    try:
        predict_banknote(sys.argv[1])

    except Exception as error:
        print(f"Erreur : {error}")
        sys.exit(1)
