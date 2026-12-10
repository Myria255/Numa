"""Évaluation du modèle ResNet50 de NUMA sur le jeu de test réservé.

Utilise le prétraitement unifié (EXIF, RGB, padding bilinéaire 224x224) et la
couche OfficialResNet50Preprocess intégrée au modèle final. Les fichiers
générés sont enregistrés dans results/resnet50_evaluation/ afin de préserver
les résultats historiques de la Phase 6 (results/phase6_integration/).
"""

from __future__ import annotations

import os

# Désactive oneDNN avant l'import TensorFlow (cohérent avec predire.py).
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import json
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

from src.preprocessing import (
    IMAGE_SIZE,
    OfficialResNet50Preprocess,
    load_and_preprocess_image,
)

# Configuration
BASE_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = BASE_DIR / "dataset" / "test"
MODEL_PATH = BASE_DIR / "models" / "fcfa_resnet50.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"

# Dossier dédié pour ne jamais écraser les résultats historiques de la Phase 6
RESULTS_DIR = BASE_DIR / "results" / "resnet50_evaluation"

BATCH_SIZE = 8
PRESERVE_ASPECT_RATIO = True


def load_class_names(class_names_path: Path = CLASS_NAMES_PATH) -> list[str]:
    """Charge l'ordre officiel des classes depuis models/class_names.json."""
    if not class_names_path.exists():
        raise FileNotFoundError(f"Fichier des classes introuvable : {class_names_path}")

    with open(class_names_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_evaluation_model(model_path: Path = MODEL_PATH) -> tf.keras.Model:
    """Charge le modèle ResNet50 avec sa couche de prétraitement personnalisée."""
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path}")

    return tf.keras.models.load_model(
        model_path,
        custom_objects={"OfficialResNet50Preprocess": OfficialResNet50Preprocess},
        compile=False,
    )


def load_test_dataset(
    test_dir: Path = TEST_DIR,
    class_names: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Charge dataset/test avec le prétraitement unifié dans l'ordre des classes."""
    if class_names is None:
        class_names = load_class_names()

    file_paths: list[str] = []
    true_labels: list[int] = []
    images: list[np.ndarray] = []

    for class_idx, class_name in enumerate(class_names):
        class_dir = test_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Dossier de classe introuvable : {class_dir}")

        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file():
                file_paths.append(str(img_path))
                true_labels.append(class_idx)
                images.append(
                    load_and_preprocess_image(
                        img_path,
                        image_size=IMAGE_SIZE,
                        preserve_aspect_ratio=PRESERVE_ASPECT_RATIO,
                        add_batch_dim=False,
                    )
                )

    if not images:
        raise ValueError(f"Aucune image trouvée dans {test_dir}")

    return (
        np.stack(images, axis=0),
        np.array(true_labels, dtype=np.int32),
        file_paths,
    )


def compute_metrics(
    true_labels: np.ndarray,
    predictions: np.ndarray,
    class_names: list[str],
    file_paths: list[str],
) -> dict:
    """Calcule l'accuracy, le rapport de classification, la matrice et les erreurs."""
    predicted_labels = np.argmax(predictions, axis=1)
    label_indices = list(range(len(class_names)))

    accuracy = float(accuracy_score(true_labels, predicted_labels))
    report_text = classification_report(
        true_labels,
        predicted_labels,
        labels=label_indices,
        target_names=class_names,
        zero_division=0,
    )
    report_dict = classification_report(
        true_labels,
        predicted_labels,
        labels=label_indices,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=label_indices,
    )

    errors = []
    for index, (true_label, predicted_label) in enumerate(
        zip(true_labels, predicted_labels)
    ):
        if true_label != predicted_label:
            errors.append(
                {
                    "index": int(index),
                    "image_path": file_paths[index],
                    "true_class": class_names[int(true_label)],
                    "predicted_class": class_names[int(predicted_label)],
                    "confidence": float(predictions[index][predicted_label]),
                }
            )

    return {
        "accuracy": accuracy,
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "report_text": report_text,
        "report_dict": report_dict,
        "confusion_matrix": matrix,
        "errors": errors,
    }


def main(results_dir: Path = RESULTS_DIR) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Chargement du modèle ResNet50...")
    model = load_evaluation_model(MODEL_PATH)
    class_names = load_class_names(CLASS_NAMES_PATH)

    num_outputs = int(model.output_shape[-1])
    if num_outputs != len(class_names):
        raise ValueError(
            f"Incohérence de classes : le modèle retourne {num_outputs} sorties "
            f"pour {len(class_names)} classes dans {CLASS_NAMES_PATH}."
        )

    print("Classes :", class_names)
    print("\nChargement du jeu de test (prétraitement unifié avec padding)...")
    x_test, true_labels, file_paths = load_test_dataset(TEST_DIR, class_names)

    print(f"\nPrédiction des {len(x_test)} images...")
    predictions = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)

    metrics = compute_metrics(true_labels, predictions, class_names, file_paths)
    accuracy = metrics["accuracy"]
    report_text = metrics["report_text"]
    matrix = metrics["confusion_matrix"]
    errors = metrics["errors"]

    print(f"\nACCURACY TEST : {accuracy * 100:.2f} %")
    print(f"MACRO F1-SCORE : {metrics['macro_f1']:.4f}")
    print("\nRapport de classification :")
    print(report_text)

    report_path = results_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as file:
        file.write(f"Modèle : {MODEL_PATH.name}\n")
        file.write(f"Accuracy : {accuracy * 100:.2f} %\n")
        file.write(f"Macro F1-score : {metrics['macro_f1']:.4f}\n\n")
        file.write(report_text)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    display.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Matrice de confusion - NUMA (ResNet50)")
    plt.tight_layout()

    matrix_path = results_dir / "confusion_matrix.png"
    plt.savefig(matrix_path, dpi=300)
    plt.close(fig)

    errors_path = results_dir / "misclassified_images.json"
    with open(errors_path, "w", encoding="utf-8") as file:
        json.dump(errors, file, indent=4, ensure_ascii=False)

    print(f"\nNombre d'images mal classées : {len(errors)}/{len(x_test)}")
    print("\nFichiers générés :")
    print(f"- {report_path}")
    print(f"- {matrix_path}")
    print(f"- {errors_path}")


if __name__ == "__main__":
    main()
