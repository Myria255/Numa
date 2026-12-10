
from pathlib import Path
import json

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.preprocessing import IMAGE_SIZE, load_and_preprocess_image

# Configuration
TEST_DIR = Path("dataset/test")
MODEL_PATH = Path("models/fcfa_mobilenetv2.keras")
CLASS_NAMES_PATH = Path("models/class_names.json")
RESULTS_DIR = Path("results")

BATCH_SIZE = 8
PRESERVE_ASPECT_RATIO = False


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Chargement du modèle...")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    print("Classes :", class_names)

    print("\nChargement du jeu de test...")

    file_paths = []
    true_labels = []
    images = []

    for class_idx, class_name in enumerate(class_names):
        class_dir = TEST_DIR / class_name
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

    true_labels = np.array(true_labels, dtype=np.int32)
    x_test = np.stack(images, axis=0)

    print("\nPrédiction des images...")

    predictions = model.predict(x_test, batch_size=BATCH_SIZE)

    predicted_labels = np.argmax(predictions, axis=1)

    # Accuracy globale
    accuracy = accuracy_score(true_labels, predicted_labels)

    print("\n====================================")
    print(f"ACCURACY TEST : {accuracy * 100:.2f} %")
    print("====================================")

    # Rapport de classification
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    print("\nRapport de classification :")
    print(report)

    with open(
        RESULTS_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(f"Accuracy : {accuracy * 100:.2f} %\n\n")
        file.write(report)

    # Matrice de confusion
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(len(class_names)))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title("Matrice de confusion - Reconnaissance FCFA")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Identification des erreurs
    errors = []

    for index, (true_label, predicted_label) in enumerate(
        zip(true_labels, predicted_labels)
    ):

        if true_label != predicted_label:

            errors.append({
            "index": int(index),
            "image_path": file_paths[index],
            "true_class": class_names[int(true_label)],
            "predicted_class": class_names[int(predicted_label)],
            "confidence": float(
                predictions[index][predicted_label]
            )
        })

    with open(
        RESULTS_DIR / "misclassified_images.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(errors, file, indent=4, ensure_ascii=False)

    print("\nNombre d'images mal classées :", len(errors))

    print("\nFichiers générés :")
    print("- results/classification_report.txt")
    print("- results/confusion_matrix.png")
    print("- results/misclassified_images.json")


if __name__ == "__main__":
    main()
