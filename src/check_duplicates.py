
from pathlib import Path
import csv
import hashlib
import itertools

import cv2
import numpy as np
from PIL import Image

SOURCE = Path("dataset/raw")
INDEX_FILE = Path("results/image_index.csv")
OUTPUT_FILE = Path("results/duplicate_candidates.csv")

# Seuil de similarité : les résultats sont des candidats à vérifier.
SIMILARITY_THRESHOLD = 0.90


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(path):
    with Image.open(path) as image:
        image = image.convert("L").resize((32, 32))
        pixels = np.asarray(image, dtype=np.float32)

    transformed = cv2.dct(pixels)
    low_frequency = transformed[:8, :8]

    values = low_frequency.flatten()
    median = np.median(values[1:])

    bits = values > median

    return bits


def similarity(hash_a, hash_b):
    distance = np.count_nonzero(hash_a != hash_b)
    return 1 - distance / len(hash_a)


def main():
    with INDEX_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file, delimiter=";")
        records = list(reader)

    groups = {}

    for record in records:
        denomination = record["denomination"]
        path = SOURCE / record["relative_path"]

        if not path.exists():
            print(f"Fichier introuvable : {path}")
            continue

        groups.setdefault(denomination, []).append({
            "id": record["id"],
            "filename": record["filename"],
            "path": path,
        })

    hashes = {}
    exact_hashes = {}

    for denomination, images in groups.items():
        for item in images:
            path = item["path"]

            hashes[str(path)] = perceptual_hash(path)
            exact_hashes[str(path)] = sha256_file(path)

    candidates = []

    for denomination, images in groups.items():
        for first, second in itertools.combinations(images, 2):
            path_a = str(first["path"])
            path_b = str(second["path"])

            score = similarity(
                hashes[path_a],
                hashes[path_b]
            )

            exact = (
                exact_hashes[path_a] == exact_hashes[path_b]
            )

            if exact or score >= SIMILARITY_THRESHOLD:
                candidates.append({
                    "denomination": denomination,
                    "id_1": first["id"],
                    "filename_1": first["filename"],
                    "id_2": second["id"],
                    "filename_2": second["filename"],
                    "similarity": round(score, 4),
                    "exact_duplicate": exact,
                })

    with OUTPUT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        columns = [
            "denomination",
            "id_1",
            "filename_1",
            "id_2",
            "filename_2",
            "similarity",
            "exact_duplicate",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            delimiter=";"
        )
        writer.writeheader()
        writer.writerows(candidates)

    print("\nAnalyse terminée.")
    print(f"Images analysées : {sum(map(len, groups.values()))}")
    print(f"Paires candidates : {len(candidates)}")
    print(f"Rapport : {OUTPUT_FILE}")

    for item in candidates:
        print(
            f"ID {item['id_1']} / ID {item['id_2']} "
            f"- Similarité : {item['similarity']}"
        )


if __name__ == "__main__":
    main()
