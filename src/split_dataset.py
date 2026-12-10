
from pathlib import Path
from collections import defaultdict
import csv
import random
import shutil

SOURCE = Path("dataset/raw")
INDEX_FILE = Path("results/image_index.csv")

TRAIN_DIR = Path("dataset/train")
TEST_DIR = Path("dataset/test")

SEED = 42
TEST_PER_CLASS = 10

# Images qui doivent rester dans le même ensemble.
SIMILAR_GROUPS = [
    ["036", "038"],
    ["067", "090"],
    ["118", "119"],
    ["123", "124"],
    ["129", "130", "141"],
]


def choose_test_groups(groups, target, rng):
    """Sélectionne des groupes dont le total atteint exactement target."""
    groups = groups.copy()
    rng.shuffle(groups)

    possible = {0: []}

    for group in groups:
        size = len(group)

        for total in sorted(list(possible.keys()), reverse=True):
            new_total = total + size

            if new_total <= target and new_total not in possible:
                possible[new_total] = possible[total] + [group]

    if target not in possible:
        raise ValueError(
            f"Impossible d'obtenir exactement {target} images de test."
        )

    return possible[target]


def main():
    rng = random.Random(SEED)

    if not INDEX_FILE.exists():
        raise FileNotFoundError(INDEX_FILE)

    # Ne pas écraser une séparation précédente.
    for folder in [TRAIN_DIR, TEST_DIR]:
        if folder.exists() and any(
        path.is_file() for path in folder.rglob("*")
    ):
            raise RuntimeError(
            f"{folder} contient déjà des fichiers. "
            "Vérifie son contenu avant de continuer."
        )
    with INDEX_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        records = list(csv.DictReader(file, delimiter=";"))

    if len(records) != 150:
        raise ValueError(
            f"150 images attendues, {len(records)} trouvées."
        )

    by_class = defaultdict(list)

    for record in records:
        image_id = record["id"].zfill(3)
        denomination = record["denomination"]
        source_path = SOURCE / record["relative_path"]

        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        by_class[denomination].append({
            "id": image_id,
            "source": source_path,
            "filename": record["filename"],
        })

    # Vérifier les cinq classes.
    expected_classes = {"500", "1000", "2000", "5000", "10000"}

    if set(by_class) != expected_classes:
        raise ValueError(f"Classes incorrectes : {set(by_class)}")

    assignments = {}

    for denomination, images in by_class.items():
        if len(images) != 30:
            raise ValueError(
                f"Classe {denomination} : {len(images)} images au lieu de 30."
            )

        image_by_id = {item["id"]: item for item in images}
        used_ids = set()
        groups = []

        # Ajouter les groupes similaires de cette classe.
        for similar_group in SIMILAR_GROUPS:
            members = [
                image_by_id[item_id]
                for item_id in similar_group
                if item_id in image_by_id
            ]

            if members:
                groups.append(members)
                used_ids.update(item["id"] for item in members)

        # Les autres images constituent des groupes individuels.
        for item in images:
            if item["id"] not in used_ids:
                groups.append([item])

        test_groups = choose_test_groups(
            groups, TEST_PER_CLASS, rng
        )

        test_ids = {
            item["id"]
            for group in test_groups
            for item in group
        }

        for item in images:
            split = "test" if item["id"] in test_ids else "train"
            assignments[item["id"]] = split

    # Vérification globale avant copie.
    if len(assignments) != 150:
        raise RuntimeError("La séparation ne couvre pas les 150 images.")

    # Copier les fichiers dans les dossiers de destination.
    for denomination, images in by_class.items():
        for item in images:
            split = assignments[item["id"]]
            destination_root = TEST_DIR if split == "test" else TRAIN_DIR

            destination = destination_root / denomination / item["filename"]
            destination.parent.mkdir(parents=True, exist_ok=True)

            shutil.copy2(item["source"], destination)

    # Rapport de séparation.
    print("\nRÉSULTAT DE LA SÉPARATION")
    print("-" * 45)

    for denomination in sorted(by_class, key=int):
        train_count = sum(
            1 for item in by_class[denomination]
            if assignments[item["id"]] == "train"
        )
        test_count = sum(
            1 for item in by_class[denomination]
            if assignments[item["id"]] == "test"
        )

        print(
            f"{denomination:>5} FCFA : "
            f"{train_count} entraînement / {test_count} test"
        )

    print("-" * 45)
    print("Total : 100 entraînement / 50 test")
    print("Images originales conservées dans dataset/raw.")


if __name__ == "__main__":
    main()
