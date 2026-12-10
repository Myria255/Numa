
from pathlib import Path
from PIL import Image
from collections import Counter

DATASET = Path("dataset")
SPLITS = ["train", "test"]
CLASSES = ["500", "1000", "2000", "5000", "10000"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    total = 0
    errors = []

    print("\n===== VALIDATION DU DATASET FCFA =====\n")

    for split in SPLITS:
        print(f"\n--- {split.upper()} ---")
        split_total = 0

        for denomination in CLASSES:
            folder = DATASET / split / denomination

            if not folder.exists():
                errors.append(f"Dossier manquant : {folder}")
                continue

            files = [
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in EXTENSIONS
            ]

            valid = 0

            for path in files:
                try:
                    with Image.open(path) as image:
                        image.verify()
                    valid += 1
                except Exception:
                    errors.append(f"Image illisible : {path}")

            split_total += len(files)
            print(
                f"{denomination:>5} FCFA : "
                f"{len(files)} fichiers, {valid} valides"
            )

            if len(files) != (20 if split == "train" else 10):
                errors.append(
                    f"Nombre incorrect dans {folder}: {len(files)}"
                )

        print(f"Total {split} : {split_total}")
        total += split_total

    print("\n===== BILAN =====")
    print(f"Total des images : {total}")

    if errors:
        print(f"\n{len(errors)} problème(s) détecté(s) :")
        for error in errors:
            print("-", error)
    else:
        print("\nValidation réussie : aucune erreur détectée.")


if __name__ == "__main__":
    main()
