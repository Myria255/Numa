
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv
import math

SOURCE = Path("dataset/raw")
OUTPUT = Path("results/contact_sheets")
CSV_FILE = Path("results/image_index.csv")

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

THUMB_WIDTH = 180
THUMB_HEIGHT = 140
LABEL_HEIGHT = 35
COLUMNS = 5
IMAGES_PER_SHEET = 50


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in SOURCE.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if not files:
        print("Aucune image trouvée.")
        return

    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    # Création du fichier CSV
    with CSV_FILE.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file, delimiter=";")
        writer.writerow(["id", "filename", "relative_path", "denomination"])

        for index, path in enumerate(files, start=1):
            writer.writerow([
                f"{index:03d}",
                path.name,
                str(path.relative_to(SOURCE)),
                ""
            ])

    # Création des planches numérotées
    total_sheets = math.ceil(len(files) / IMAGES_PER_SHEET)

    for sheet_number in range(total_sheets):
        batch = files[
            sheet_number * IMAGES_PER_SHEET:
            (sheet_number + 1) * IMAGES_PER_SHEET
        ]

        rows = math.ceil(len(batch) / COLUMNS)
        cell_height = THUMB_HEIGHT + LABEL_HEIGHT

        sheet = Image.new(
            "RGB",
            (COLUMNS * THUMB_WIDTH, rows * cell_height),
            "white"
        )
        draw = ImageDraw.Draw(sheet)

        for local_index, path in enumerate(batch):
            global_index = sheet_number * IMAGES_PER_SHEET + local_index + 1

            try:
                with Image.open(path) as original:
                    image = original.convert("RGB")
                    image.thumbnail((THUMB_WIDTH - 10, THUMB_HEIGHT - 10))

                x = (local_index % COLUMNS) * THUMB_WIDTH
                y = (local_index // COLUMNS) * cell_height

                image_x = x + (THUMB_WIDTH - image.width) // 2
                image_y = y + (THUMB_HEIGHT - image.height) // 2

                sheet.paste(image, (image_x, image_y))

                draw.text(
                    (x + 5, y + THUMB_HEIGHT),
                    f"ID {global_index:03d} - {path.name[:14]}",
                    fill="black",
                    font=font
                )

            except Exception as error:
                print(f"Erreur avec {path.name}: {error}")

        output_file = OUTPUT / f"contact_{sheet_number + 1:02d}.jpg"
        sheet.save(output_file, quality=90)
        print(f"Créé : {output_file}")

    print(f"\nTotal : {len(files)} images")
    print(f"Index CSV : {CSV_FILE}")


if __name__ == "__main__":
    main()
