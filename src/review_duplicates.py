
from pathlib import Path
import csv
from PIL import Image, ImageDraw, ImageFont

SOURCE = Path("dataset/raw")
CANDIDATES = Path("results/duplicate_candidates.csv")
INDEX = Path("results/image_index.csv")
OUTPUT = Path("results/duplicate_review.jpg")

THUMB_SIZE = (300, 210)
LABEL_HEIGHT = 35
ROW_HEIGHT = 275


def main():
    with INDEX.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f, delimiter=";"))

    image_paths = {
        record["id"]: SOURCE / record["relative_path"]
        for record in records
    }

    with CANDIDATES.open(encoding="utf-8-sig", newline="") as f:
        pairs = list(csv.DictReader(f, delimiter=";"))

    if not pairs:
        print("Aucune paire à examiner.")
        return

    font = ImageFont.load_default()

    sheet = Image.new(
        "RGB",
        (640, len(pairs) * ROW_HEIGHT),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for i, pair in enumerate(pairs):
        y = i * ROW_HEIGHT

        draw.text(
            (10, y + 5),
            f"Paire {i+1} - Coupure : {pair['denomination']} FCFA",
            fill="black",
            font=font
        )

        for side, key in enumerate(["id_1", "id_2"]):
            image_id = pair[key]
            path = image_paths[image_id]

            x = 10 + side * 315

            with Image.open(path) as original:
                image = original.convert("RGB")
                image.thumbnail(THUMB_SIZE)

            sheet.paste(image, (x, y + 30))

            draw.text(
                (x, y + 245),
                f"ID {image_id} - {path.name}",
                fill="black",
                font=font
            )

        draw.text(
            (10, y + 263),
            f"Similarité : {float(pair['similarity']):.2%}",
            fill="black",
            font=font
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUTPUT, quality=95)

    print(f"Planche créée : {OUTPUT}")
    print(f"Nombre de paires : {len(pairs)}")


if __name__ == "__main__":
    main()
