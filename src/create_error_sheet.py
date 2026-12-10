
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

JSON_PATH = ROOT / "results" / "misclassified_images.json"
OUTPUT_PATH = ROOT / "results" / "error_analysis_sheet.jpg"

with open(JSON_PATH, "r", encoding="utf-8") as file:
    errors = json.load(file)

WIDTH = 900
CELL_HEIGHT = 300
COLUMNS = 3
ROWS = (len(errors) + COLUMNS - 1) // COLUMNS

sheet = Image.new(
    "RGB",
    (WIDTH, ROWS * CELL_HEIGHT),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 17)
except OSError:
    font = ImageFont.load_default()

cell_width = WIDTH // COLUMNS

for i, error in enumerate(errors):

    image_path = ROOT / error["image_path"]

    with Image.open(image_path) as source:
        image = source.convert("RGB")
        image.thumbnail((cell_width - 20, 210))

    x = (i % COLUMNS) * cell_width
    y = (i // COLUMNS) * CELL_HEIGHT

    image_x = x + (cell_width - image.width) // 2
    sheet.paste(image, (image_x, y + 5))

    confidence = error["confidence"] * 100

    information = [
        f"Image {i + 1}",
        f"Reel : {error['true_class']} FCFA",
        f"Predi : {error['predicted_class']} FCFA",
        f"Confiance : {confidence:.2f}%"
    ]

    text_y = y + 220

    for line in information:
        draw.text(
            (x + 12, text_y),
            line,
            fill="black",
            font=font
        )
        text_y += 19

sheet.save(OUTPUT_PATH, quality=95)

print("Planche créée :", OUTPUT_PATH)
print("Nombre de photos :", len(errors))
