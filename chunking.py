
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "data" / "chunks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 500
OVERLAP = 100

for file in INPUT_DIR.glob("*.txt"):

    text = file.read_text(encoding="utf-8")

    count = 0

    for start in range(0, len(text), CHUNK_SIZE - OVERLAP):

        chunk = text[start:start + CHUNK_SIZE]

        if not chunk.strip():
            continue

        output_file = OUTPUT_DIR / f"{file.stem}_chunk_{count}.txt"

        output_file.write_text(chunk, encoding="utf-8")

        count += 1

    print(f"{file.name}: {count} chunks created")

print("Chunking completed successfully!")

