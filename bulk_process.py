import os
import json
import csv
from pathlib import Path
from dotenv import load_dotenv

from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential as DocKey
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest

# ==========================
# CONFIG
# ==========================
load_dotenv()

AZURE_KEY = os.getenv("AZURE_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT")

if not AZURE_KEY or not AZURE_ENDPOINT:
    raise ValueError("Please set AZURE_KEY and AZURE_ENDPOINT in .env")

INPUT_FOLDER = Path("./images")
OUTPUT_FOLDER = Path("./outputs")
OCR_TXT_DIR = OUTPUT_FOLDER / "ocr_txt"
VISION_JSON_DIR = OUTPUT_FOLDER / "vision_json"
DOCINTEL_JSON_DIR = OUTPUT_FOLDER / "docintel_json"

for folder in [OCR_TXT_DIR, VISION_JSON_DIR, DOCINTEL_JSON_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ==========================
# CLIENTS
# ==========================
vision_client = ImageAnalysisClient(
    endpoint=AZURE_ENDPOINT,
    credential=AzureKeyCredential(AZURE_KEY)
)

docintel_client = DocumentIntelligenceClient(
    endpoint=AZURE_ENDPOINT,
    credential=DocKey(AZURE_KEY)
)

# ==========================
# PROCESS LOOP
# ==========================
summary_data = []

for image_path in INPUT_FOLDER.glob("*.*"):
    if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
        continue

    print(f"[INFO] Processing {image_path.name}...")

    # ---- Step 1: OCR with Vision ----
    with open(image_path, "rb") as f:
        ocr_result = vision_client.analyze(
            image_data=f,
            visual_features=[VisualFeatures.READ]
        )

    raw_text = "\n".join([
        line.text for block in ocr_result.read.blocks for line in block.lines
    ])

    # Save OCR text
    with open(OCR_TXT_DIR / f"{image_path.stem}.txt", "w", encoding="utf-8") as f:
        f.write(raw_text)

    # Save Vision JSON
    with open(VISION_JSON_DIR / f"{image_path.stem}.json", "w", encoding="utf-8") as f:
        json.dump(ocr_result.as_dict(), f, indent=2, ensure_ascii=False)

    # ---- Step 2: Structured extraction with Document Intelligence ----
with open(image_path, "rb") as f:
    poller = docintel_client.begin_analyze_document(
        model_id="prebuilt-read",
        body=f
    )
    form_result = poller.result()


    with open(DOCINTEL_JSON_DIR / f"{image_path.stem}.json", "w", encoding="utf-8") as f:
        json.dump(form_result.as_dict(), f, indent=2, ensure_ascii=False)

    # ---- Step 3: Add to summary data ----
    summary_data.append({
        "filename": image_path.name,
        "ocr_text_preview": raw_text[:100].replace("\n", " ") + ("..." if len(raw_text) > 100 else "")
    })

# ---- Step 4: Write CSV Summary ----
csv_path = OUTPUT_FOLDER / "summary.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
    fieldnames = ["filename", "ocr_text_preview"]
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(summary_data)

print(f"[DONE] Processing complete. All outputs saved in '{OUTPUT_FOLDER}/'")
