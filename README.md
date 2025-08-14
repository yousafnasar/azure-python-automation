# Azure OCR + Document Intelligence Bulk Processor

This project automates:
1. **OCR (text extraction)** from images using Azure AI Vision (Image Analysis 4.0).
2. **Structured document analysis** using Azure AI Document Intelligence (prebuilt-document model).
3. Saves outputs in `.txt`, `.json`, and a `summary.csv` file.

---

## Setup

### 1. Prerequisites
- Python 3.9+
- An Azure Cognitive Services resource with:
  - **Azure AI Vision**
  - **Azure AI Document Intelligence**
- Your endpoint + key from Azure Portal.

### 2. Install dependencies
```bash
pip install -r requirements.txt
