<div align="center">

# 🧠 Smart AI Suite

**Computer vision, OCR and NLP in one Streamlit dashboard**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-nano-111F68)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-3.x-0062B0)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-RoBERTa-FFD21E)

[Features](#-features) • [How it works](#-how-it-works) • [Quick start](#-quick-start) • [Limitations](#-limitations) • [Roadmap](#-roadmap)

</div>

---

## 📌 Overview

Smart AI Suite puts three everyday business AI tasks behind one interface: finding objects in images, reading invoices, and triaging customer complaints.

| Module | What you give it | What you get back |
|---|---|---|
| 🖼️ **Object Detection** | An image | Labelled bounding boxes and an object count |
| 📄 **Document Reader** | An invoice (PDF or image) | Vendor, date, invoice number and amount, compared across OCR engines |
| 💬 **Complaint Intelligence** | Customer feedback text | Sentiment, category, priority, department and suggested action |

## ✨ Features

### 🖼️ Object Detection
- YOLOv8-nano detection on PNG and JPEG images
- Adjustable confidence threshold
- Annotated result, object count and a Canny edge view

### 📄 Document Reader
- Three OCR engines side by side: **Tesseract**, **EasyOCR** and **PaddleOCR**
- Uses the native text layer of a PDF when there is one
- Optional auto-deskew for tilted scans
- Picks the engine that found the most fields and shows a full comparison table

### 💬 Complaint Intelligence
- Sentiment from a RoBERTa transformer ([`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest))
- Category (delivery, payment, product quality, customer service) from TF-IDF and logistic regression
- Priority rules, department routing and a suggested next action

## 🔍 How it works

```mermaid
flowchart LR
    UI[Streamlit dashboard]

    UI --> OD[Object Detection]
    OD --> R1[Resize] --> Y[YOLOv8-nano] --> B[Annotated image]

    UI --> DR[Document Reader]
    DR --> P[PDF rendering and deskew] --> O[Tesseract, EasyOCR, PaddleOCR] --> F[Field extraction]

    UI --> CI[Complaint Intelligence]
    CI --> S[RoBERTa sentiment] --> RT[Priority and routing]
    CI --> C[TF-IDF category] --> RT
```

**Priority rules**

| Priority | When |
|---|---|
| 🔴 High | Negative sentiment with an urgency word such as *urgent*, *fraud* or *stolen* |
| 🟠 Medium | Any other negative feedback |
| 🟢 Low | Neutral or positive feedback |

## 🚀 Quick start

### Prerequisites
- Python 3.11
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki), expected at `C:\Program Files\Tesseract-OCR\tesseract.exe` (change the path in `modules/document_reader.py` if yours differs)

### Install and run

```powershell
git clone https://github.com/NeuralArjun/-Smart-AI-Suite-.git
cd -Smart-AI-Suite-
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m nltk.downloader stopwords punkt punkt_tab wordnet
streamlit run app.py
```

> [!NOTE]
> The YOLO, EasyOCR, PaddleOCR and RoBERTa model weights download on first use, so the first run needs an internet connection and takes longer.

## 🗂️ Project structure

```
.
├── app.py                        # Streamlit UI
├── modules/
│   ├── object_detection.py       # YOLOv8 and OpenCV helpers
│   ├── document_reader.py        # PDF handling, OCR engines, field extraction
│   └── complaint_intelligence.py # Sentiment, category and routing
└── requirements.txt
```

## ⚠️ Limitations

- Only the first page of a PDF is processed.
- Field extraction is tuned to one invoice layout.
- The category model is trained on eight example sentences, so treat its output as a demonstration.
- The figures under "Platform Metrics" on the dashboard are placeholders, not measurements.

## 🛣️ Roadmap

- [ ] Process every page of a PDF
- [ ] Generalise field extraction to more invoice layouts
- [ ] Train the category model on a real complaint dataset
- [ ] Replace the placeholder dashboard metrics with measured ones
- [ ] Add automated tests

## 👤 Author

**Arjun PM** · [@NeuralArjun](https://github.com/NeuralArjun)
