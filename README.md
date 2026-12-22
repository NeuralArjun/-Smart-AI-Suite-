# Smart AI Suite

A Streamlit app that brings three AI tools into one dashboard: object detection, invoice OCR, and customer complaint analysis.

## Modules

### Object Detection
- Detects objects in PNG and JPEG images with YOLOv8-nano.
- Adjustable confidence threshold.
- Shows the annotated image, the object count, and a Canny edge view.

### Document Reader
- Accepts PDF, PNG and JPG files (only the first page of a PDF is run through OCR).
- Runs Tesseract, EasyOCR and PaddleOCR on the same page and compares them.
- Reads the native PDF text layer when there is one.
- Optional auto-deskew.
- Extracts vendor, date, invoice number and amount with regular expressions.

### Complaint Intelligence
- Classifies sentiment with a RoBERTa model (`cardiffnlp/twitter-roberta-base-sentiment-latest`).
- Classifies the category (delivery, payment, product quality, customer service) with TF-IDF and logistic regression.
- Assigns a priority, a department and a suggested action.

## Project structure

```
.
├── app.py                        # Streamlit UI
├── modules/
│   ├── object_detection.py       # YOLOv8 and OpenCV helpers
│   ├── document_reader.py        # PDF handling, OCR engines, field extraction
│   └── complaint_intelligence.py # Sentiment, category and routing
└── requirements.txt
```

## Setup

Requires Python 3.11 and [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki). The code expects Tesseract at `C:\Program Files\Tesseract-OCR\tesseract.exe`; edit `modules/document_reader.py` if yours is elsewhere.

```powershell
git clone https://github.com/NeuralArjun/-Smart-AI-Suite-.git
cd -Smart-AI-Suite-
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m nltk.downloader stopwords punkt punkt_tab wordnet
streamlit run app.py
```

The YOLO, EasyOCR, PaddleOCR and RoBERTa model weights download on first use, so the first run needs an internet connection.

## Known limitations

- `requirements.txt` does not pin PaddleOCR. The code uses the 2.x API (`show_log`, `use_angle_cls`), which PaddleOCR 3.x changed.
- The category model is trained on eight example sentences. Treat its output as a demonstration.
- Field extraction is tuned to one invoice layout.
- The dashboard's "Launch" buttons do not switch modules yet; use the sidebar.
- The figures under "Platform Metrics" on the dashboard are placeholders, not measurements.

## Author

Arjun PM
