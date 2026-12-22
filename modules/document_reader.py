import cv2
import numpy as np
import time
import fitz  # PyMuPDF
import pytesseract
import easyocr
from paddleocr import PaddleOCR
import re

# Tesseract Path (Windows default)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# --- Image & PDF Helpers ---
def load_image(source):
    if isinstance(source, (bytes, bytearray)):
        return cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
    return cv2.imread(source)

def pdf_to_images(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    for page in doc:
        mat = fitz.Matrix(300 / 72, 300 / 72)
        pix = page.get_pixmap(matrix=mat)
        data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        data = cv2.cvtColor(data, cv2.COLOR_RGBA2BGR) if pix.n == 4 else cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
        images.append(data)
    return images

def pdf_text_layer(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return [page.get_text("text") for page in doc]

def resize_image(img, max_side=1500):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1: return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

def deskew_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
    if lines is None: return img, 0.0
    angles = [np.degrees(t)-90 for _,t in lines[:,0] if abs(np.degrees(t)-90)<45]
    if not angles: return img, 0.0
    angle = np.median(angles)
    if abs(angle) < 0.5: return img, 0.0
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC), angle

# --- Preprocessing Pipelines ---
def pipeline_global_threshold(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary, "Global (Otsu)"

def pipeline_adaptive_threshold(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape)==3 else img
    denoised = cv2.fastNlMeansDenoising(gray, h=5, templateWindowSize=7, searchWindowSize=21)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blockSize=21, C=10)
    return binary, "Denoise + CLAHE + Adaptive"

# --- OCR Engines ---
class TesseractEngine:
    name = "Tesseract"
    def recognize(self, img):
        if len(img.shape) == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        text = pytesseract.image_to_string(img, config="--psm 6")
        return text.strip(), time.perf_counter() - t0

class EasyOCREngine:
    name = "EasyOCR"
    def __init__(self):
        self.reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    def recognize(self, img):
        if len(img.shape) == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        results = self.reader.readtext(img, text_threshold=0.5, low_text=0.3)
        lines = sorted(results, key=lambda r: (r[0][0][1], r[0][0][0]))
        text = "\n".join([r[1] for r in lines])
        return text.strip(), time.perf_counter() - t0

class PaddleOCREngine:
    name = "PaddleOCR"
    def __init__(self):
        # enable_mkldnn=False avoids a oneDNN crash reported for PaddlePaddle 3.3 on CPU.
        self.ocr = PaddleOCR(
            lang='en',
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            enable_mkldnn=False,
        )
    def recognize(self, img):
        # PaddleOCR 3.x takes OpenCV (BGR) images with three channels.
        if len(img.shape) == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        t0 = time.perf_counter()
        text_lines = [line for page in self.ocr.predict(img) for line in page["rec_texts"]]
        return "\n".join(text_lines).strip(), time.perf_counter() - t0

# --- Field Extraction (Optimized for your Invoice Format) ---
def extract_fields(text):
    fields = {"Vendor": None, "Date": None, "Invoice No": None, "Amount": None}
    
    # Flatten the text: replace newlines and pipes with spaces to make regex robust
    flat = re.sub(r'[\n|]', ' ', text)
    flat = re.sub(r'\s+', ' ', flat).strip()
    
    # 1. Invoice Number (Looks for INV-XXXX)
    m = re.search(r'\b(INV[-]?\d{3,6})\b', flat, re.IGNORECASE)
    if m: fields["Invoice No"] = m.group(1)
    
    # 2. Date (Looks for Month Day, Year)
    m = re.search(r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b', flat, re.IGNORECASE)
    if m: fields["Date"] = m.group(0).strip()
    
    # 3. Amount (Math Fallback: Sub Total + Tax)
    sub_m = re.search(r'Sub\s*Total\s*\$?(\d+\.\d{2})', flat, re.IGNORECASE)
    tax_m = re.search(r'\bTax\s*\$?(\d+\.\d{2})', flat, re.IGNORECASE)
    
    if sub_m and tax_m:
        total = float(sub_m.group(1)) + float(tax_m.group(1))
        fields["Amount"] = f"${total:.2f}"
    else:
        # Fallback to Total Due
        m = re.search(r'Total\s*Due\s*\$?(\d+\.\d{2})', flat, re.IGNORECASE)
        if m: fields["Amount"] = f"${m.group(1)}"
        
    # 4. Vendor (Looks for DEMO or Sliced Invoices)
    m = re.search(r'(DEMO[-]?\s*Sliced\s*Invoices)', flat, re.IGNORECASE)
    if m: fields["Vendor"] = m.group(1).strip()
    else:
        # Fallback: First line that isn't a header
        lines = text.split('\n')
        for ln in lines[:5]:
            if 'Invoice' not in ln and 'Payment' not in ln and len(ln) > 5:
                fields["Vendor"] = ln.strip().split('Suite')[0].strip(); break

    missing = [k for k, v in fields.items() if v is None]
    return fields, missing