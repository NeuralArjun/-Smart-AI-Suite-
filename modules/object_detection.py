import cv2
import numpy as np
import time
from ultralytics import YOLO

def load_image(source):
    if isinstance(source, (bytes, bytearray)):
        return cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
    return cv2.imread(source)

def resize_image(img, width=640):
    h, w = img.shape[:2]
    ratio = width / w
    return cv2.resize(img, (width, int(h * ratio)))

def canny_edges(img, low=50, high=150):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    return cv2.Canny(gray, low, high)

class YOLODetector:
    def __init__(self, model_name="yolov8n.pt"):
        self.model = YOLO(model_name)
        self.name = model_name

    def detect(self, img, conf=0.25):
        t0 = time.perf_counter()
        results = self.model(img, conf=conf, verbose=False)[0]
        elapsed = time.perf_counter() - t0
        
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "bbox": (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                "label": results.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
            })
        return detections, elapsed

def draw_detections(img, detections, color=(0, 255, 0), thickness=2):
    out = img.copy()
    for d in detections:
        x, y, w, h = d["bbox"]
        label = d.get("label", "obj")
        conf = d.get("confidence")
        txt = f"{label} {conf:.2f}" if conf is not None else label
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(out, txt, (x, max(y - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return out

def count_by_label(detections):
    counts = {}
    for d in detections:
        counts[d["label"]] = counts.get(d["label"], 0) + 1
    return counts