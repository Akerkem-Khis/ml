"""Local web interface for the camera based assistive vision prototype."""
from __future__ import annotations

import base64
import logging
import os
from time import perf_counter

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

try:
    from .config import CONFIDENCE_THRESHOLD, MODEL_NAME
    from .detector import ObjectDetector
    from .guidance import get_position, localized_label, make_guidance, message_priority, normalize_language
    from .ocr import OCRUnavailableError, read_text
except ImportError:  # python app.py from the project folder
    from config import CONFIDENCE_THRESHOLD, MODEL_NAME
    from detector import ObjectDetector
    from guidance import get_position, localized_label, make_guidance, message_priority, normalize_language
    from ocr import OCRUnavailableError, read_text

app = Flask(__name__)
detector: ObjectDetector | None = None
comparison_detectors: dict[str, ObjectDetector] = {}


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/detect")
def detect():
    global detector
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image", "")
    language = normalize_language(payload.get("language", "kk"))
    if not image_data.startswith("data:image/") or "," not in image_data:
        return jsonify(error="Камерадан кадр алынбады."), 400
    try:
        raw = base64.b64decode(image_data.split(",", 1)[1], validate=True)
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid image")
        if detector is None:
            detector = ObjectDetector(MODEL_NAME)
        started = perf_counter()
        found = detector.detect(frame)
        inference_ms = round((perf_counter() - started) * 1000, 1)
        return jsonify(model=MODEL_NAME, confidence_threshold=CONFIDENCE_THRESHOLD,
            inference_ms=inference_ms, frame_width=int(frame.shape[1]), frame_height=int(frame.shape[0]), objects=[{
            "label": localized_label(item.label, language),
            "class_name": item.label,
            "priority": message_priority(item.label),
            "confidence": round(item.confidence, 2),
            "box": list(item.box),
            "position": get_position(item, frame.shape[1], language),
            "message": make_guidance(item, frame.shape[1], frame.shape[0], language),
        } for item in found[:8]])
    except Exception as error:
        logging.exception("Кадрды өңдеу сәтсіз аяқталды")
        return jsonify(error=f"Кадр өңделмеді: {error}"), 500


@app.post("/read-text")
def read_camera_text():
    """Run OCR only when the user asks to read the current camera frame."""
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image", "")
    if not image_data.startswith("data:image/") or "," not in image_data:
        return jsonify(error="Камерадан кадр алынбады."), 400
    try:
        raw = base64.b64decode(image_data.split(",", 1)[1], validate=True)
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid image")
        lines = read_text(frame)
        return jsonify(lines=lines, text="\n".join(line["text"] for line in lines))
    except OCRUnavailableError as error:
        return jsonify(error=str(error)), 503
    except Exception:
        logging.exception("Мәтінді тану сәтсіз аяқталды")
        return jsonify(error="Мәтінді тану мүмкін болмады. Сервер журналын тексеріңіз."), 500


@app.post("/compare")
def compare():
    """Run the same frame through the two bundled COCO pretrained models."""
    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image", "")
    language = normalize_language(payload.get("language", "kk"))
    if not image_data.startswith("data:image/") or "," not in image_data:
        return jsonify(error="Камерадан кадр алынбады."), 400
    try:
        raw = base64.b64decode(image_data.split(",", 1)[1], validate=True)
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid image")
        results = []
        for model_name in ("yolov8n.pt", "yolov8s.pt"):
            model = comparison_detectors.get(model_name)
            if model is None:
                model = comparison_detectors[model_name] = ObjectDetector(model_name)
            started = perf_counter()
            found = model.detect(frame)
            elapsed_ms = (perf_counter() - started) * 1000
            results.append({
                "model": model_name.replace(".pt", ""),
                "inference_ms": round(elapsed_ms, 1),
                "count": len(found),
                "top": [{
                    "label": localized_label(item.label, language),
                    "confidence": round(item.confidence, 2),
                } for item in found[:3]],
            })
        return jsonify(models=results)
    except Exception:
        logging.exception("Модельдерді салыстыру сәтсіз аяқталды")
        return jsonify(error="Модельдерді салыстыру мүмкін болмады. Сервер журналын тексеріңіз."), 500


if __name__ == "__main__":
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5000")), debug=False)
