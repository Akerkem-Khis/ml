"""On-demand local OCR for Kazakh, Russian, and English camera frames."""
from __future__ import annotations

import os
from collections import defaultdict

import cv2
import pytesseract
from pytesseract import Output
from pytesseract import TesseractNotFoundError, TesseractError

OCR_LANGUAGES = os.getenv("OCR_LANGUAGES", "kaz+rus+eng")
OCR_TIMEOUT_SECONDS = float(os.getenv("OCR_TIMEOUT_SECONDS", "12"))

if os.getenv("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]


class OCRUnavailableError(RuntimeError):
    """Raised when Tesseract or one of its configured language packs is missing."""


def read_text(frame) -> list[dict]:
    """Recognize readable text in one frame; frames are not saved to disk."""
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("Empty camera frame")

    try:
        installed = set(pytesseract.get_languages(config=""))
        requested = set(OCR_LANGUAGES.split("+"))
        missing = sorted(requested - installed)
        if missing:
            raise OCRUnavailableError(
                "OCR тіл деректері орнатылмаған: " + ", ".join(missing)
            )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(
            rgb,
            lang=OCR_LANGUAGES,
            config="--oem 1 --psm 11",
            output_type=Output.DICT,
            timeout=OCR_TIMEOUT_SECONDS,
        )
    except TesseractNotFoundError as error:
        raise OCRUnavailableError(
            "Tesseract табылмады. OCR іске қосу үшін Windows-қа Tesseract орнатыңыз."
        ) from error
    except TesseractError as error:
        raise OCRUnavailableError(
            "Tesseract іске қосылмады. Орнатылған тіл деректерін тексеріңіз."
        ) from error
    except OCRUnavailableError:
        raise
    except RuntimeError as error:
        raise OCRUnavailableError(
            "OCR уақыты бітті. Камераны мәтінге жақындатып, қайта көріңіз."
        ) from error

    grouped: dict[
        tuple[int, int, int, int],
        list[tuple[int, str, float, tuple[int, int, int, int]]],
    ] = defaultdict(list)
    for index, raw_text in enumerate(data.get("text", [])):
        text = raw_text.strip()
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError, KeyError):
            continue
        if not text or confidence < 30:
            continue
        key = (
            int(data["page_num"][index]),
            int(data["block_num"][index]),
            int(data["par_num"][index]),
            int(data["line_num"][index]),
        )
        x = int(data["left"][index])
        y = int(data["top"][index])
        width = int(data["width"][index])
        height = int(data["height"][index])
        grouped[key].append((x, text, confidence, (x, y, x + width, y + height)))

    lines = []
    for words in grouped.values():
        words.sort(key=lambda word: word[0])
        boxes = [word[3] for word in words]
        lines.append({
            "text": " ".join(word[1] for word in words),
            "confidence": round(sum(word[2] for word in words) / len(words) / 100, 2),
            "box": [
                min(box[0] for box in boxes), min(box[1] for box in boxes),
                max(box[2] for box in boxes), max(box[3] for box in boxes),
            ],
        })
    return lines
