try:  # Support both package execution and direct local development.
    from .detector import Detection
except ImportError:
    from detector import Detection

KAZAKH_LABELS = {
    "person": "адам",
    "bicycle": "велосипед",
    "car": "көлік",
    "motorcycle": "мотоцикл",
    "airplane": "ұшақ",
    "bus": "автобус",
    "train": "пойыз",
    "truck": "жүк көлігі",
    "boat": "қайық",
    "traffic light": "бағдаршам",
    "fire hydrant": "өрт гидранты",
    "stop sign": "тоқта белгісі",
    "parking meter": "тұрақ есептегіші",
    "bench": "орындық",
    "bird": "құс",
    "cat": "мысық",
    "dog": "ит",
    "horse": "жылқы",
    "sheep": "қой",
    "cow": "сиыр",
    "elephant": "піл",
    "bear": "аю",
    "zebra": "зебра",
    "giraffe": "керік",
    "backpack": "арқа сөмкесі",
    "umbrella": "қолшатыр",
    "handbag": "сөмке",
    "tie": "галстук",
    "suitcase": "шабадан",
    "frisbee": "фрисби",
    "skis": "шаңғы",
    "snowboard": "сноуборд",
    "sports ball": "доп",
    "kite": "батпырауық",
    "baseball bat": "бейсбол таяғы",
    "baseball glove": "бейсбол қолғабы",
    "skateboard": "скейтборд",
    "surfboard": "серфинг тақтасы",
    "tennis racket": "теннис ракеткасы",
    "bottle": "бөтелке",
    "wine glass": "бокал",
    "cup": "кесе",
    "fork": "шанышқы",
    "knife": "пышақ",
    "spoon": "қасық",
    "bowl": "тостаған",
    "banana": "банан",
    "apple": "алма",
    "sandwich": "сэндвич",
    "orange": "апельсин",
    "broccoli": "брокколи",
    "carrot": "сәбіз",
    "hot dog": "хот-дог",
    "pizza": "пицца",
    "donut": "пончик",
    "cake": "торт",
    "chair": "орындық",
    "couch": "диван",
    "potted plant": "құмырадағы өсімдік",
    "bed": "төсек",
    "dining table": "ас үстелі",
    "toilet": "дәретхана",
    "tv": "теледидар",
    "laptop": "ноутбук",
    "mouse": "компьютер тінтуірі",
    "remote": "қашықтан басқару пульті",
    "keyboard": "пернетақта",
    "cell phone": "ұялы телефон",
    "microwave": "микротолқынды пеш",
    "oven": "пеш",
    "toaster": "тостер",
    "sink": "қолжуғыш",
    "refrigerator": "тоңазытқыш",
    "book": "кітап",
    "clock": "сағат",
    "vase": "құмыра",
    "scissors": "қайшы",
    "teddy bear": "ойыншық аю",
    "hair drier": "фен",
    "toothbrush": "тіс щеткасы",
    "stairs": "баспалдақ",
}

RUSSIAN_LABELS = {
    "person": "человек", "bicycle": "велосипед", "car": "машина",
    "motorcycle": "мотоцикл", "airplane": "самолёт", "bus": "автобус",
    "train": "поезд", "truck": "грузовик", "boat": "лодка",
    "traffic light": "светофор", "fire hydrant": "пожарный гидрант",
    "stop sign": "знак стоп", "parking meter": "паркомат",
    "bench": "скамейка", "bird": "птица", "cat": "кошка", "dog": "собака",
    "horse": "лошадь", "sheep": "овца", "cow": "корова", "elephant": "слон",
    "bear": "медведь", "zebra": "зебра", "giraffe": "жираф",
    "backpack": "рюкзак", "umbrella": "зонт", "handbag": "сумка",
    "tie": "галстук", "suitcase": "чемодан", "frisbee": "фрисби",
    "skis": "лыжи", "snowboard": "сноуборд", "sports ball": "мяч",
    "kite": "воздушный змей", "baseball bat": "бейсбольная бита",
    "baseball glove": "бейсбольная перчатка", "skateboard": "скейтборд",
    "surfboard": "доска для сёрфинга", "tennis racket": "теннисная ракетка",
    "bottle": "бутылка", "wine glass": "бокал", "cup": "чашка",
    "fork": "вилка", "knife": "нож", "spoon": "ложка", "bowl": "миска",
    "banana": "банан", "apple": "яблоко", "sandwich": "бутерброд",
    "orange": "апельсин", "broccoli": "брокколи", "carrot": "морковь",
    "hot dog": "хот-дог", "pizza": "пицца", "donut": "пончик",
    "cake": "торт", "chair": "стул", "couch": "диван",
    "potted plant": "растение в горшке", "bed": "кровать",
    "dining table": "обеденный стол", "toilet": "унитаз", "tv": "телевизор",
    "laptop": "ноутбук", "mouse": "компьютерная мышь", "remote": "пульт",
    "keyboard": "клавиатура", "cell phone": "телефон",
    "microwave": "микроволновая печь", "oven": "духовка",
    "toaster": "тостер", "sink": "раковина", "refrigerator": "холодильник",
    "book": "книга", "clock": "часы", "vase": "ваза", "scissors": "ножницы",
    "teddy bear": "плюшевый медведь", "hair drier": "фен",
    "toothbrush": "зубная щётка", "stairs": "лестница",
}

# These labels may matter as nearby physical objects in an indoor camera test.
# They are not proof of danger: one RGB frame cannot determine motion or range.
OBSTACLE_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "bench", "chair", "couch", "dining table", "dog", "cat",
}


def normalize_language(language: str | None) -> str:
    """Accept only the two languages offered in the user interface."""
    return "ru" if isinstance(language, str) and language.lower().startswith("ru") else "kk"


def localized_label(label: str, language: str = "kk") -> str:
    """Translate a COCO class name for the selected speech language."""
    if normalize_language(language) == "ru":
        return RUSSIAN_LABELS.get(label, "неизвестный объект")
    return KAZAKH_LABELS.get(label, "анықталмаған нысан")


def message_priority(label: str) -> int:
    """Return speech order: 1 critical, 2 obstacle, 3 navigation, 4 info.

    This prototype has no reliable critical-hazard or navigation detector, so
    it only emits obstacle (2) and information (4) priorities.
    """
    return 2 if label in OBSTACLE_CLASSES else 4


def kazakh_label(label: str) -> str:
    """Return a Kazakh name for a detector class, including unknown classes."""
    return localized_label(label, "kk")


def get_position(detection: Detection, frame_width: int, language: str = "kk") -> str:
    """Return the horizontal position based on the box center."""
    x1, _, x2, _ = detection.box
    center_x = (x1 + x2) / 2
    if normalize_language(language) == "ru":
        return "слева" if center_x < frame_width / 3 else "справа" if center_x > frame_width * 2 / 3 else "впереди"
    return "сол жақта" if center_x < frame_width / 3 else "оң жақта" if center_x > frame_width * 2 / 3 else "алдыңызда"


def make_guidance(detection: Detection, frame_width: int, frame_height: int, language: str = "kk") -> str:
    """Return a short directional cue, never a distance or safety estimate."""
    position = get_position(detection, frame_width, language)
    label = localized_label(detection.label, language)
    if normalize_language(language) == "ru":
        return f"{label}, {position}."
    return f"{label}, {position}."
