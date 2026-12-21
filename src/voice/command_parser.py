import re

WAKE_PREFIXES = (
    "hey holovision",
    "ok holovision",
    "holovision",
    "hey holo",
    "holo",
)

# Natural speech aliases -> official COCO / YOLOv8 class names
OBJECT_ALIASES = {
    "phone": "cell phone",
    "mobile": "cell phone",
    "smartphone": "cell phone",
    "iphone": "cell phone",
    "android": "cell phone",
    "cellphone": "cell phone",
    "mug": "cup",
    "glass": "wine glass",
    "water bottle": "bottle",
    "computer": "laptop",
    "notebook": "laptop",
    "macbook": "laptop",
    "monitor": "tv",
    "screen": "tv",
    "television": "tv",
    "plant": "potted plant",
    "table": "dining table",
    "desk": "dining table",
    "ball": "sports ball",
    "bag": "backpack",
    "people": "person",
    "human": "person",
    "someone": "person",
    "man": "person",
    "woman": "person",
    "sofa": "couch",
    "bike": "bicycle",
    "motorbike": "motorcycle",
    "plane": "airplane",
    "aeroplane": "airplane",
    "specs": "glasses",
    "pen": "toothbrush",
    "mouse": "mouse",
    "keyboard": "keyboard",
    "remote": "remote",
    "book": "book",
    "clock": "clock",
    "scissors": "scissors",
    "chair": "chair",
}

GENERIC_TARGET_WORDS = {
    "target",
    "object",
    "objects",
    "item",
    "items",
    "everything",
    "all",
    "this",
    "that",
    "it",
    "on",
    "onto",
    "anything",
}


def normalize_object_query(raw_query):
    """Normalize a spoken object noun (strip articles, singularize, map COCO aliases)."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(raw_query).lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Strip leading filler words / articles
    for lead in ("a ", "an ", "the ", "my ", "any ", "onto ", "on ", "for ", "me "):
        if cleaned.startswith(lead):
            cleaned = cleaned[len(lead) :].strip()

    # Strip trailing filler words
    for tail in (" right now", " here", " in view", " please", " are there", " do you see"):
        if cleaned.endswith(tail):
            cleaned = cleaned[: -len(tail)].strip()

    if not cleaned:
        return ""

    if cleaned in OBJECT_ALIASES:
        return OBJECT_ALIASES[cleaned]

    # Simple plural -> singular normalization
    singular = cleaned
    if cleaned.endswith("ies") and len(cleaned) > 4:
        singular = cleaned[:-3] + "y"
    elif cleaned.endswith("es") and len(cleaned) > 3 and cleaned[:-2] in OBJECT_ALIASES:
        singular = cleaned[:-2]
    elif cleaned.endswith("s") and not cleaned.endswith("ss") and len(cleaned) > 3:
        singular = cleaned[:-1]

    if singular in OBJECT_ALIASES:
        return OBJECT_ALIASES[singular]

    return singular


def normalize_transcript(text):
    """Lowercase, strip punctuation, collapse spaces, and remove optional wake prefix."""
    if not text:
        return ""

    cleaned = re.sub(r"[^a-z0-9\s%]", " ", str(text).lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    for prefix in WAKE_PREFIXES:
        if cleaned == prefix:
            return ""
        if prefix == "holo" and cleaned in ("holo on", "holo off"):
            break
        if cleaned.startswith(prefix + " "):
            cleaned = cleaned[len(prefix) :].strip()
            break

    return cleaned


def parse_voice_command(text):
    """Parse a spoken transcript into a structured HoloVision command dict, or None."""
    phrase = normalize_transcript(text)
    if not phrase:
        return None

    # 0. Open-ended AI Vision Assistant questions: "ask <anything>"
    ask_match = re.match(r"^(?:ask|ai|assistant)\s+(.+)", phrase)
    if ask_match:
        question = ask_match.group(1).strip()
        if question:
            return {"action": "ask_ai", "question": question, "transcript": phrase}

    # 1. Numeric confidence setting: e.g. "set confidence 70", "confidence 45 percent"
    conf_match = re.search(
        r"(?:confidence|sensitivity|threshold)\s*(?:to\s*)?(\d{1,3})\s*%?",
        phrase,
    )
    if conf_match:
        raw_num = int(conf_match.group(1))
        val = raw_num / 100.0 if raw_num > 1 else float(raw_num)
        clamped = round(max(0.15, min(0.90, val)), 2)
        return {"action": "set_confidence", "value": clamped, "transcript": phrase}

    # 2. Specific or general object counting: "how many bottles", "count objects", "count people"
    count_match = re.search(r"\b(?:how many|count)\s+(.+)", phrase)
    if count_match:
        raw_obj = count_match.group(1).strip()
        norm_obj = normalize_object_query(raw_obj)
        if not norm_obj or norm_obj in GENERIC_TARGET_WORDS:
            return {"action": "count_objects", "query": None, "transcript": phrase}
        return {"action": "count_objects", "query": norm_obj, "transcript": phrase}

    # 3. Named object search / lock-on: "find phone", "locate bottle", "lock laptop", "focus on cup"
    find_match = re.search(r"\b(?:find|locate|track|focus|lock)\s+(?:on\s+|onto\s+)?(.+)", phrase)
    if find_match:
        raw_obj = find_match.group(1).strip()
        norm_obj = normalize_object_query(raw_obj)
        if norm_obj and norm_obj not in GENERIC_TARGET_WORDS:
            return {"action": "find_object", "query": norm_obj, "transcript": phrase}

    # 4. Ordered keyword rules (more specific phrases first!)
    rules = [
        # AI Vision Assistant & Gemini Live commands
        (("live mode off", "stop live", "exit live", "end live", "disconnect live"), "live_off"),
        (("live mode on", "start live", "gemini live", "live mode", "connect live"), "live_on"),
        (("toggle live",), "toggle_live"),
        (("close assistant", "hide answer", "clear answer", "dismiss assistant", "close ai"), "dismiss_ai"),
        (("read this", "read text", "read that", "what does this say", "what does that say"), "ask_ai_read"),
        (("analyze scene", "analyze this", "analyse scene", "analyse this", "explain what you see", "ai scan", "describe scene"), "ask_ai_analyze"),
        # Full-screen HUD screenshot (must precede cropped snapshot)
        (
            (
                "full screenshot",
                "full screen shot",
                "save screen",
                "capture screen",
                "save full screen",
                "screen capture",
            ),
            "full_screenshot",
        ),
        # Help card toggle (hide must precede show/help)
        (("hide help", "close help", "hide commands", "close commands"), "hide_help"),
        (
            (
                "voice help",
                "show commands",
                "voice commands",
                "what can you do",
                "list commands",
                "help",
            ),
            "show_help",
        ),
        # Scene summary / count
        (("list objects", "scene summary", "count objects", "how many objects"), "count_objects"),
        # Time & Date
        (("what time", "what s the time", "what is the time", "current time", "tell me the time", "time is it"), "tell_time"),
        (("what date", "what is the date", "what s the date", "today s date", "todays date", "current date", "what day is it", "tell me the date"), "tell_date"),
        # Object scanner & cropped snapshot
        (("snapshot", "take photo", "take a photo", "take picture", "take a picture", "capture", "screenshot"), "snapshot"),
        (("unlock", "clear target", "release target", "cancel scan", "stop scan"), "unlock"),
        (("lock target", "lock on", "lock object", "scan object", "scan this", "scan"), "lock"),
        (
            (
                "what is this",
                "what is that",
                "what am i pointing",
                "what do you see",
                "tell me what you see",
                "identify",
                "describe",
            ),
            "identify",
        ),
        # Virtual orbs
        (("spawn orb", "add orb", "new orb", "create orb", "spawn object", "add object", "new object"), "spawn_object"),
        (("reset workspace", "reset objects", "reset orbs", "clear orbs", "reset"), "reset_objects"),
        # Detection toggles
        (("yolo off", "disable yolo", "turn off yolo", "stop detection", "detection off", "turn off detection"), "yolo_off"),
        (("yolo on", "enable yolo", "turn on yolo", "start detection", "detection on", "turn on detection"), "yolo_on"),
        (("toggle yolo", "switch yolo"), "toggle_yolo"),
        # Hand skeleton toggles
        (("hands off", "hide hands", "hide skeleton", "skeleton off"), "hands_off"),
        (("hands on", "show hands", "show skeleton", "skeleton on"), "hands_on"),
        (("toggle hands", "toggle skeleton"), "toggle_hands"),
        # Visual FX & guide toggles
        (("effects off", "holo off", "disable effects", "fx off"), "holo_off"),
        (("effects on", "holo on", "enable effects", "fx on"), "holo_on"),
        (("hide guide", "guide off"), "guide_off"),
        (("show guide", "guide on"), "guide_on"),
        (("toggle guide",), "toggle_guide"),
        # Spoken feedback mute/unmute
        (("unmute", "speak", "voice feedback on", "audio on"), "unmute_tts"),
        (("mute", "be quiet", "silence", "quiet", "audio off"), "mute_tts"),
        # System status & exit
        (("system status", "status", "report"), "status"),
        (("shut down", "shutdown", "close app", "exit app", "quit", "exit"), "quit"),
    ]

    for keywords, action in rules:
        for kw in keywords:
            if kw in phrase:
                return {"action": action, "transcript": phrase}

    return None
