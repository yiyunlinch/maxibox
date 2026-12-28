"""Sprache des Kindes erkennen und eine passende Stimme wählen.

Whisper nennt die erkannte Sprache (als englischen Namen oder Code); die Stimmen
kommen aus der Liste von edge-tts.
"""

# Sprachen von Whisper: Code -> englischer Name
NAMES = dict(pair.split(":") for pair in (
    "en:English zh:Chinese de:German es:Spanish ru:Russian ko:Korean fr:French ja:Japanese "
    "pt:Portuguese tr:Turkish pl:Polish ca:Catalan nl:Dutch ar:Arabic sv:Swedish it:Italian "
    "id:Indonesian hi:Hindi fi:Finnish vi:Vietnamese he:Hebrew uk:Ukrainian el:Greek ms:Malay "
    "cs:Czech ro:Romanian da:Danish hu:Hungarian ta:Tamil no:Norwegian th:Thai ur:Urdu "
    "hr:Croatian bg:Bulgarian lt:Lithuanian la:Latin mi:Maori ml:Malayalam cy:Welsh sk:Slovak "
    "te:Telugu fa:Persian lv:Latvian bn:Bengali sr:Serbian az:Azerbaijani sl:Slovenian "
    "kn:Kannada et:Estonian mk:Macedonian br:Breton eu:Basque is:Icelandic hy:Armenian "
    "ne:Nepali mn:Mongolian bs:Bosnian kk:Kazakh sq:Albanian sw:Swahili gl:Galician mr:Marathi "
    "pa:Punjabi si:Sinhala km:Khmer sn:Shona yo:Yoruba so:Somali af:Afrikaans oc:Occitan "
    "ka:Georgian be:Belarusian tg:Tajik sd:Sindhi gu:Gujarati am:Amharic yi:Yiddish lo:Lao "
    "uz:Uzbek fo:Faroese ht:Haitian ps:Pashto tk:Turkmen nn:Nynorsk mt:Maltese sa:Sanskrit "
    "lb:Luxembourgish my:Myanmar bo:Tibetan tl:Tagalog mg:Malagasy as:Assamese tt:Tatar "
    "haw:Hawaiian ln:Lingala ha:Hausa ba:Bashkir jw:Javanese su:Sundanese"
).split())
CODES = {name.lower(): code for code, name in NAMES.items()}
CODES.update({"cantonese": "zh", "yue": "zh", "mandarin": "zh"})

# Wo edge-tts einen anderen Code verwendet als Whisper
VOICE_CODES = {"no": "nb", "nn": "nb", "tl": "fil", "jw": "jv"}
FALLBACK = "en"


def detect_language(whisper_language: str) -> str:
    """Code der erkannten Sprache; Englisch, wenn Whisper nichts Bekanntes meldet."""
    value = (whisper_language or "").strip().lower()
    return value if value in NAMES else CODES.get(value, FALLBACK)


def pick_voice(voices: list, language: str, voice_key: str):
    """Name einer Stimme aus edge_tts.list_voices(), oder None."""
    prefix = VOICE_CODES.get(language, language) + "-"
    matches = sorted((v for v in voices if v["Locale"].startswith(prefix)),
                     key=lambda v: v["ShortName"])
    gender = "Male" if voice_key == "boy" else "Female"
    preferred = [v for v in matches if v["Gender"] == gender] or matches
    return preferred[0]["ShortName"] if preferred else None
