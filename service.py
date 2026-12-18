import re
import numpy as np  # type: ignore
from deep_translator import GoogleTranslator, MyMemoryTranslator  # type: ignore
from keras.layers import Embedding, LSTM  # type: ignore
from keras.models import Sequential  # type: ignore


DIRECTION_CONFIG = {
    "id_to_en": {
        "source": "id",
        "target": "en",
        "mymemory_source": "id-ID",
        "mymemory_target": "en-GB",
        "label_source": "Bahasa Indonesia",
        "label_target": "Bahasa Inggris",
        "badge": "Indonesia ➔ Inggris",
    },
    "en_to_id": {
        "source": "en",
        "target": "id",
        "mymemory_source": "en-GB",
        "mymemory_target": "id-ID",
        "label_source": "Bahasa Inggris",
        "label_target": "Bahasa Indonesia",
        "badge": "Inggris ➔ Indonesia",
    },
}

VOCAB_SIZE = 1000
EMBEDDING_DIM = 32
LSTM_UNITS = 64

_lstm_model = Sequential([
    Embedding(input_dim=VOCAB_SIZE, output_dim=EMBEDDING_DIM),
    LSTM(units=LSTM_UNITS, return_sequences=False),
])


def get_direction_config(direction: str) -> dict:
    return DIRECTION_CONFIG.get(direction, DIRECTION_CONFIG["id_to_en"])


def analyze_sequence_lstm(text: str) -> dict:
    words = re.findall(r"\b\w+\b", (text or "").lower())
    if not words:
        return {
            "token_count": 0,
            "tokens": [],
            "hidden_preview": [],
        }

    token_ids = [(abs(hash(w)) % (VOCAB_SIZE - 1)) + 1 for w in words]
    x = np.array([token_ids], dtype=np.int32)
    hidden_state = _lstm_model.predict(x, verbose=0)[0]

    return {
        "token_count": len(token_ids),
        "tokens": token_ids[:10],
        "hidden_preview": [round(float(val), 4) for val in hidden_state[:5]],
    }


def translate_text(text: str, direction: str = "id_to_en") -> dict:
    cfg = get_direction_config(direction)
    clean_text = (text or "").strip()

    if not clean_text:
        return {
            "ok": False,
            "error": "Teks input tidak boleh kosong.",
            "translated_text": "",
            "engine": "",
            "lstm": {},
        }

    lstm_info = analyze_sequence_lstm(clean_text)

    try:
        translated = GoogleTranslator(
            source=cfg["source"],
            target=cfg["target"],
        ).translate(clean_text)
        return {
            "ok": True,
            "error": "",
            "translated_text": translated,
            "engine": "Google Translate + LSTM Seq",
            "lstm": lstm_info,
        }
    except Exception:
        try:
            translated = MyMemoryTranslator(
                source=cfg["mymemory_source"],
                target=cfg["mymemory_target"],
            ).translate(clean_text)
            return {
                "ok": True,
                "error": "",
                "translated_text": translated,
                "engine": "MyMemory (Fallback) + LSTM Seq",
                "lstm": lstm_info,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Gagal menerjemahkan teks: {str(exc)}",
                "translated_text": "",
                "engine": "Error",
                "lstm": lstm_info,
            }