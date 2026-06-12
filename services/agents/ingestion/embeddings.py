import time
import google.genai as genai
from google.genai import types
from google.genai import errors as genai_errors
from app.config import GOOGLE_API_KEY, EMBEDDING_MODEL

client = genai.Client(api_key=GOOGLE_API_KEY)

# Free tier of gemini-embedding-001 is ~5 RPM. Space calls to stay under.
_MIN_INTERVAL_S = 13.0
_last_call_ts = 0.0


def generate_embedding(text: str) -> list[float]:
    """Generate embedding using Gemini embedding model, with rate-limit pacing and retry."""
    global _last_call_ts
    wait = _MIN_INTERVAL_S - (time.monotonic() - _last_call_ts)
    if wait > 0:
        time.sleep(wait)

    delay = 15
    for attempt in range(6):
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text,
                config=types.EmbedContentConfig(output_dimensionality=768),
            )
            _last_call_ts = time.monotonic()
            return result.embeddings[0].values
        except genai_errors.ClientError as e:
            # Free tier sometimes returns 400 API_KEY_INVALID on quota exhaustion.
            status = getattr(e, "status_code", None) or getattr(e, "code", None)
            if status in (429, 400, 503) and attempt < 5:
                time.sleep(delay)
                delay *= 2
                continue
            raise
