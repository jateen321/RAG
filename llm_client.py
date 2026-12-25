"""Central factory for the Gemini Developer API client."""

from google import genai
from google.genai import types

from config import GEMINI_API_KEY

# Gemini answers 503 "model is experiencing high demand" during load spikes. Those
# are transient, so chat calls retry them: up to 4 attempts, waiting about 1, 2, 4 s.
# 429 (quota) is NOT retried here: rag_engine._quota_guard turns it into a clear
# user message instead of waiting on a limit that will not lift in seconds.
_RETRY_OPTIONS = types.HttpRetryOptions(
    attempts=4,
    initial_delay=1.0,
    max_delay=8.0,
    http_status_codes=[500, 502, 503, 504],
)


def get_client(*, retry: bool = False) -> genai.Client:
    """Build a Gemini Developer API client using the configured API key.

    ``retry=True`` retries transient 5xx errors inside the SDK. It is opt-in
    because the indexer and OCR run their own retry and pacing loops; stacking
    SDK retries under those would multiply attempts.
    """
    if not retry:
        return genai.Client(api_key=GEMINI_API_KEY)
    return genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(retry_options=_RETRY_OPTIONS),
    )
