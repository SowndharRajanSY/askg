"""
fetch_models.py
Fetches the daily-updated list of working no-auth text models from g4f-working.
Source: https://github.com/Free-AI-Things/g4f-working
"""

import requests
import json
import os
from datetime import date

WORKING_RESULTS_URL = (
    "https://raw.githubusercontent.com/Free-AI-Things/g4f-working"
    "/main/working/working_results.txt"
)

_CACHE_FILE = os.path.join(os.path.dirname(__file__), ".model_cache.json")


def fetch_text_models(use_cache: bool = True) -> list[dict]:
    """
    Return a list of dicts  {provider, model}  for every working no-auth text
    model.  Results are cached locally for the rest of the calendar day so
    repeated calls don't hammer the upstream URL.

    Set  use_cache=False  to force a fresh fetch.
    """
    if use_cache:
        cached = _load_cache()
        if cached is not None:
            return cached

    models = _fetch_remote()
    _save_cache(models)
    return models


def _fetch_remote() -> list[dict]:
    response = requests.get(WORKING_RESULTS_URL, timeout=20)
    response.raise_for_status()

    result = []
    for line in response.text.strip().splitlines():
        parts = line.strip().split("|")
        if len(parts) != 3:
            continue
        provider, model, model_type = parts
        if model_type.strip().lower() == "text":
            result.append({
                "provider": provider.strip(),
                "model": model.strip(),
            })

    return result


def _load_cache() -> list[dict] | None:
    try:
        with open(_CACHE_FILE) as f:
            data = json.load(f)
        if data.get("date") == str(date.today()):
            return data["models"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        pass
    return None


def _save_cache(models: list[dict]) -> None:
    try:
        with open(_CACHE_FILE, "w") as f:
            json.dump({"date": str(date.today()), "models": models}, f)
    except OSError:
        pass


if __name__ == "__main__":
    data = fetch_text_models(use_cache=False)
    print(f"Fetched {len(data)} working text models:")
    print(json.dumps(data, indent=2))
