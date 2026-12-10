"""Check that the Lehmus judge models and embedding model are reachable.

Run from the project folder (with the venv activated):
    python src/test_lehmus.py
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

NAMES = ["LEHMUS_BASE_URL", "LEHMUS_API_KEY", "JUDGE_MODEL_SMALL",
         "JUDGE_MODEL_LARGE", "EMBEDDING_MODEL"]
settings = {name: os.getenv(name) for name in NAMES}
missing = [name for name, value in settings.items() if not value]
if missing:
    sys.exit(f"Missing in .env: {', '.join(missing)}")

# Lehmus speaks the OpenAI API format, so the official openai library works
# once it is pointed at the Lehmus URL instead of OpenAI's.
client = OpenAI(base_url=settings["LEHMUS_BASE_URL"],
                api_key=settings["LEHMUS_API_KEY"],
                timeout=120)

# 1. One short message to each chat model
for label in ["JUDGE_MODEL_SMALL", "JUDGE_MODEL_LARGE"]:
    model = settings[label]
    print(f"--- {label}: {model}")
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hello in one sentence."}],
        )
        print(response.choices[0].message.content)
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")

# 2. One embedding
model = settings["EMBEDDING_MODEL"]
print(f"--- EMBEDDING_MODEL: {model}")
try:
    response = client.embeddings.create(model=model, input="Bananas are yellow.")
    vector = response.data[0].embedding
    print(f"Embedding length: {len(vector)}")
    print(f"First 5 values: {vector[:5]}")
except Exception as e:
    print(f"ERROR: {type(e).__name__}: {e}")
