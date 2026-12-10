"""Send one test request to the RAG endpoint's /v1/context route and print the result.

Run from the project folder (with the venv activated):
    python src/test_connection.py
"""

import json
import os
import sys

import requests
from dotenv import load_dotenv

# Read the variables in the .env file and put them into os.environ
load_dotenv()

base_url = os.getenv("ENDPOINT_BASE_URL")
api_key = os.getenv("ENDPOINT_API_KEY")

if not base_url:
    sys.exit("ENDPOINT_BASE_URL is not set. Copy .env.example to .env and fill it in.")

url = base_url.rstrip("/") + "/v1/context"
headers = {"Content-Type": "application/json"}
if api_key:
    headers["Authorization"] = f"Bearer {api_key}"

# NOTE: assumes the endpoint takes a POST with a JSON body {"query": "..."}.
# If your API expects a different field name or method, change it here.
payload = {"query": "What is WOLF?"}

print(f"POST {url}")
try:
    response = requests.post(url, headers=headers, json=payload, timeout=60)
except requests.RequestException as e:
    sys.exit(f"Request failed: {e}")

print(f"Status code: {response.status_code}")
try:
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))
except ValueError:
    # The response wasn't JSON, so print the raw text instead
    print(response.text)
