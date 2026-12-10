"""Send a few exploratory queries to both routes and print the raw JSON.

Run from the project folder (with the venv activated):
    python src/explore.py
"""

import json

from endpoint_client import EndpointError, chat, get_context

QUERIES = [
    "What is WOLF?",
    "What is retrieval-augmented generation?",
    "What is the capital of France?",  # out-of-scope test
]

ROUTES = [
    ("/v1/context", get_context),
    ("/v1/chat/completions", chat),
]

for query in QUERIES:
    for route, func in ROUTES:
        print("=" * 80)
        print(f"{route}  |  {query}")
        print("=" * 80)
        try:
            result = func(query)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        except EndpointError as e:
            # Print the error and keep going with the next query
            print(f"ERROR: HTTP {e.status}")
            print(json.dumps(e.body, indent=2, ensure_ascii=False))
        print()
