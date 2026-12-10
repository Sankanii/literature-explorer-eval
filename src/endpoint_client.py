"""Reusable client for the RAG endpoint, with caching, logging, retries and a request budget.

Usage:
    from endpoint_client import get_context, chat
    data = get_context("What is WOLF?")
    data = chat("What is WOLF?")
"""

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Project root = the folder above src/. Using it means paths work no matter
# which folder you run the script from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "raw_responses" / "cache"
LOG_FILE = PROJECT_ROOT / "raw_responses" / "requests_log.jsonl"

load_dotenv(PROJECT_ROOT / ".env")
BASE_URL = (os.getenv("ENDPOINT_BASE_URL") or "").rstrip("/")
API_KEY = os.getenv("ENDPOINT_API_KEY")

REQUEST_BUDGET = 1000
RETRY_STATUSES = {429, 502}   # "too many requests" and "bad gateway"
RETRY_WAITS = [5, 10, 20]     # seconds to wait before retry 1, 2, 3
TIMEOUT_SECONDS = 120

# Real (non-cached) requests sent while this Python process has been running.
session_request_count = 0

# When several threads send requests at once, this lock makes sure only one
# of them at a time checks the budget, writes to the log or updates the counter.
_lock = threading.Lock()
_in_flight = 0  # requests sent but not yet logged (counted against the budget)


class EndpointError(Exception):
    """Raised when the endpoint returns an error status (after any retries)."""

    def __init__(self, status, body, latency=None, timestamp=None):
        super().__init__(f"Endpoint returned HTTP {status}: {str(body)[:500]}")
        self.status = status
        self.body = body
        self.latency = latency
        self.timestamp = timestamp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _total_requests_logged():
    """Count all real requests ever sent: one line in the log = one request."""
    if not LOG_FILE.exists():
        return 0
    with open(LOG_FILE, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _cache_path(route, body, variant=None):
    """File name = SHA-256 hash of route + request body (+ variant).

    sort_keys=True makes the same body always produce the same text,
    so the same request always maps to the same cache file.

    variant (e.g. "repeat-1") gives an identical request its own cache entry:
    the first call sends a NEW real request instead of reusing the normal
    cached answer, and re-runs then reuse that new answer.
    """
    key_text = route + json.dumps(body, sort_keys=True, ensure_ascii=False)
    if variant:
        key_text += f"#variant={variant}"
    digest = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"


def _parse(response):
    """Return the response as JSON if possible, otherwise as plain text."""
    try:
        return response.json()
    except ValueError:
        return response.text


def _log(route, body, status, latency, response_body, timestamp, extra=None):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": timestamp,
        "route": route,
        "request": body,
        "status": status,
        "latency_s": round(latency, 3),
        "response": response_body,
        **(extra or {}),  # e.g. method / note for error tests
    }
    # "a" = append mode: add a line to the end, never overwrite earlier lines
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def total_requests_used():
    """All real requests ever sent (counted from the log)."""
    with _lock:
        return _total_requests_logged()


def _send_once(route, body, method="POST", headers=None, raw_data=None, extra_log=None):
    """Send exactly one real HTTP request, log it and count it.

    By default: POST with the JSON body and the API key. headers replaces the
    default headers; raw_data sends raw text instead of JSON (for error tests).
    Returns (status, response_body, latency_seconds, timestamp). A network
    error (timeout, connection refused) is logged with status None and re-raised.
    """
    global session_request_count, _in_flight

    with _lock:
        total = _total_requests_logged()
        if total + _in_flight >= REQUEST_BUDGET:
            raise RuntimeError(f"Request budget used up ({total}/{REQUEST_BUDGET}).")
        _in_flight += 1

    if headers is None:
        headers = {"Content-Type": "application/json"}
        if API_KEY:
            headers["Authorization"] = f"Bearer {API_KEY}"

    timestamp = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    error = None
    try:
        if raw_data is not None:
            response = requests.request(method, BASE_URL + route, headers=headers,
                                        data=raw_data.encode("utf-8"), timeout=TIMEOUT_SECONDS)
        else:
            response = requests.request(method, BASE_URL + route, headers=headers,
                                        json=body, timeout=TIMEOUT_SECONDS)
        status, response_body = response.status_code, _parse(response)
    except requests.RequestException as e:
        # The request still went out (and counts), so log it before re-raising
        error = e
        status, response_body = None, f"{type(e).__name__}: {e}"
    latency = time.perf_counter() - start

    with _lock:
        _in_flight -= 1
        logged_body = raw_data if raw_data is not None else body
        _log(route, logged_body, status, latency, response_body, timestamp, extra_log)
        session_request_count += 1
        print(f"[budget] real requests: {session_request_count} this run, "
              f"{_total_requests_logged()}/{REQUEST_BUDGET} total  "
              f"(HTTP {status}, {latency:.2f}s)")

    if error is not None:
        raise error
    return status, response_body, latency, timestamp


def _meta_from_log(route, body):
    """For cache files written before metadata was stored: find the
    successful request in the log and take its status, latency and time."""
    meta = {"status": None, "latency_s": None, "timestamp": None}
    if LOG_FILE.exists():
        with open(LOG_FILE, encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                if (entry["route"] == route and entry["request"] == body
                        and entry["status"] and 200 <= entry["status"] < 300):
                    meta = {k: entry[k] for k in ("status", "latency_s", "timestamp")}
    return meta


def _request_with_meta(route, body, variant=None):
    """Return {"response", "status", "latency_s", "timestamp", "cached"}.

    Uses the cache if possible; otherwise calls the endpoint (with retries).
    For a cached response, status/latency/timestamp are from the original request.
    variant: see _cache_path (forces a separate, new request for a repeat).
    """
    if not BASE_URL:
        raise RuntimeError("ENDPOINT_BASE_URL is not set in .env")

    cache_file = _cache_path(route, body, variant)
    if cache_file.exists():
        print(f"[cache] {route} (no request sent)")
        with open(cache_file, encoding="utf-8") as f:
            cached = json.load(f)
        meta = cached.get("meta") or _meta_from_log(route, body)
        return {"response": cached["response"], "cached": True, **meta}

    status, response_body, latency, timestamp = _send_once(route, body)

    # Retry only on 429/502, waiting longer each time (5s, 10s, 20s)
    for wait in RETRY_WAITS:
        if status not in RETRY_STATUSES:
            break
        print(f"[retry] HTTP {status}, waiting {wait}s...")
        time.sleep(wait)
        status, response_body, latency, timestamp = _send_once(route, body)

    if not 200 <= status < 300:
        raise EndpointError(status, response_body, round(latency, 3), timestamp)

    # Only successful responses are cached, so errors are retried next time
    meta = {"status": status, "latency_s": round(latency, 3), "timestamp": timestamp}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump({"route": route, "request": body, "variant": variant, "meta": meta,
                   "response": response_body}, f, indent=2, ensure_ascii=False)
    return {"response": response_body, "cached": False, **meta}


def _request(route, body):
    return _request_with_meta(route, body)["response"]


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def get_context(query):
    """POST /v1/context: returns the passages the RAG system retrieves for a query."""
    return _request("/v1/context", {"query": query})


def _chat_body(question):
    return {"messages": [{"role": "user", "content": question}]}


def chat(question):
    """POST /v1/chat/completions: returns the RAG system's generated answer."""
    return _request("/v1/chat/completions", _chat_body(question))


def chat_with_meta(question, variant=None):
    """Like chat(), but returns {"response", "status", "latency_s", "timestamp", "cached"}.

    variant="repeat-1" etc. sends a new request instead of reusing the normal
    cached answer (it is cached under its own key, so re-runs cost nothing).
    """
    return _request_with_meta("/v1/chat/completions", _chat_body(question), variant)


def chat_messages_with_meta(messages, variant=None):
    """Send a whole conversation: a list of {"role": ..., "content": ...}."""
    return _request_with_meta("/v1/chat/completions", {"messages": messages}, variant)


def context_with_meta(query, variant=None):
    """Like get_context(), but with status/latency/timestamp/cached."""
    return _request_with_meta("/v1/context", {"query": query}, variant)


def raw_request(route, method="POST", json_body=None, raw_data=None, auth="default",
                note=""):
    """Send one request exactly as given, for error-handling tests.

    No cache and no retries, but it IS logged and counted against the budget.
    auth: "default" (the real key), "none" (no Authorization header), or any
    other string, sent as "Bearer <string>" (e.g. a wrong key).
    The key itself is never written to the log.
    Returns (status, response_body, latency_seconds).
    """
    if not BASE_URL:
        raise RuntimeError("ENDPOINT_BASE_URL is not set in .env")
    headers = {"Content-Type": "application/json"}
    if auth == "default" and API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    elif auth not in ("default", "none"):
        headers["Authorization"] = f"Bearer {auth}"
    status, body, latency, _ = _send_once(route, json_body, method=method, headers=headers,
                                          raw_data=raw_data,
                                          extra_log={"method": method, "note": note})
    return status, body, latency
