import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "openai/gpt-oss-20b"

if not API_KEY:
    raise ValueError("GROQ_API_KEY not found")

URL = "https://api.groq.com/openai/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

payload = {
    "model": MODEL,
    "messages": [
        {"role": "user", "content": "Explain attention in one sentence."}
    ],
    "max_completion_tokens": 100,
    "reasoning_effort": "low"
}

rate_headers = [
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
    "retry-after"
]

for i in range(1, 4):
    print(f"\n========== REQUEST {i} ==========")

    start = time.perf_counter()

    try:
        response = requests.post(
            URL,
            headers=headers,
            json=payload,
            timeout=60
        )

        elapsed = (time.perf_counter() - start) * 1000

        print("HTTP status:", response.status_code)
        print("Latency:", round(elapsed, 2), "ms")

        for name in rate_headers:
            print(name, ":", response.headers.get(name, "not provided"))

        if response.ok:
            data = response.json()
            print("Usage:", data.get("usage", "not provided"))
        else:
            print("Error:", response.text[:500])

    except requests.RequestException as error:
        print("Request error:", str(error))

    if i < 3:
        time.sleep(2)