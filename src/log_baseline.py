import os
import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_FILE = BASE_DIR / "results.csv"

# Load environment variables
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)
MODEL = "openai/gpt-oss-20b"

# Exact CSV columns required by the assignment
FIELDS = [
    "request_id", "scenario", "source", "start_time",
    "first_token_ms", "total_ms", "status", "retries",
    "tokens_in", "tokens_out", "retrieval_setting", "answer_grade"
]

# Three short questions for comparable baseline measurements
questions = [
    "Explain scaled dot-product attention in exactly 3 sentences.",
    "Explain how the Transformer encoder works in exactly 3 sentences.",
    "Explain why self-attention models long-range dependencies in exactly 3 sentences."
]


def save_result(result):
    """Append one result without overwriting existing CSV data."""

    file_exists = CSV_FILE.exists()

    with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if not file_exists or CSV_FILE.stat().st_size == 0:
            writer.writeheader()

        writer.writerow(result)


def run_request(request_number, prompt):
    # New IDs preserve all previous attempts
    request_id = f"baseline-short-{request_number:03d}"

    start_time = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    first_token = None
    answer = ""
    status = "ok"
    finish_reason = ""

    print(f"\nRequest {request_number}: {prompt}\n")

    try:
        # Send streaming request using the verified configuration
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_completion_tokens=1024,
            reasoning_effort="low",
            stream=True,
            include_reasoning=False
        )

        # Receive response piece by piece
        for chunk in stream:
            if chunk.choices:
                choice = chunk.choices[0]

                if choice.finish_reason:
                    finish_reason = choice.finish_reason

                content = choice.delta.content

                if content:
                    if first_token is None:
                        first_token = time.perf_counter()

                    answer += content
                    print(content, end="", flush=True)

        # Validate response completion
        if not answer.strip():
            status = "error"
            print("\nERROR: Empty response received.")

        elif finish_reason == "length":
            status = "error"
            print("\nWARNING: Response was truncated by the token limit.")

    except Exception as e:
        status = "error"
        print("\nRequest failed:", str(e))

    end = time.perf_counter()

    # Calculate time to first token
    ttft = (
        round((first_token - start) * 1000, 2)
        if first_token is not None else ""
    )

    # Calculate total response time
    total = round((end - start) * 1000, 2)

    print("\n\n----- MEASUREMENTS -----")
    print("TTFT:", ttft, "ms")
    print("Total latency:", total, "ms")
    print("Status:", status)
    print("Finish reason:", finish_reason)

    # Prepare CSV record
    result = {
        "request_id": request_id,
        "scenario": "steady",
        "source": "real",
        "start_time": start_time,
        "first_token_ms": ttft,
        "total_ms": total,
        "status": status,
        "retries": 0,
        "tokens_in": "",
        "tokens_out": "",
        "retrieval_setting": "",
        "answer_grade": ""
    }

    # Save every attempt, including failures
    save_result(result)

    print("Saved to results.csv")

    return result


def main():
    print("Starting short baseline experiment...")

    # Read existing request IDs to avoid duplicate experiments
    if CSV_FILE.exists():
        with open(CSV_FILE, "r", newline="", encoding="utf-8") as f:
            existing_ids = {
                row["request_id"]
                for row in csv.DictReader(f)
            }
    else:
        existing_ids = set()

    # Run three baseline requests
    for i, question in enumerate(questions, start=3):

        request_id = f"baseline-short-{i:03d}"

        if request_id in existing_ids:
            print(f"Skipping existing request: {request_id}")
            continue

        run_request(i, question)

    print("\n----- SHORT BASELINE COMPLETE -----")

    # Display total CSV records
    if CSV_FILE.exists():
        with open(CSV_FILE, "r", newline="", encoding="utf-8") as f:
            total_rows = sum(1 for _ in csv.DictReader(f))

        print("Total CSV records:", total_rows)

    print("CSV location:", CSV_FILE)


if __name__ == "__main__":
    main()