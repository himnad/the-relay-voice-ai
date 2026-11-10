
import csv
import os
import time
import requests
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

# Stand-in service URL
URL = "http://127.0.0.1:8002/generate"

# Required output CSV
CSV_FILE = "results.csv"

# Exact CSV columns required by the assignment
FIELDS = [
    "request_id",
    "scenario",
    "source",
    "start_time",
    "first_token_ms",
    "total_ms",
    "status",
    "retries",
    "tokens_in",
    "tokens_out",
    "retrieval_setting",
    "answer_grade"
]


def send_request(request_id, scenario):
    """Send one request and measure its response latency."""

    start_time = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    first_token_ms = "not measured"
    status = "error"

    try:
        response = requests.post(
            URL,
            json={
                "prompt": "Explain self-attention in Transformers."
            },
            stream=True,
            timeout=60
        )

        if response.status_code == 429:
            status = "rate_limited"

        elif response.status_code == 200:
            status = "ok"

            # Measure time until the first response data arrives
            for chunk in response.iter_content(chunk_size=1):
                if chunk:
                    if first_token_ms == "not measured":
                        first_token_ms = round(
                            (time.perf_counter() - start) * 1000, 2
                        )

        else:
            status = "error"

        response.close()

    except requests.exceptions.Timeout:
        status = "timeout"

    except requests.exceptions.RequestException:
        status = "error"

    total_ms = round(
        (time.perf_counter() - start) * 1000, 2
    )

    result = {
        "request_id": request_id,
        "scenario": scenario,
        "source": "stand-in",
        "start_time": start_time,
        "first_token_ms": first_token_ms,
        "total_ms": total_ms,
        "status": status,
        "retries": 0,
        "tokens_in": "not measured",
        "tokens_out": "not measured",
        "retrieval_setting": "not measured",
        "answer_grade": "not measured"
    }

    print(
        f"{request_id} | {scenario} | {status} | "
        f"TTFT: {first_token_ms} | Total: {total_ms} ms"
    )

    return result


def run_scenario(name, request_count, workers, delay):
    """Run a scenario with configurable request concurrency."""

    print(f"\n========== {name.upper()} SCENARIO ==========")

    results = []

    with ThreadPoolExecutor(max_workers=workers) as executor:

        futures = []

        for i in range(request_count):

            request_id = f"{name}-{i + 1:03d}"

            futures.append(
                executor.submit(
                    send_request,
                    request_id,
                    name
                )
            )

            # Control the interval between offered requests
            if delay > 0:
                time.sleep(delay)

        for future in as_completed(futures):
            results.append(future.result())

    return results


def save_results(results):
    """Append new records without overwriting previous experiments."""

    file_exists = (
        os.path.exists(CSV_FILE)
        and os.path.getsize(CSV_FILE) > 0
    )

    if file_exists:

        with open(
            CSV_FILE,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            existing_header = next(csv.reader(file), [])

        if existing_header != FIELDS:
            raise ValueError(
                "Existing results.csv has an unexpected header. "
                "Please back it up and fix the header first."
            )

    with open(
        CSV_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(results)

    print(
        f"\nSaved {len(results)} new records to {CSV_FILE}"
    )


def print_summary(results):
    """Display success, rate-limit and failure statistics."""

    print("\n========== FINAL SUMMARY ==========")

    scenarios = [
        "steady",
        "burst",
        "sustained_overload"
    ]

    for scenario in scenarios:

        scenario_results = [
            r for r in results
            if r["scenario"] == scenario
        ]

        total = len(scenario_results)

        successful = sum(
            r["status"] == "ok"
            for r in scenario_results
        )

        limited = sum(
            r["status"] == "rate_limited"
            for r in scenario_results
        )

        failed = sum(
            r["status"] in ["error", "timeout"]
            for r in scenario_results
        )

        success_rate = (
            successful / total * 100
            if total else 0
        )

        print(
            f"{scenario}: "
            f"Total={total}, "
            f"Success={successful}, "
            f"Rate limited={limited}, "
            f"Failed={failed}, "
            f"Success rate={success_rate:.2f}%"
        )


def main():

    all_results = []

    # -------------------------------------------------
    # Scenario 1: STEADY TRAFFIC
    # Six requests, one at a time, two seconds apart.
    # -------------------------------------------------

    all_results.extend(
        run_scenario(
            name="steady",
            request_count=6,
            workers=1,
            delay=2
        )
    )

    # Wait for the one-minute rate-limit window to reset.
    print("\nWaiting 65 seconds before the burst test...")
    time.sleep(65)

    # -------------------------------------------------
    # Scenario 2: BURST TRAFFIC
    # Twelve requests submitted concurrently.
    # -------------------------------------------------

    all_results.extend(
        run_scenario(
            name="burst",
            request_count=12,
            workers=12,
            delay=0
        )
    )

    # Wait for the one-minute rate-limit window to reset.
    print("\nWaiting 65 seconds before sustained overload...")
    time.sleep(65)

    # -------------------------------------------------
    # Scenario 3: SUSTAINED OVERLOAD
    # Twenty requests offered at 0.5-second intervals,
    # using five concurrent workers.
    # -------------------------------------------------

    all_results.extend(
        run_scenario(
            name="sustained_overload",
            request_count=20,
            workers=5,
            delay=0.5
        )
    )

    # Save raw request-level results.
    save_results(all_results)

    # Print summary for this run only.
    print_summary(all_results)


if __name__ == "__main__":
    main()
