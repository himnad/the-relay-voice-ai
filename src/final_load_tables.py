import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE / "results.csv")

for col in [
    "first_token_ms", "total_ms", "retries",
    "tokens_in", "tokens_out"
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

def percentile(series, p):
    values = series.dropna()
    return round(values.quantile(p), 2) if len(values) else "not measured"

def mean_value(series):
    values = series.dropna()
    return round(values.mean(), 2) if len(values) else "not measured"

latency_rows = []
outcome_rows = []

for (source, scenario), group in df.groupby(["source", "scenario"]):
    total = len(group)
    counts = group["status"].value_counts()

    # Latency percentiles use successful requests only.
    successful = group[group["status"] == "ok"]

    latency_rows.append({
        "source": source,
        "scenario": scenario,
        "requests": total,
        "successful_requests": len(successful),
        "duration_seconds": "not measured",
        "offered_rate_requests_per_second": "not measured",
        "TTFT_p50_ms": percentile(successful["first_token_ms"], 0.50),
        "TTFT_p95_ms": percentile(successful["first_token_ms"], 0.95),
        "TTFT_p99_ms": percentile(successful["first_token_ms"], 0.99),
        "total_p50_ms": percentile(successful["total_ms"], 0.50),
        "total_p95_ms": percentile(successful["total_ms"], 0.95),
        "total_p99_ms": percentile(successful["total_ms"], 0.99),
    })

    success = counts.get("ok", 0)
    limited = counts.get("rate_limited", 0)
    timeout = counts.get("timeout", 0)
    errors = counts.get("error", 0)

    outcome_rows.append({
        "source": source,
        "scenario": scenario,
        "requests": total,
        "succeeded_pct": round(success / total * 100, 2),
        "rate_limited_pct": round(limited / total * 100, 2),
        "timeout_given_up_pct": round(
            (timeout + errors) / total * 100, 2
        ),
        "errors_pct": round(errors / total * 100, 2),
        "mean_retries_per_request": mean_value(group["retries"]),
        "peak_queue": "not measured",
        "mean_tokens_in": mean_value(group["tokens_in"]),
        "mean_tokens_out": mean_value(group["tokens_out"]),
        "cost_per_1000_answers": "not measured",
    })

table_a = pd.DataFrame(latency_rows)
table_b = pd.DataFrame(outcome_rows)

table_a.to_csv(BASE / "experiments" / "table_2a_latency.csv", index=False)
table_b.to_csv(BASE / "experiments" / "table_2b_outcomes.csv", index=False)

print("\n========== TABLE 2A: SUCCESSFUL REQUEST LATENCY ==========")
print(table_a.to_string(index=False))

print("\n========== TABLE 2B: REQUEST OUTCOMES ==========")
print(table_b.to_string(index=False))

print("\nBoth tables saved successfully.")