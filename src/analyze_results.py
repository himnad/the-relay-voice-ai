
import pandas as pd

FILE = "results.csv"

df = pd.read_csv(FILE)

# Convert measurements to numeric values.
df["first_token_ms"] = pd.to_numeric(
    df["first_token_ms"], errors="coerce"
)

df["total_ms"] = pd.to_numeric(
    df["total_ms"], errors="coerce"
)

print("\n========== DATASET OVERVIEW ==========")
print("Total records:", len(df))
print("\nRecords by source:")
print(df["source"].value_counts(dropna=False))

print("\nRecords by scenario and source:")
print(
    df.groupby(["source", "scenario", "status"])
      .size()
      .to_string()
)

# Analyze each source and scenario separately.
print("\n========== LATENCY AND OUTCOME ANALYSIS ==========")

for (source, scenario), group in df.groupby(
    ["source", "scenario"]
):

    total = len(group)

    successful = (group["status"] == "ok").sum()
    limited = (group["status"] == "rate_limited").sum()
    timeout = (group["status"] == "timeout").sum()
    errors = (group["status"] == "error").sum()

    success_rate = successful / total * 100 if total else 0
    limited_rate = limited / total * 100 if total else 0

    print(f"\nSource: {source} | Scenario: {scenario}")
    print("Requests:", total)
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Rate limited: {limited_rate:.2f}%")
    print("Timeouts:", timeout)
    print("Errors:", errors)

    valid = group[group["status"] == "ok"]

    if not valid.empty:

        print("\nTTFT percentiles (ms):")
        print(
            valid["first_token_ms"].quantile(
                [0.50, 0.95, 0.99]
            ).to_string()
        )

        print("\nTotal latency percentiles (ms):")
        print(
            valid["total_ms"].quantile(
                [0.50, 0.95, 0.99]
            ).to_string()
        )

# Save grouped summary for later assignment tables.
summary = []

for (source, scenario), group in df.groupby(
    ["source", "scenario"]
):

    valid = group[group["status"] == "ok"]
    total = len(group)

    summary.append({
        "source": source,
        "scenario": scenario,
        "requests": total,
        "success_percent": round(
            (group["status"] == "ok").mean() * 100, 2
        ),
        "rate_limited_percent": round(
            (group["status"] == "rate_limited").mean() * 100, 2
        ),
        "timeout_percent": round(
            (group["status"] == "timeout").mean() * 100, 2
        ),
        "ttft_p50_ms": (
            valid["first_token_ms"].quantile(0.50)
            if not valid.empty else None
        ),
        "ttft_p95_ms": (
            valid["first_token_ms"].quantile(0.95)
            if not valid.empty else None
        ),
        "ttft_p99_ms": (
            valid["first_token_ms"].quantile(0.99)
            if not valid.empty else None
        ),
        "total_p50_ms": (
            valid["total_ms"].quantile(0.50)
            if not valid.empty else None
        ),
        "total_p95_ms": (
            valid["total_ms"].quantile(0.95)
            if not valid.empty else None
        ),
        "total_p99_ms": (
            valid["total_ms"].quantile(0.99)
            if not valid.empty else None
        )
    })

summary_df = pd.DataFrame(summary)
summary_df.to_csv(
    "experiments/scenario_summary.csv",
    index=False
)

print("\nSaved summary to experiments/scenario_summary.csv")
