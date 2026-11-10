import csv
import shutil
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_FILE = BASE_DIR / "results.csv"
BACKUP_FILE = BASE_DIR / "results_backup.csv"

# Exact CSV columns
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


def clean_results():
    # Check whether results.csv exists
    if not CSV_FILE.exists():
        print("ERROR: results.csv not found.")
        return

    # Create a backup before modifying the original
    shutil.copy2(CSV_FILE, BACKUP_FILE)
    print("Backup created:", BACKUP_FILE)

    # Read existing results
    with open(CSV_FILE, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Correct records with empty responses
    failed_ids = {
        "baseline-003",
        "baseline-004",
        "baseline-005",
        "baseline-corrected-003",
        "baseline-corrected-004",
        "baseline-corrected-005",
        "baseline-retry-003",
        "baseline-retry-004",
        "baseline-retry-005"
    }

    for row in rows:
        request_id = row["request_id"]

        if request_id in failed_ids:
            row["status"] = "error"

        # Replace blank values with explicit missing-data labels
        for field in FIELDS:
            if row.get(field, "").strip() == "":
                row[field] = "not measured"

    # Record the successful diagnostic request
    diagnostic_id = "diagnostic-001"

    existing_ids = {row["request_id"] for row in rows}

    if diagnostic_id not in existing_ids:
        diagnostic_result = {
            "request_id": diagnostic_id,
            "scenario": "steady",
            "source": "real",
            "start_time": "not measured",
            "first_token_ms": "1032.42",
            "total_ms": "1106.03",
            "status": "ok",
            "retries": "0",
            "tokens_in": "not measured",
            "tokens_out": "not measured",
            "retrieval_setting": "not measured",
            "answer_grade": "not measured"
        }

        rows.append(diagnostic_result)
        print("Added successful diagnostic request.")

    # Write cleaned results
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # Display summary
    successful = sum(1 for r in rows if r["status"] == "ok")
    errors = sum(1 for r in rows if r["status"] == "error")

    print("\n----- CLEANUP COMPLETE -----")
    print("Total records:", len(rows))
    print("Successful requests:", successful)
    print("Failed requests:", errors)
    print("CSV saved:", CSV_FILE)


if __name__ == "__main__":
    clean_results()