import csv
import shutil
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_FILE = BASE_DIR / "results.csv"
BACKUP_FILE = BASE_DIR / "results_before_id_fix.csv"

def fix_request_ids():
    # Preserve the original CSV before making any changes.
    shutil.copy2(RESULTS_FILE, BACKUP_FILE)

    with open(RESULTS_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)

    original_ids = [row["request_id"] for row in rows]
    counts = Counter()
    changed = 0

    # Give repeated IDs a unique suffix without deleting any records.
    for row in rows:
        original_id = row["request_id"]
        counts[original_id] += 1

        if counts[original_id] > 1:
            row["request_id"] = f"{original_id}-run{counts[original_id]}"
            changed += 1

    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    final_ids = [row["request_id"] for row in rows]

    print("\n========== ID FIX SUMMARY ==========")
    print("Total records preserved:", len(rows))
    print("IDs changed:", changed)
    print("Unique IDs:", len(set(final_ids)))
    print("Remaining duplicate IDs:",
          len(final_ids) - len(set(final_ids)))
    print("Backup:", BACKUP_FILE)

if __name__ == "__main__":
    fix_request_ids()