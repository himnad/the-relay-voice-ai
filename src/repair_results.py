
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ANSWER_FILE = BASE_DIR / "experiments" / "generated_answers.csv"
RESULTS_FILE = BASE_DIR / "results.csv"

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


def repair_results():

    # Read generated answers
    with open(
        ANSWER_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:
        answers = list(csv.DictReader(file))

    # Read existing raw results to prevent duplicates
    with open(
        RESULTS_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:
        existing = list(csv.DictReader(file))

    existing_ids = {
        row["request_id"]
        for row in existing
    }

    new_rows = []

    for answer in answers:

        request_id = (
            answer["setting"]
            + "-"
            + answer["question_id"]
        )

        if request_id in existing_ids:
            continue

        new_rows.append({
            "request_id": request_id,
            "scenario": "retrieval",
            "source": "real",
            "start_time": "not measured",
            "first_token_ms": answer["first_token_ms"],
            "total_ms": answer["total_ms"],
            "status": answer["status"],
            "retries": 0,
            "tokens_in": answer["tokens_in"],
            "tokens_out": answer["tokens_out"],
            "retrieval_setting": answer["setting"],
            "answer_grade": answer["answer_grade"]
        })

    # Append only missing records
    with open(
        RESULTS_FILE,
        "a",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writerows(new_rows)

    print("\n========== REPAIR SUMMARY ==========")
    print("Generated answer records:", len(answers))
    print("New records appended:", len(new_rows))
    print("Duplicate records skipped:", len(answers) - len(new_rows))
    print("Output:", RESULTS_FILE)


if __name__ == "__main__":
    repair_results()
