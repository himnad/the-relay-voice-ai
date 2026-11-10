import pandas as pd
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
EXP = BASE / "experiments"

GRADE_FILE = EXP / "answer_grading_reviewed.csv"
ANSWER_FILE = EXP / "generated_answers.csv"
RESULT_FILE = BASE / "results.csv"

# Load all files
grades = pd.read_csv(GRADE_FILE)
answers = pd.read_csv(ANSWER_FILE)
results = pd.read_csv(RESULT_FILE)

# Back up original files
shutil.copy2(ANSWER_FILE, EXP / "generated_answers_backup.csv")
shutil.copy2(RESULT_FILE, BASE / "results_before_grades.csv")

# Update generated_answers.csv using setting, question and run number
for (setting, qid), group in grades.groupby(
    ["setting", "question_id"], sort=False
):
    answer_indices = answers[
        (answers["setting"] == setting) &
        (answers["question_id"] == qid)
    ].index.tolist()

    grade_group = group.sort_values("run_number")

    if len(answer_indices) != len(grade_group):
        raise ValueError(f"Answer count mismatch: {setting}, {qid}")

    for idx, (_, grade_row) in zip(answer_indices, grade_group.iterrows()):
        answers.loc[idx, "answer_grade"] = grade_row["manual_grade"]

# Update results.csv using unique request IDs
for _, grade_row in grades.iterrows():
    base_id = f"{grade_row['setting']}-{grade_row['question_id']}"
    run = int(grade_row["run_number"])
    request_id = base_id if run == 1 else f"{base_id}-run{run}"

    mask = results["request_id"] == request_id

    if mask.sum() != 1:
        raise ValueError(f"Expected one result for {request_id}, found {mask.sum()}")

    results.loc[mask, "answer_grade"] = grade_row["manual_grade"]

# Save updated files
answers.to_csv(ANSWER_FILE, index=False)
results.to_csv(RESULT_FILE, index=False)

print("========== GRADE MERGE COMPLETE ==========")
print("\nGrades:")
print(grades["manual_grade"].value_counts().to_string())

print("\nGenerated answers:")
print(answers["answer_grade"].value_counts().to_string())

print("\nResults retrieval grades:")
print(results[results["scenario"] == "retrieval"]["answer_grade"]
      .value_counts().to_string())

print("\nUpdated:", ANSWER_FILE)
print("Updated:", RESULT_FILE)