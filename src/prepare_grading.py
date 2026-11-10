import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

answers_file = BASE / "experiments" / "generated_answers.csv"
retrieval_file = BASE / "experiments" / "retrieval_results.csv"
output_file = BASE / "experiments" / "answer_grading.csv"

answers = pd.read_csv(answers_file)
retrieval = pd.read_csv(retrieval_file)

grading_rows = []

for (setting, qid), group in answers.groupby(
    ["setting", "question_id"], sort=False
):
    evidence = retrieval[
        (retrieval["setting"] == setting) &
        (retrieval["question_id"] == qid)
    ].sort_values("rank")

    evidence_text = "\n\n".join(
        f"[{row['source']}, page {row['page']}, rank {row['rank']}]\n"
        f"{row['retrieved_text']}"
        for _, row in evidence.iterrows()
    )

    for run_number, (_, answer) in enumerate(group.iterrows(), start=1):
        grading_rows.append({
            "question_id": qid,
            "setting": setting,
            "run_number": run_number,
            "question": answer["question"],
            "answer": answer["answer"],
            "retrieved_evidence": evidence_text,
            "manual_grade": "",
            "reviewer_notes": ""
        })

grading = pd.DataFrame(grading_rows)
grading.to_csv(output_file, index=False, encoding="utf-8-sig")

print("Grading sheet created:", output_file)
print("Answers to review:", len(grading))
print("Evidence passages attached:", len(retrieval))