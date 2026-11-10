import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

answers = pd.read_csv(BASE / "experiments" / "generated_answers.csv")
retrieval = pd.read_csv(BASE / "experiments" / "retrieval_results.csv")

# Convert measurement columns to numeric.
numeric_cols = ["tokens_out", "first_token_ms", "total_ms"]

for col in numeric_cols:
    answers[col] = pd.to_numeric(answers[col], errors="coerce")

retrieval_unique = retrieval.drop_duplicates(
    ["question_id", "setting"]
)

rows = []

for setting, group in answers.groupby("setting"):
    total = len(group)
    grades = group["answer_grade"].value_counts()

    rg = retrieval_unique[retrieval_unique["setting"] == setting]

    rows.append({
        "setting": setting,
        "questions": group["question_id"].nunique(),
        "answer_runs": total,
        "correct_cited_pct": round(
            grades.get("correct", 0) / total * 100, 2
        ),
        "wrong_pct": round(
            grades.get("wrong", 0) / total * 100, 2
        ),
        "correct_refusal_pct": round(
            grades.get("refused_correctly", 0) / total * 100, 2
        ),
        "tokens_per_answer": (
            round(group["tokens_out"].mean(), 2)
            if group["tokens_out"].notna().any()
            else "not measured"
        ),
        "TTFT_p50_ms": round(group["first_token_ms"].median(), 2),
        "TTFT_p95_ms": round(group["first_token_ms"].quantile(0.95), 2),
        "total_p50_ms": round(group["total_ms"].median(), 2),
        "total_p95_ms": round(group["total_ms"].quantile(0.95), 2),
        "retrieval_mean_ms": round(rg["retrieval_ms"].mean(), 2),
        "reranking_mean_ms": round(rg["reranking_ms"].mean(), 2),
    })

result = pd.DataFrame(rows)

output = BASE / "experiments" / "final_retrieval_table.csv"
result.to_csv(output, index=False)

print("\n========== FINAL RETRIEVAL COMPARISON ==========")
print(result.to_string(index=False))
print("\nSaved:", output)