
import csv
import os
import time
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

from dotenv import load_dotenv
from groq import Groq


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
EXPERIMENT_DIR = BASE_DIR / "experiments"

RETRIEVAL_FILE = EXPERIMENT_DIR / "retrieval_results.csv"
ANSWER_FILE = EXPERIMENT_DIR / "generated_answers.csv"
RESULTS_FILE = BASE_DIR / "results.csv"

MODEL = "openai/gpt-oss-20b"
MAX_COMPLETION_TOKENS = 1024

QUESTION_IDS = [
    "Q9", "Q10", "Q11", "Q12", "Q13", "Q14", "Q15"
]

SETTINGS = [
    "A_baseline",
    "B_small_chunks",
    "C_reranked"
]

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)


# --------------------------------------------------
# LOAD RETRIEVAL RESULTS
# --------------------------------------------------

def load_retrieval_results():

    grouped = defaultdict(list)

    with open(
        RETRIEVAL_FILE,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            key = (
                row["setting"],
                row["question_id"]
            )

            grouped[key].append(row)

    return grouped


# --------------------------------------------------
# BUILD GROUNDED PROMPT
# --------------------------------------------------

def build_prompt(question, passages):

    context = ""

    for passage in passages:

        context += (
            "\n\nSOURCE: "
            + passage["source"]
            + ", Page: "
            + str(passage["page"])
            + "\nPASSAGE:\n"
            + passage["retrieved_text"]
        )

    prompt = f"""
You are a research assistant answering questions using
only the supplied research paper passages.

QUESTION:
{question}

RETRIEVED EVIDENCE:
{context}

INSTRUCTIONS:
1. Answer using only the supplied evidence.
2. Do not invent facts or citations.
3. Cite every important claim using the paper filename
   and page number, for example [attention_is_all_you_need_v7.pdf, p. 4].
4. If the evidence does not sufficiently answer the question,
   clearly state that the provided passages are insufficient.
5. Do not use outside knowledge.
6. Keep the answer concise and technically accurate.

ANSWER:
"""

    return prompt


# --------------------------------------------------
# GENERATE ANSWER WITH GROQ
# --------------------------------------------------

def generate_answer(question, passages):

    prompt = build_prompt(question, passages)

    start_time = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    first_token_time = None
    answer = ""
    finish_reason = None
    status = "error"

    try:

        stream = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            reasoning_effort="low",
            stream=True,
            include_reasoning=False
        )

        for chunk in stream:

            if chunk.choices:

                choice = chunk.choices[0]

                if choice.finish_reason:
                    finish_reason = choice.finish_reason

                content = choice.delta.content

                if content:

                    if first_token_time is None:
                        first_token_time = time.perf_counter()

                    answer += content

        if answer.strip() and finish_reason == "stop":
            status = "ok"
        else:
            status = "error"

    except Exception as error:

        print("Groq request failed:", str(error))
        status = "error"

    end = time.perf_counter()

    total_ms = round(
        (end - start) * 1000,
        2
    )

    if first_token_time is not None:

        first_token_ms = round(
            (first_token_time - start) * 1000,
            2
        )

    else:
        first_token_ms = "not measured"

    return {
        "start_time": start_time,
        "answer": answer.strip(),
        "status": status,
        "first_token_ms": first_token_ms,
        "total_ms": total_ms,
        "finish_reason": finish_reason,
        "tokens_in": "not measured",
        "tokens_out": "not measured"
    }


# --------------------------------------------------
# SAVE GENERATED ANSWERS
# --------------------------------------------------

def save_answers(rows):

    fields = [
        "question_id",
        "question",
        "setting",
        "status",
        "first_token_ms",
        "total_ms",
        "finish_reason",
        "tokens_in",
        "tokens_out",
        "answer",
        "answer_grade"
    ]

    file_exists = (
        ANSWER_FILE.exists()
        and ANSWER_FILE.stat().st_size > 0
    )

    with open(
        ANSWER_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(
            {
                key: row.get(key, "")
                for key in fields
            }
            for row in rows
        )

    print("Generated answer saved.")


# --------------------------------------------------
# APPEND TO REQUIRED RAW RESULTS CSV
# --------------------------------------------------

def append_raw_results(rows):

    fields = [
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

    # Find request IDs already present.
    existing_ids = set()

    if RESULTS_FILE.exists() and RESULTS_FILE.stat().st_size > 0:

        with open(
            RESULTS_FILE,
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for existing in reader:
                existing_ids.add(existing.get("request_id", ""))

    raw_rows = []

    for row in rows:

        request_id = (
            row["setting"]
            + "-"
            + row["question_id"]
        )

        if request_id in existing_ids:
            continue

        raw_rows.append({
            "request_id": request_id,
            "scenario": "retrieval",
            "source": "real",
            "start_time": row.get("start_time", "not measured"),
            "first_token_ms": row["first_token_ms"],
            "total_ms": row["total_ms"],
            "status": row["status"],
            "retries": 0,
            "tokens_in": row["tokens_in"],
            "tokens_out": row["tokens_out"],
            "retrieval_setting": row["setting"],
            "answer_grade": row["answer_grade"]
        })

        existing_ids.add(request_id)

    if not raw_rows:
        print("\nNo new records to append to results.csv.")
        return

    file_exists = (
        RESULTS_FILE.exists()
        and RESULTS_FILE.stat().st_size > 0
    )

    with open(
        RESULTS_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(raw_rows)

    print(
        "\nAppended",
        len(raw_rows),
        "new records to results.csv"
    )


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    grouped = load_retrieval_results()

    all_answers = []

    # Load answers already saved for Q9-Q15.
    completed_keys = set()

    if ANSWER_FILE.exists() and ANSWER_FILE.stat().st_size > 0:

        with open(
            ANSWER_FILE,
            "r",
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                key = (
                    row.get("setting", ""),
                    row.get("question_id", "")
                )

                if key[1] in QUESTION_IDS and key[0] in SETTINGS:
                    completed_keys.add(key)

    print("Already saved answers:", len(completed_keys))

    # Generate only missing answers.
    for setting in SETTINGS:

        print("\n" + "=" * 60)
        print("RETRIEVAL SETTING:", setting)
        print("=" * 60)

        for question_id in QUESTION_IDS:

            key = (setting, question_id)

            if key in completed_keys:

                print("Skipping already saved answer:", key)
                continue

            passages = grouped.get(key, [])

            if not passages:

                print("Missing retrieval results:", key)
                continue

            passages.sort(
                key=lambda row: int(row["rank"])
            )

            question = passages[0]["question"]

            print("\nQuestion:", question_id)
            print(question)

            result = generate_answer(
                question,
                passages
            )

            print("\nStatus:", result["status"])
            print("TTFT:", result["first_token_ms"], "ms")
            print("Total:", result["total_ms"], "ms")
            print("Finish reason:", result["finish_reason"])

            print("\nGENERATED ANSWER:")
            print(result["answer"])

            answer_row = {
                "question_id": question_id,
                "question": question,
                "setting": setting,
                "start_time": result["start_time"],
                "status": result["status"],
                "first_token_ms": result["first_token_ms"],
                "total_ms": result["total_ms"],
                "finish_reason": result["finish_reason"],
                "tokens_in": result["tokens_in"],
                "tokens_out": result["tokens_out"],
                "answer": result["answer"],
                "answer_grade": "not measured"
            }

            all_answers.append(answer_row)

            # Save immediately after each API request.
            save_answers([answer_row])

            completed_keys.add(key)

    # Append only missing raw result records.
    append_raw_results(all_answers)

    print("\n" + "=" * 60)
    print("ANSWER GENERATION EXPERIMENT COMPLETED")
    print("=" * 60)

    print("Expected answers:", 21)
    print("Newly generated records:", len(all_answers))

    print(
        "Successful:",
        sum(row["status"] == "ok" for row in all_answers)
    )

    print(
        "Failed:",
        sum(row["status"] != "ok" for row in all_answers)
    )


if __name__ == "__main__":
    main()
