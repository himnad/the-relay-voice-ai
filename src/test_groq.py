import os
import time
from dotenv import load_dotenv
from groq import Groq

# Load API key from .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)
MODEL = "openai/gpt-oss-20b"


def test_groq():
    prompt = "Explain scaled dot-product attention in 3 sentences."

    start = time.perf_counter()
    first_token = None
    answer = ""
    finish_reason = None

    print("\nSending test request to Groq...\n")

    # Send a streaming request
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_completion_tokens=1024,
        reasoning_effort="low",
        stream=True,
        include_reasoning=False
    )

    # Receive the response piece by piece
    for chunk in stream:
        if chunk.choices:
            choice = chunk.choices[0]

            # Capture why generation finished
            if choice.finish_reason:
                finish_reason = choice.finish_reason

            content = choice.delta.content

            if content:
                if first_token is None:
                    first_token = time.perf_counter()

                answer += content
                print(content, end="", flush=True)

    end = time.perf_counter()

    print("\n\n----- TEST RESULTS -----")

    if answer.strip():
        print("Status: SUCCESS")
    else:
        print("Status: FAILED - Empty response")

    if first_token is not None:
        print(
            "TTFT:",
            round((first_token - start) * 1000, 2),
            "ms"
        )
    else:
        print("TTFT: Not measured")

    print(
        "Total latency:",
        round((end - start) * 1000, 2),
        "ms"
    )

    print("Finish reason:", finish_reason)
    print("Answer received:", bool(answer.strip()))


if __name__ == "__main__":
    test_groq()