# Chapter 9, "AI Inference at Scale"
# Section: "Hands-on: running the inference stack" > "KV-aware routing and disaggregation with Dynamo"
"""Time to first token for one long context: cold, cached, evicted."""
import argparse
import random
import time

from openai import OpenAI

WORDS = ("data model token cache layer memory network batch prefix "
         "context expert router worker system request answer value "
         "query key block page graph kernel tensor stream").split()


def document(seed, n_words):
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def ttft(client, model, prompt):
    start = time.perf_counter()
    stream = client.completions.create(model=model, prompt=prompt,
                                       max_tokens=8, temperature=0,
                                       stream=True)
    for chunk in stream:
        if chunk.choices and chunk.choices[0].text:
            return time.perf_counter() - start
    return time.perf_counter() - start


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--words", type=int, default=24_000)
    p.add_argument("--fillers", type=int, default=40)
    a = p.parse_args()
    client = OpenAI(base_url=a.base_url, api_key="none")
    doc = document(0, a.words)
    cold = ttft(client, a.model, doc + "\nQ1: summarize.")
    warm = ttft(client, a.model, doc + "\nQ2: list the keys.")
    for i in range(a.fillers):      # push the document out of HBM
        ttft(client, a.model, document(i + 1, a.words))
    evicted = ttft(client, a.model, doc + "\nQ3: count the words.")
    print(f"cold  {cold:6.2f} s   (full prefill)")
    print(f"warm  {warm:6.2f} s   (prefix still in HBM)")
    print(f"after {evicted:6.2f} s   (prefix evicted from HBM)")


if __name__ == "__main__":
    main()
