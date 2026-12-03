import csv
import json
import time
from pathlib import Path
from app.classifier import classify

def main():
    examples = [
        json.loads(line)
        for line in Path("eval/examples.json").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    results_rows = []
    summary = {}

    for prompt_file in sorted(Path("prompts").glob("*.txt")):
        prompt_text = prompt_file.read_text(encoding="utf-8")
        version = prompt_file.stem
        correct = 0

        print(f"\n--- ტესტირება: {version} ---")
        for idx, ex in enumerate(examples, 1):
            try:
                res = classify(ex["text"], prompt_text)
                predicted = res.category.value
                is_correct = predicted == ex["label"]
                if is_correct:
                    correct += 1

                status = "OK" if is_correct else "FAIL"
                print(f"[{idx}/10] {status} | Expected: {ex['label']} | Got: {predicted}")
                print(f"   Reasoning: {res.reasoning}")

                results_rows.append({
                    "version": version,
                    "question": ex["text"],
                    "expected": ex["label"],
                    "predicted": predicted,
                    "is_correct": is_correct,
                    "reasoning": res.reasoning,
                })
            except Exception as e:
                print(f"[{idx}/10] ERROR: {e}")

            time.sleep(2) 

        summary[version] = f"{correct}/{len(examples)}"

    with open("eval/results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["version", "question", "expected", "predicted", "is_correct", "reasoning"]
        )
        writer.writeheader()
        writer.writerows(results_rows)

    print("\n=== საბოლოო შედეგები ===")
    for ver, score in summary.items():
        print(f"{ver}: {score}")

if __name__ == "__main__":
    main()