"""Run 15 questions (10 answerable, 5 unanswerable) against the Apache 2.0 license.

Usage:  .\\venv\\Scripts\\python eval.py license.pdf
"""
import csv
import os
import sys

from rag import answer_question, build_index

# (question, expected answer). None means the document does not answer it.
QUESTIONS = [
    ("Does this license grant patent rights?", "Yes, each contributor grants a patent license"),
    ("Is the copyright license royalty-free?", "Yes"),
    ("What happens to your patent license if you start patent litigation over the Work?", "It terminates"),
    ("What must you do with files that you modify?", "Add prominent notices that you changed them"),
    ("Must you give recipients of the Work a copy of the License?", "Yes"),
    ("Does the license give permission to use the licensor's trademarks?", "No, except customary use to describe origin"),
    ("Is the Work provided with a warranty?", "No, it is provided AS IS"),
    ("What must you do if the Work includes a NOTICE file?", "Include its attribution notices in derivative works"),
    ("What percentage of ownership counts as control of a Legal Entity?", "Fifty percent or more of outstanding shares"),
    ("Under what terms is a submitted Contribution licensed by default?", "The terms of this License"),
    ("What is the CEO's salary?", None),
    ("How many days of paid leave do new hires get?", None),
    ("How much does commercial support cost?", None),
    ("Which country's law governs this license?", None),
    ("How many days do you have to fix a violation of the license?", None),
]


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python eval.py license.pdf")
    with open(sys.argv[1], "rb") as pdf:
        index = build_index(pdf.read())
    key = os.environ.get("GROQ_API_KEY") or input("Paste your Groq API key: ").strip()

    rows = []
    for number, (question, expected) in enumerate(QUESTIONS, start=1):
        print(f"\n{number}. {question}", flush=True)
        try:
            result = answer_question(index, question, key)
        except Exception as error:
            sys.exit(f"Request failed: {error}\nWait a minute and run again.")
        page = result["source"]["page"] if result["found"] else ""
        print(f"   Expected: {expected or 'Not found in document'}")
        print(f"   Got:      {result['answer']}" + (f"  (page {page})" if page else ""))
        rows.append({
            "no": number,
            "question": question,
            "type": "answerable" if expected else "unanswerable",
            "expected": expected or "Not found in document",
            "answer": result["answer"],
            "page": page,
            "quote": result["source"]["quote"] if result["found"] else "",
            "found": result["found"],
        })

    print("\nCheck the answerable questions (1-10) that got an answer.")
    typed = input("Numbers of WRONG answers, separated by commas (Enter if none): ")
    wrong = {int(n) for n in typed.replace(",", " ").split() if n.isdigit()}

    for row in rows:
        if row["type"] == "unanswerable":
            row["verdict"] = "hallucinated" if row["found"] else "correctly declined"
        elif not row["found"]:
            row["verdict"] = "wrongly declined"
        else:
            row["verdict"] = "hallucinated" if row["no"] in wrong else "correct"

    count = lambda verdict: sum(r["verdict"] == verdict for r in rows)
    summary = (
        f"Correct answers: {count('correct')} of 10\n"
        f"Wrongly declined: {count('wrongly declined')} of 10\n"
        f"Out-of-scope correctly declined: {count('correctly declined')} of 5\n"
        f"Hallucination rate: {count('hallucinated')}/15 = {count('hallucinated') / 15:.1%}\n"
    )
    print("\n" + summary)

    with open("eval_results.csv", "w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open("eval_summary.txt", "w", encoding="utf-8") as out:
        out.write(summary)
    print("Saved eval_results.csv and eval_summary.txt")


if __name__ == "__main__":
    main()
