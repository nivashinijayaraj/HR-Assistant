"""
EVALUATION - is the RAG chatbot giving correct answers?
=======================================================
We ask questions where we ALREADY KNOW the right answer, and check two things:

  1. RETRIEVAL : did search find the right document?          (expected source in retrieved chunks)
  2. ANSWER    : does the answer contain the correct fact?    (expected keyword in the answer)

Questions the documents can't answer should get "I don't know" (REFUSAL check).

Run:  python evaluate.py      (results are also saved to eval_results.csv)
"""
import csv

import rag

# ---------------- Test set: question, expected keywords, expected source file ----------------
# A test passes if ANY of the keywords appears in the answer.
TEST_SET = [
    ("How many casual leaves do I get in a year?",       ["8"],              "leave_policy.md"),
    ("How many sick leaves do I get?",                   ["8"],              "leave_policy.md"),
    ("How much earned leave can I carry forward?",       ["30"],             "leave_policy.md"),
    ("What is the notice period after confirmation?",    ["60"],             "onboarding_and_exit_policy.md"),
    ("When is the full and final settlement done?",      ["45"],             "onboarding_and_exit_policy.md"),
    ("How many days per week can I work from home?",     ["2", "two"],       "work_from_home_policy.md"),
    ("What happens on the 4th late arrival in a month?", ["half"],           "attendance_and_working_hours.md"),
    ("What is the night shift allowance?",               ["200"],            "attendance_and_working_hours.md"),
    ("How much is the employee referral bonus?",         ["15000"],          "benefits_and_insurance.md"),
    ("How much internet reimbursement can I claim?",     ["1000"],           "expense_reimbursement_policy.md"),
    ("Where do I report sexual harassment?",             ["ic@"],            "code_of_conduct.md"),

    # Harder: paraphrased questions (different words from the documents)
    ("Can I take 3 days off sick without a doctor's note?", ["2", "certificate"], "leave_policy.md"),
    ("If I quit after confirmation, how long must I stay?", ["60"],             "onboarding_and_exit_policy.md"),

    # From the uploaded documents
    ("When is Pongal holiday?",                          ["14 January"],     "holiday_calendar_2026.txt"),
    ("What is the daily allowance on outstation travel?", ["750"],           "travel_policy.pdf"),
    ("How long is new joiner training?",                 ["4"],              "training_and_learning_policy.txt"),
]

# Questions NOT covered by the documents -> the bot should refuse
UNANSWERABLE = [
    "What is the average salary here?",
    "Who is the CEO of the company?",
    "Is there a gym in the office?",
]
REFUSAL_WORDS = ["don't know", "do not know", "not mentioned", "not available", "contact hr"]


def normalize(text):
    """Lower-case, remove commas and markdown bold, and turn special spaces into normal ones,
    so '15,000' matches '15000' and '**14 January**' matches '14 January'."""
    text = text.lower().replace(",", "").replace("*", "")
    for special_space in ("\u00a0", "\u202f", "\u2009", "\u2007"):
        text = text.replace(special_space, " ")
    return text


def main():
    print("Indexed", rag.build_index(), "chunks\n")
    rows = []
    retrieval_ok = answer_ok = refusal_ok = 0

    # ---- Answerable questions ----
    for question, keywords, expected_source in TEST_SET:
        answer, chunks = rag.ask(question)
        sources = [c["source"] for c in chunks]

        found_source = expected_source in sources                                   # check 1
        correct_answer = any(normalize(k) in normalize(answer) for k in keywords)    # check 2
        retrieval_ok += found_source
        answer_ok += correct_answer

        print(f"{'PASS' if correct_answer else 'FAIL'} | retrieval {'OK  ' if found_source else 'MISS'} | {question}")
        if not correct_answer:
            print(f"       expected {keywords}, got: {answer[:120]}")
        rows.append([question, "answerable", found_source, correct_answer, answer.replace("\n", " ")])

    # ---- Unanswerable questions ----
    print()
    for question in UNANSWERABLE:
        answer, _ = rag.ask(question)
        refused = any(w in answer.lower() for w in REFUSAL_WORDS)
        refusal_ok += refused
        print(f"{'PASS' if refused else 'FAIL'} | should refuse | {question}")
        if not refused:
            print(f"       got: {answer[:120]}")
        rows.append([question, "unanswerable", "", refused, answer.replace("\n", " ")])

    # ---- Summary ----
    n, m = len(TEST_SET), len(UNANSWERABLE)
    print("\n================ SUMMARY ================")
    print(f"Retrieval accuracy : {retrieval_ok}/{n}  ({retrieval_ok / n:.0%})")
    print(f"Answer accuracy    : {answer_ok}/{n}  ({answer_ok / n:.0%})")
    print(f"Refusal accuracy   : {refusal_ok}/{m}  ({refusal_ok / m:.0%})")

    with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "type", "right_source_found", "passed", "answer"])
        writer.writerows(rows)
    print("\nDetailed results saved to eval_results.csv")


if __name__ == "__main__":
    main()
