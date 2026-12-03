import json
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy
)
import config
from app import generate_answer

load_dotenv()


def run_evaluation():
    with open(config.EVAL_DATA_PATH, "r") as f:
        eval_samples = json.load(f)

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    print(f"Running RAG pipeline on {len(eval_samples)} evaluation questions...")
    for item in eval_samples:
        q = item["question"]
        ans, ctx = generate_answer(q)

        questions.append(q)
        answers.append(ans)
        contexts.append(ctx)
        ground_truths.append(item["ground_truth"])

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    })

    print("Scoring with Ragas...")
    results = evaluate(
        dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy
        ]
    )
    print("\n--- Evaluation Results ---")
    print(results)


if __name__ == "__main__":
    run_evaluation()