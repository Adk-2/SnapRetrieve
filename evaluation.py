import os
import sys

sys.path.append(os.path.abspath("src"))

from rag_pipeline import answer_question
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

test_data = [
    {
        "question": "What are attention mechanisms?",
        "expected_answer": "Attention mechanisms allow models to focus on important parts of input and assign weights."
    },
    {
        "question": "What is self-attention?",
        "expected_answer": "Self-attention allows each element in a sequence to attend to all other elements."
    },
    {
        "question": "What are transformers?",
        "expected_answer": "Transformers are neural networks that use self-attention and multi-head attention."
    },
    {
        "question": "What is generative AI?",
        "expected_answer": "Generative AI creates new content such as text, images, audio, and video."
    },
    {
        "question": "What are large language models?",
        "expected_answer": "Large language models are AI systems trained on massive text datasets to understand and generate language."
    },
]
def semantic_score(answer, expected):
    emb1 = model.encode(answer, convert_to_tensor=True)
    emb2 = model.encode(expected, convert_to_tensor=True)

    score = util.cos_sim(emb1, emb2).item()

    return score


def evaluate():
    results = []

    for item in test_data:
        question = item["question"]

        result = answer_question(question)
        answer = result["answer"]

        expected = item["expected_answer"]

        score = semantic_score(answer, expected)

        results.append(
            {
                "question": question,
                "score": score,
                "answer": answer,
            }
        )

    return results


if __name__ == "__main__":
    results = evaluate()

    for r in results:
        print("\n------------------------")
        print(f"Question: {r['question']}")
        print(f"Score: {r['score']:.2f}")
        print(f"Answer: {r['answer'][:200]}...")
