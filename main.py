import asyncio
from openai import AsyncOpenAI
from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()
# Init async client (make sure OPENAI_API_KEY is set in env)
client = AsyncOpenAI()

# Load your dataset
dataset = load_dataset("THUDM/LongBench-v2", split="train")
semaphore = asyncio.Semaphore(4)
async def query_gpt_limited(example):
    async with semaphore:
        return await query_gpt(example)

async def query_gpt(example):
    """
    Send one dataset example to GPT-4o and return model's choice + comparison.
    If the API call fails, mark correct as False and prediction as None.
    """
    prompt = f"""
You are answering a multiple choice question.

Context:
{example['context']}

Question:
{example['question']}

Choices:
A. {example['choice_A']}
B. {example['choice_B']}
C. {example['choice_C']}
D. {example['choice_D']}

Answer with only one letter: A, B, C, or D.
    """
    try:
        resp = await client.chat.completions.create(
            model="gpt-4.1",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5,
            temperature=0,
        )
        gpt_answer = resp.choices[0].message.content.strip()[0]  # first letter
        correct = gpt_answer == example["answer"]
    except Exception as e:
        # If API call fails, mark as incorrect
        gpt_answer = None
        correct = False
        print(f"Error for ID={example['_id']}: {e}")

    return {
        "_id": example["_id"],
        "groundtruth": example["answer"],
        "prediction": gpt_answer,
        "correct": correct,
    }
async def main():
    tasks = [query_gpt_limited(ex) for ex in dataset]
    results = await asyncio.gather(*tasks)

    # Print comparison
    correct = sum(r["correct"] for r in results)
    total = len(results)
    acc = correct / total if total > 0 else 0.0

    print(f"Accuracy: {acc:.2%} ({correct}/{total})")


if __name__ == "__main__":
    asyncio.run(main())