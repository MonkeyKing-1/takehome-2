import asyncio
from openai import AsyncOpenAI
from datasets import load_dataset
from dotenv import load_dotenv
try:
    from agents import Agent, Runner, function_tool
    from pydantic import BaseModel
    from typing import List
    AGENTS_AVAILABLE = True
except ImportError:
    AGENTS_AVAILABLE = False
    print("Warning: OpenAI agents library not available. Agent functionality disabled.")

load_dotenv()
# Init async client (make sure OPENAI_API_KEY is set in env)
client = AsyncOpenAI()

# Load your dataset
dataset = load_dataset("THUDM/LongBench-v2", split="train")
semaphore = asyncio.Semaphore(10)
async def query_gpt_limited(example):
    async with semaphore:
        return await query_gpt(example)

async def query_gpt_chunked_limited(example, chunk_size=800000):
    async with semaphore:
        return await query_gpt_chunked(example, chunk_size)

async def query_gpt_chunked(example, chunk_size=800000):
    """
    Send one dataset example to GPT-4o using chunked reading with summarization.
    Split context into paragraphs, process in chunks of ~800k characters,
    summarize each chunk except the last, and pass summaries forward.
    """
    # Split context into paragraphs
    paragraphs = example['context'].split('\n')
    paragraphs = [p.strip() for p in paragraphs if p.strip()]  # Remove empty paragraphs
    
    # Group paragraphs into chunks
    chunks = []
    current_chunk = []
    current_length = 0
    
    for paragraph in paragraphs:
        paragraph_length = len(paragraph)
        
        # If adding this paragraph would exceed chunk size, start a new chunk
        if current_length + paragraph_length > chunk_size and current_chunk:
            chunks.append('\n'.join(current_chunk))
            current_chunk = [paragraph]
            current_length = paragraph_length
        else:
            current_chunk.append(paragraph)
            current_length += paragraph_length
    
    # Add the last chunk if it has content
    if current_chunk:
        chunks.append('\n'.join(current_chunk))
    
    # Process chunks with summarization
    accumulated_summary = ""
    
    for i, chunk in enumerate(chunks):
        is_last_chunk = (i == len(chunks) - 1)
        
        if is_last_chunk:
            # For the last chunk, ask the final question
            prompt = f"""
You are answering a multiple choice question.

Previous Summary:
{accumulated_summary}

Current Context:
{chunk}

Question:
{example['question']}

Choices:
A. {example['choice_A']}
B. {example['choice_B']}
C. {example['choice_C']}
D. {example['choice_D']}

Answer with only one letter: A, B, C, or D.
            """
        else:
            # For non-last chunks, ask for summarization
            prompt = f"""
You are reading a long document and need to summarize information relevant to answering a question.

Previous Summary:
{accumulated_summary}

Current Context:
{chunk}

Question:
{example['question']}

Please summarize the key information from the current context that would be relevant for answering the question. Focus on facts, details, and information that could help determine the correct answer. Keep your summary concise but comprehensive.

Summary:
            """
        
        try:
            resp = await client.chat.completions.create(
                model="gpt-4.1",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000 if not is_last_chunk else 5,
                temperature=0,
            )
            
            if is_last_chunk:
                gpt_answer = resp.choices[0].message.content.strip()[0]  # first letter
                correct = gpt_answer == example["answer"]
            else:
                # Accumulate the summary for the next iteration
                chunk_summary = resp.choices[0].message.content.strip()
                if accumulated_summary:
                    accumulated_summary = f"{accumulated_summary}\n\n{chunk_summary}"
                else:
                    accumulated_summary = chunk_summary
                    
        except Exception as e:
            # If API call fails, mark as incorrect
            gpt_answer = None
            correct = False
            print(f"Error for ID={example['_id']} at chunk {i+1}: {e}")
            break
    
    return {
        "_id": example["_id"],
        "groundtruth": example["answer"],
        "prediction": gpt_answer,
        "correct": correct,
    }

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

# Agent-based implementation (only if agents library is available)
if AGENTS_AVAILABLE:
    class KeywordSearchInput(BaseModel):
        text: str
        keywords: List[str]
        case_sensitive: bool = False

    @function_tool
    def find_paragraphs_with_keywords(input: KeywordSearchInput) -> str:
        """
        Finds all paragraphs that contain any of the specified keywords.
        
        Args:
            text: The full text to search through
            keywords: List of keywords to search for
            case_sensitive: Whether the search should be case sensitive
            
        Returns:
            A formatted string containing all paragraphs that match the keywords
        """
        paragraphs = [p.strip() for p in input.text.split('\n') if p.strip()]
        matching_paragraphs = []
        
        search_text = input.text if input.case_sensitive else input.text.lower()
        search_keywords = input.keywords if input.case_sensitive else [kw.lower() for kw in input.keywords]
        
        for i, paragraph in enumerate(paragraphs):
            paragraph_to_search = paragraph if input.case_sensitive else paragraph.lower()
            
            # Check if any keyword is found in this paragraph
            if any(keyword in paragraph_to_search for keyword in search_keywords):
                matching_paragraphs.append(f"Paragraph {i+1}: {paragraph}")
        
        if matching_paragraphs:
            return f"Found {len(matching_paragraphs)} paragraphs containing keywords:\n\n" + "\n\n".join(matching_paragraphs)
        else:
            return f"No paragraphs found containing any of the keywords: {', '.join(input.keywords)}"


    async def query_gpt_agent(example, chunk_size=800000, max_summary_length=2000):
        """
        Agent-based implementation of chunked reading with summarization.
        Uses OpenAI Agents SDK to process text in chunks and answer questions.
        
        Args:
            example: Dataset example with context, question, and choices
            chunk_size: Character limit for each chunk (default: 800,000)
            max_summary_length: Maximum length for accumulated summary (default: 2,000)
        """
        # Create the agent with keyword search tool
        agent = Agent(
            name="ChunkedReadingAgent",
            instructions="""
            You are a reading agent that processes long documents in chunks. Your task is to:
            1. Read consecutive paragraphs until reaching about 800k characters
            2. For each chunk except the last, summarize information relevant to the question
            3. Accumulate summaries and pass them to the next chunk
            4. For the final chunk, answer the multiple choice question using all accumulated information
            
            You have access to a keyword search tool that can help you find relevant paragraphs quickly.
            Use the find_paragraphs_with_keywords tool to search for paragraphs containing specific keywords
            related to the question or answer choices. This can help you focus on the most relevant content.
            
            Always focus on information that could help answer the given question.
            """,
            tools=[find_paragraphs_with_keywords],
            model="gpt-4.1"
        )
        
        # Split context into paragraphs
        paragraphs = example['context'].split('\n')
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        # Group paragraphs into chunks
        chunks = []
        current_chunk = []
        current_length = 0
        
        for paragraph in paragraphs:
            paragraph_length = len(paragraph)
            
            if current_length + paragraph_length > chunk_size and current_chunk:
                chunks.append('\n'.join(current_chunk))
                current_chunk = [paragraph]
                current_length = paragraph_length
            else:
                current_chunk.append(paragraph)
                current_length += paragraph_length
        
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
        # Process chunks with agent
        accumulated_summary = ""
        
        try:
            for i, chunk in enumerate(chunks):
                is_last_chunk = (i == len(chunks) - 1)
                
                if is_last_chunk:
                    # Final chunk - ask the agent to answer the question
                    choices_text = f"""
    A. {example['choice_A']}
    B. {example['choice_B']}
    C. {example['choice_C']}
    D. {example['choice_D']}
                    """
                    
                    final_prompt = f"""
Based on all the accumulated summaries and the final chunk, answer this multiple choice question:

Previous Summaries:
{accumulated_summary}

Final Context:
{chunk}

Question:
{example['question']}

Choices:
{choices_text}

You can use the find_paragraphs_with_keywords tool to search for specific terms related to the question or answer choices within the final context if needed.

Answer with only one letter: A, B, C, or D.
                    """
                    
                    response = await Runner.run(agent, final_prompt)
                    gpt_answer = response.final_output.strip()[0] if response.final_output else None
                    correct = gpt_answer == example["answer"] if gpt_answer else False
                    
                else:
                    # Non-final chunk - ask agent to summarize
                    choices_text = f"""
A. {example['choice_A']}
B. {example['choice_B']}
C. {example['choice_C']}
D. {example['choice_D']}
                    """
                    
                    summary_prompt = f"""
Summarize the following text chunk, focusing on information relevant to this question: "{example['question']}"

Answer Choices:
{choices_text}

Previous Summary:
{accumulated_summary}

Current Chunk:
{chunk}

You can use the find_paragraphs_with_keywords tool to search for specific terms related to the question or answer choices within this chunk. This can help you quickly identify the most relevant paragraphs.

Provide a concise summary of key information that could help determine which answer choice is correct. Focus on facts, details, and evidence that relate to the specific answer options provided.
                    """
                    
                    response = await Runner.run(agent, summary_prompt)
                    chunk_summary = response.final_output.strip() if response.final_output else ""
                    
                    if accumulated_summary:
                        accumulated_summary = f"{accumulated_summary}\n\n{chunk_summary}"
                    else:
                        accumulated_summary = chunk_summary
                    
                    # Limit summary length to prevent it from growing too large
                    if len(accumulated_summary) > max_summary_length:
                        # Truncate to max length, keeping the most recent part
                        accumulated_summary = accumulated_summary[-max_summary_length:]
                        # Try to find a good break point (end of sentence)
                        last_period = accumulated_summary.find('.')
                        if last_period > max_summary_length * 0.8:  # If we can find a period in the last 20%
                            accumulated_summary = accumulated_summary[last_period + 1:].strip()
        
        except Exception as e:
            gpt_answer = None
            correct = False
            print(f"Agent error for ID={example['_id']}: {e}")
        
        return {
            "_id": example["_id"],
            "groundtruth": example["answer"],
            "prediction": gpt_answer,
            "correct": correct,
        }

    async def query_gpt_agent_limited(example, chunk_size=800000, max_summary_length=2000):
        async with semaphore:
            return await query_gpt_agent(example, chunk_size, max_summary_length)
else:
    # Fallback functions when agents library is not available
    async def query_gpt_agent(example, chunk_size=800000):
        print("Agent functionality not available. Falling back to chunked approach.")
        return await query_gpt_chunked(example, chunk_size)
    
    async def query_gpt_agent_limited(example, chunk_size=800000, max_summary_length=2000):
        async with semaphore:
            return await query_gpt_agent(example, chunk_size, max_summary_length)

async def main(use_chunked=False, chunk_size=800000, use_agent=False, max_summary_length=2000):
    """
    Main function to run the evaluation.
    
    Args:
        use_chunked: If True, use the chunked reading approach with summarization
        chunk_size: Character limit for each chunk (default: 800,000)
        use_agent: If True, use the agent-based approach instead of direct API calls
        max_summary_length: Maximum length for accumulated summary (default: 2,000)
    """
    if use_agent and not AGENTS_AVAILABLE:
        print("Agent functionality not available. Falling back to chunked approach.")
        use_agent = False
        use_chunked = True
    
    total_examples = len(dataset)
    print(f"Starting evaluation with {total_examples} examples...")
    
    if use_agent:
        print(f"Using agent-based chunked approach with chunk size: {chunk_size:,} characters")
        print(f"Maximum summary length: {max_summary_length:,} characters")
        tasks = [query_gpt_agent_limited(ex, chunk_size, max_summary_length) for ex in dataset]
    elif use_chunked:
        print(f"Using chunked approach with chunk size: {chunk_size:,} characters")
        tasks = [query_gpt_chunked_limited(ex, chunk_size) for ex in dataset]
    else:
        print("Using original approach")
        tasks = [query_gpt_limited(ex) for ex in dataset]
    
    # Track progress
    completed = 0
    correct = 0
    results = []
    
    print(f"\nProgress: 0/{total_examples} (0.0%) - Correct: 0 - Accuracy: 0.0%")
    
    # Process tasks and track progress
    for i, task in enumerate(asyncio.as_completed(tasks)):
        result = await task
        results.append(result)
        completed += 1
        
        if result["correct"]:
            correct += 1
        
        # Update progress every 10 completions or at the end
        if completed % 10 == 0 or completed == total_examples:
            accuracy = correct / completed if completed > 0 else 0.0
            print(f"\rProgress: {completed}/{total_examples} ({completed/total_examples*100:.1f}%) - Correct: {correct} - Accuracy: {accuracy:.1%}", end="", flush=True)
    
    print()  # New line after progress updates
    
    # Final results
    final_accuracy = correct / total_examples if total_examples > 0 else 0.0
    print(f"\n🎯 Final Results:")
    print(f"   Accuracy: {final_accuracy:.2%} ({correct}/{total_examples})")
    print(f"   Correct: {correct}")
    print(f"   Incorrect: {total_examples - correct}")


if __name__ == "__main__":
    # Run with original approach
    # asyncio.run(main())
    
    # Run with chunked approach
    # asyncio.run(main(use_chunked=True, chunk_size=800000))
    
    # Run with agent-based approach
    asyncio.run(main(use_agent=True, chunk_size=800000, max_summary_length=200000))