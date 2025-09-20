import asyncio
from openai import AsyncOpenAI
from datasets import load_dataset
from dotenv import load_dotenv
# try:
from agents import Agent, Runner, function_tool
from agents import RunContextWrapper
from pydantic import BaseModel
from typing import List
from dataclasses import dataclass
AGENTS_AVAILABLE = True
# except ImportError:
#     AGENTS_AVAILABLE = False
#     print("Warning: OpenAI agents library not available. Agent functionality disabled.")

load_dotenv()
# Init async client (make sure OPENAI_API_KEY is set in env)
client = AsyncOpenAI()

    # Load your dataset
dataset = load_dataset("THUDM/LongBench-v2", split="train")

# Shuffle the dataset for better sampling
import random
random.seed(42)  # For reproducible results
dataset = dataset.shuffle(seed=42)
semaphore = asyncio.Semaphore(30)
async def query_gpt_limited(example):
    async with semaphore:
        return await query_gpt(example)

async def query_gpt_chunked_limited(example, chunk_size=800000):
    async with semaphore:
        return await query_gpt_chunked(example, chunk_size)

async def query_gpt_chunked(example, chunk_size=800000):
    """
    Send one dataset example to GPT-4.1 using chunked reading with summarization.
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
    @dataclass
    class AgentContext:
        """Context for the search agent containing the document text."""
        document_text: str

    class PatternSearchInput(BaseModel):
        search_patterns: List[str]
        max_results: int = 500
        case_sensitive: bool = False
        surround: int = 1000

    class ContextExpansionInput(BaseModel):
        char_indices: List[int]
        context_size: int = 10000

    @function_tool
    def search_patterns(run_context: RunContextWrapper[AgentContext], input: PatternSearchInput) -> str:
        """
        Searches for patterns in the full document and returns occurrences with character indices.
        Uses fuzzy matching and word boundaries for better results.
        
        Args:
            search_patterns: List of patterns to search for
            max_results: Maximum number of results to return (default: 500)
            case_sensitive: Whether the search should be case sensitive
            surround: Number of characters to include around matches and minimum distance between results (default: 1000)
            
        Returns:
            A formatted string with pattern occurrences and their character indices
        """
        import re
        
        # Access the full document from the agent context
        full_text = run_context.context.document_text
        if not full_text:
            return "Error: No document text available in context"
        
        results = []
        used_indices = []  # Track used character indices to avoid duplicates
        
        for pattern in input.search_patterns:
            # Create regex pattern with word boundaries for better matching
            if input.case_sensitive:
                regex_pattern = r'\b' + re.escape(pattern) + r'\b'
            else:
                regex_pattern = r'\b' + re.escape(pattern) + r'\b'
                flags = re.IGNORECASE
                regex_pattern = re.compile(regex_pattern, flags)
            
            # Find all matches
            matches = list(regex_pattern.finditer(full_text))
            
            for match in matches:
                char_index = match.start()
                
                # Check if this index is too close to any previously used index
                too_close = False
                for used_idx in used_indices:
                    if abs(char_index - used_idx) < input.surround:
                        too_close = True
                        break
                
                if too_close:
                    continue  # Skip this match if too close to a previous one
                
                # Add this index to used_indices
                used_indices.append(char_index)
                
                # Get surrounding context (configurable characters before and after for better context)
                context_start = max(0, char_index - input.surround)
                context_end = min(len(full_text), char_index + len(pattern) + input.surround)
                context_text = full_text[context_start:context_end]
                
                results.append(f"Character {char_index}: '{pattern}' found\nContext: {context_text}")
                
                if len(results) >= input.max_results:
                    break
            
            if len(results) >= input.max_results:
                break
        if results:
            return f"Found {len(results)} pattern occurrences:\n\n" + "\n\n".join(results)
        else:
            return f"No occurrences found for patterns: {', '.join(input.search_patterns)}"

    @function_tool
    def expand_context(run_context: RunContextWrapper[AgentContext], input: ContextExpansionInput) -> str:
        """
        Expands context around multiple character indices.
        
        Args:
            char_indices: List of character indices to expand around
            context_size: Number of characters to include in each direction (default: 50,000)
            
        Returns:
            The expanded context text around all specified character indices
        """
        # Access the full document from the agent context
        full_text = run_context.context.document_text
        if not full_text:
            return "Error: No document text available in context"
        
        if not input.char_indices:
            return "Error: No character indices provided"
        
        # Validate all indices
        invalid_indices = [idx for idx in input.char_indices if idx < 0 or idx >= len(full_text)]
        if invalid_indices:
            return f"Error: Invalid character indices {invalid_indices}. Valid range: 0-{len(full_text)-1}"
        
        # Sort indices to process them in order
        sorted_indices = sorted(input.char_indices)
        
        # Collect all context regions
        context_regions = []
        for i, char_index in enumerate(sorted_indices):
            # Expand context around this character position
            start_pos = max(0, char_index - input.context_size)
            end_pos = min(len(full_text), char_index + input.context_size)
            
            context_text = full_text[start_pos:end_pos]
            context_regions.append(f"Context {i+1} around character index {char_index}:\n{context_text}")
        
        # Join all contexts with separators
        return "\n\n" + "="*80 + "\n\n".join(context_regions)

    @function_tool
    def get_document_stats(run_context: RunContextWrapper[AgentContext]) -> str:
        """
        Provides basic statistics about the document to help understand its structure and content.
        
        Returns:
            A formatted string with document statistics
        """
        # Access the full document from the agent context
        full_text = run_context.context.document_text
        if not full_text:
            return "Error: No document text available in context"
        
        # Basic statistics
        char_count = len(full_text)
        word_count = len(full_text.split())
        line_count = len(full_text.split('\n'))
        paragraph_count = len([p for p in full_text.split('\n\n') if p.strip()])
        
        # Find common words (simple analysis)
        words = full_text.lower().split()
        word_freq = {}
        for word in words:
            # Clean word (remove punctuation)
            clean_word = ''.join(c for c in word if c.isalnum())
            if len(clean_word) > 3:  # Only consider words longer than 3 characters
                word_freq[clean_word] = word_freq.get(clean_word, 0) + 1
        
        # Get top 10 most frequent words
        
        # Find section headers (lines that are short and might be headers)
        lines = full_text.split('\n')
        potential_headers = [line.strip() for line in lines if len(line.strip()) < 100 and line.strip() and not line.strip().endswith('.')]
        
        stats = f"""Document Statistics:
- Total characters: {char_count:,}
- Total words: {word_count:,}
- Total lines: {line_count:,}
- Total paragraphs: {paragraph_count:,}

Potential section headers:
{chr(10).join([f"- {header}" for header in potential_headers[:10]])}

This information can help you understand the document structure."""
        
        return stats

    async def query_gpt_agent_search(example):
        """
        Advanced agent-based implementation using multi-stage search and analysis.
        This agent uses a sophisticated strategy to find and analyze relevant information.
        """
        # Create the agent context with the document text
        context = AgentContext(document_text=example['context'])
        
        # Create the advanced search agent
        agent = Agent(
            name="AdvancedSearchAgent",
            instructions="""
            You are an advanced reading agent designed to answer multiple choice questions with high accuracy.
            
            MULTI-STAGE STRATEGY:
            
            SKIP STAGE 1;
            
            STAGE 2 - PRECISE PATTERN MATCHING:
            - Use search_patterns for exact terms (around 10, let's say) from the question AND answer choices
            - IMPORTANT: Extract key terms from ALL answer choices, not just the question
            - Look for specific facts, numbers, names, and technical terms
            - Use word boundaries for precise matching
            - Search for terms that distinguish between different answer options
            
            STAGE 3 - CONTEXT EXPANSION:
            - Identify the most promising character indices from your searches (around 20, let's say)
            - Use expand_context with multiple indices to get comprehensive context
            - Focus on passages that seem most relevant to answering the question
            
            STAGE 4 - REPEAT STAGE 2 and 3 
            - repeat stages 2 and 3 up to four more times to accumulate more information. Try to choose key words you discover from previous stages to search for. 
            
            STAGE 5 - ANALYSIS AND REASONING:
            - Synthesize information from all sources
            - Look for direct evidence supporting or contradicting each answer choice
            - Consider the logical relationships between facts
            - Eliminate clearly wrong answers first
            
            EFFICIENCY GUIDELINES:
            - Start with get_document_stats to understand the document structure
            - Use search_patterns for specific facts and details
            - Repeat search and context expansion up to 5 times total (initial + up to 4 iterations)
            - Use expand_context with multiple promising indices each time
            - Look for new keywords from previous searches to guide subsequent searches
            - Be decisive once you have sufficient evidence
            
            QUALITY FOCUS:
            - Prioritize accuracy over speed
            - Look for definitive evidence rather than assumptions
            - Consider the context and implications of each fact
            - Cross-reference information from different parts of the document
            
            Provide your final answer as a single letter: A, B, C, or D.
            """,
            tools=[search_patterns, expand_context],
            model="gpt-4.1",
        )
        
        # Create the main prompt
        choices_text = f"""
A. {example['choice_A']}
B. {example['choice_B']}
C. {example['choice_C']}
D. {example['choice_D']}
        """
        
        main_prompt = f"""
Answer this multiple choice question using a systematic approach with the available search tools:

Question: {example['question']}

Answer Choices:
{choices_text}

ANALYSIS FRAMEWORK:
1. IGNORE THIS STAGE
2. PRECISE MATCHING: Use search_patterns to find specific terms, facts, and details. 
3. CONTEXT SYNTHESIS: Use expand_context to get comprehensive context around promising locations
4. ITERATIVE SEARCH: Repeat stages 2 and 3 up to four more times, using new keywords discovered from previous stages
5. EVIDENCE EVALUATION: Analyze which answer choice is best supported by the evidence

SEARCH STRATEGY:
- Use search_patterns for specific terms from BOTH question AND answer choices
- IMPORTANT: Extract keywords from all answer choices to find distinguishing evidence
- Use expand_context with multiple character indices for comprehensive analysis
- Repeat the search and context expansion process up to four more times with new keywords discovered
- Focus on finding definitive evidence rather than making assumptions

QUALITY STANDARDS:
- Look for direct evidence supporting or contradicting each answer choice
- Consider the logical relationships between facts
- Cross-reference information from different parts of the document
- Eliminate clearly wrong answers before making your final choice

Provide your final answer as a single letter: A, B, C, or D. In particular, make sure the last character of your response is A, B, C, or D.
        """
        
        try:
            response = await Runner.run(agent, main_prompt, context=context, max_turns = 30)
            
            # Extract the answer more robustly
            if response.final_output:
                output_text = response.final_output.strip()
                # print(f"Raw output: {output_text}")
                
                # Look for A, B, C, or D in the output
                # Find the last character that is A, B, C, or D
                gpt_answer = None
                for char in reversed(output_text):
                    if char in ['A', 'B', 'C', 'D']:
                        gpt_answer = char
                        break
            else:
                gpt_answer = None
            print(f"Extracted answer: {gpt_answer}")
            correct = gpt_answer == example["answer"] if gpt_answer else False
        except Exception as e:
            gpt_answer = None
            correct = False
            print(f"Search agent error for ID={example['_id']}: {e}")
        
        return {
            "_id": example["_id"],
            "groundtruth": example["answer"],
            "prediction": gpt_answer,
            "correct": correct,
        }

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
            
            Always focus on information that could help answer the given question.
            """,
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

    async def query_gpt_agent_search_limited(example):
        async with semaphore:
            return await query_gpt_agent_search(example)

    async def query_gpt_agent_limited(example, chunk_size=800000, max_summary_length=2000):
        async with semaphore:
            return await query_gpt_agent(example, chunk_size, max_summary_length)
else:
    # Fallback functions when agents library is not available
    async def query_gpt_agent_search(example):
        print("Agent functionality not available. Falling back to chunked approach.")
        return await query_gpt_chunked(example, 800000)
    
    async def query_gpt_agent(example, chunk_size=800000):
        print("Agent functionality not available. Falling back to chunked approach.")
        return await query_gpt_chunked(example, chunk_size)
    
    async def query_gpt_agent_search_limited(example):
        async with semaphore:
            return await query_gpt_agent_search(example)
    
    async def query_gpt_agent_limited(example, chunk_size=800000, max_summary_length=2000):
        async with semaphore:
            return await query_gpt_agent(example, chunk_size, max_summary_length)

async def main(use_chunked=False, chunk_size=800000, use_agent=False, use_search_agent=False, max_summary_length=2000):
    """
    Main function to run the evaluation.
    
    Args:
        use_chunked: If True, use the chunked reading approach with summarization
        chunk_size: Character limit for each chunk (default: 800,000)
        use_agent: If True, use the agent-based approach instead of direct API calls
        use_search_agent: If True, use the search-focused agent with keyword tools
        max_summary_length: Maximum length for accumulated summary (default: 2,000)
    """
    if use_agent and not AGENTS_AVAILABLE:
        print("Agent functionality not available. Falling back to chunked approach.")
        use_agent = False
        use_chunked = True
    
    total_examples = len(dataset)
    print(f"Starting evaluation with {total_examples} examples...")
    
    if use_search_agent:
        print("Using search-focused agent with keyword search and context expansion")
        tasks = [query_gpt_agent_search_limited(ex) for ex in dataset]
    elif use_agent:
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
    # asyncio.run(main(use_agent=True, chunk_size=800000, max_summary_length=200000))
    
    # Run with search-focused agent
    asyncio.run(main(use_search_agent=True))