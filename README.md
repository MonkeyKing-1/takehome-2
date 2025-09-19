# ML Takehome - Chunked Reading with OpenAI Agents

This project implements multiple approaches for processing long documents and answering multiple choice questions, including an agent-based solution using the OpenAI Agents SDK.

## Features

### 1. Original Approach (`query_gpt`)
- Direct API calls to GPT-4o
- Processes entire context in one call
- Simple and straightforward

### 2. Chunked Approach (`query_gpt_chunked`)
- Splits text into paragraphs and groups them into ~800k character chunks
- Summarizes each chunk except the last one
- Accumulates summaries and passes them to subsequent chunks
- Answers the question using all accumulated information

### 3. Agent-Based Approach (`query_gpt_agent`)
- Uses OpenAI Agents SDK for more sophisticated processing
- Implements the same chunked reading logic as approach #2
- Leverages agent tools for summarization and question answering
- More modular and extensible design

## Installation

1. Install dependencies:
```bash
pip install -e .
```

2. Set up your OpenAI API key:
```bash
export OPENAI_API_KEY="your-api-key-here"
```

3. (Optional) Install the OpenAI Agents SDK for agent functionality:
```bash
pip install openai-agents
```

## Usage

### Running the Script

The script supports three different approaches:

```python
# Original approach
asyncio.run(main())

# Chunked approach
asyncio.run(main(use_chunked=True, chunk_size=800000))

# Agent-based approach (requires openai-agents)
asyncio.run(main(use_agent=True, chunk_size=800000))
```

### Testing the Agent Implementation

Run the test script to verify agent functionality:

```bash
python test_agent.py
```

## Agent Implementation Details

The agent-based approach (`query_gpt_agent`) implements the same chunked reading strategy as the regular chunked approach, but uses the OpenAI Agents SDK for more sophisticated processing:

### Agent Tools

The agent has access to a keyword search tool:

1. **`find_paragraphs_with_keywords`**: Searches for paragraphs containing specific keywords
   - Takes a list of keywords and searches through text
   - Returns formatted results with paragraph numbers
   - Supports case-sensitive and case-insensitive search
   - Helps the agent quickly identify relevant content

### Agent Instructions

The agent is configured with specific instructions to:
1. Read consecutive paragraphs until reaching ~800k characters
2. Summarize each chunk (except the last) focusing on question-relevant information
3. Accumulate summaries and pass them to the next chunk
4. Answer the multiple choice question using all accumulated information

### Fallback Behavior

If the OpenAI Agents SDK is not available, the agent functions automatically fall back to the regular chunked approach, ensuring the code remains functional.

## Configuration

- **Chunk Size**: Default 800,000 characters (configurable)
- **Model**: GPT-4o for agent approach, GPT-4.1 for direct API calls
- **Concurrency**: Limited to 4 concurrent requests using semaphore

## Error Handling

All approaches include comprehensive error handling:
- API failures are caught and logged
- Failed requests are marked as incorrect
- Agent errors fall back gracefully

## Performance Considerations

- The chunked approaches are designed for very long documents
- Agent approach may have slightly higher latency due to additional processing
- All approaches use async/await for efficient concurrent processing
- Rate limiting prevents API quota exhaustion
