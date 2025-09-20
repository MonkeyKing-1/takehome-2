# ML Takehome - Advanced Document Processing with OpenAI Agents

This project implements multiple sophisticated approaches for processing long documents and answering multiple choice questions, featuring advanced agent-based solutions using the OpenAI Agents SDK.

## Features

### 1. Original Approach (`query_gpt`)
- Direct API calls to GPT-4o
- Processes entire context in one call
- Simple and straightforward baseline

### 2. Chunked Approach (`query_gpt_chunked`)
- Splits text into paragraphs and groups them into ~800k character chunks
- Summarizes each chunk except the last one
- Accumulates summaries and passes them to subsequent chunks
- Answers the question using all accumulated information
- Includes answer choices in summarization prompts for better relevance

### 3. Agent-Based Chunked Approach (`query_gpt_agent`)
- Uses OpenAI Agents SDK for sophisticated chunked processing
- Implements the same chunked reading logic as approach #2
- More modular and extensible design
- Enhanced summarization with answer choice context

### 4. Advanced Search-Focused Agent (`query_gpt_agent_search`)
- **Multi-stage iterative search strategy**
- **Character-based pattern matching with word boundaries**
- **Configurable context windows and duplicate prevention**
- **Answer choice keyword extraction**
- **Comprehensive context expansion**
- **Robust answer extraction with fallback logic**

## Installation

1. Install dependencies using `uv`:
```bash
uv sync
```

2. Set up your OpenAI API key by creating a `.env` file:
```bash
echo "OPENAI_API_KEY=your-api-key-here" > .env
```

3. Run the script:
```bash
uv run python main.py
```

**Note**: The OpenAI Agents SDK is already included in the dependencies and will be installed automatically with `uv sync`.

## Usage

### Running the Script

The script supports multiple approaches with increasing sophistication:

```bash
# Advanced search-focused agent
uv run main.py
```

Change the main function to try the other functions.

### Performance Comparison

Based on testing, the approaches rank by accuracy:
1. **Advanced Search Agent** (`use_search_agent=True`) - Highest accuracy ~50.3%
2. **Original Approach** - Good baseline, limited by context length ~46%
3. **Chunked Approaches** - Good for very long documents ~47%

## Advanced Agent Implementation Details

### Search-Focused Agent (`query_gpt_agent_search`)

The most sophisticated approach uses a **multi-stage iterative search strategy** designed for high accuracy on complex multiple choice questions.

#### Multi-Stage Strategy:
1. **SKIP DOCUMENT OVERVIEW**: Streamlined approach focusing on direct search
2. **PRECISE PATTERN MATCHING**: Extract ~10 rare, insightful terms from question and answer choices
3. **CONTEXT EXPANSION**: Expand context around ~20 most promising character indices
4. **ITERATIVE SEARCH**: Repeat stages 2-3 up to 4 more times with discovered keywords
5. **ANALYSIS & REASONING**: Synthesize evidence and make final decision

#### Advanced Agent Tools:

1. **`search_patterns`**: Character-based pattern matching with advanced features
   - **Word boundary matching**: Uses regex `\b` for precise term matching
   - **Duplicate prevention**: Skips matches within configurable distance (default: 1000 chars)
   - **Configurable context**: Adjustable surround window (default: 1000 chars)
   - **Answer choice focus**: Encourages searching terms from all answer options
   - **Character indexing**: More precise than word-based indexing
   - **Case sensitivity**: Configurable case-sensitive/insensitive search

2. **`expand_context`**: Multi-index context expansion
   - **Multiple indices**: Can expand context around multiple character positions simultaneously
   - **Large context windows**: Default 10,000 characters each direction
   - **Organized output**: Clear separators between different context regions
   - **Efficient processing**: Single call for multiple locations

#### Key Improvements Over Previous Versions:

- **Removed semantic search**: Simplified to focus on precise pattern matching
- **Enhanced duplicate prevention**: Prevents clustered results within configurable distance
- **Answer choice emphasis**: Explicitly searches for distinguishing terms from all options
- **Robust answer extraction**: Handles various response formats with fallback logic
- **Configurable parameters**: Agent can adjust search parameters based on question type
- **Increased capacity**: Up to 30 max turns for complex questions
- **Better context management**: Multi-index expansion reduces total turns needed

### Old Agent Instructions

The agent is configured with specific instructions to:
1. Read consecutive paragraphs until reaching ~800k characters
2. Summarize each chunk (except the last) focusing on question-relevant information
3. Accumulate summaries and pass them to the next chunk
4. Answer the multiple choice question using all accumulated information

### Fallback Behavior

If the OpenAI Agents SDK is not available, the agent functions automatically fall back to the regular chunked approach, ensuring the code remains functional.

## Configuration

### Search Agent Settings:
- **Max Results**: 500 pattern matches per search
- **Context Window**: 10,000 characters for context expansion
- **Surround Window**: 1,000 characters around pattern matches
- **Max Turns**: 30 turns for complex reasoning
- **Concurrency**: 30 concurrent requests using semaphore
- **Model**: GPT-4.1 for advanced reasoning

### Chunked Approach Settings:
- **Chunk Size**: Default 800,000 characters (configurable)
- **Max Summary Length**: 200,000 characters to prevent token overflow
- **Model**: GPT-4.1 for summarization and question answering

### Dataset Settings:
- **Shuffled Dataset**: Random order for better early sampling
- **Fixed Seed**: Reproducible results across runs

## Error Handling

All approaches include comprehensive error handling:
- API failures are caught and logged
- Failed requests are marked as incorrect
- Agent errors fall back gracefully

## Evolution and Improvements

### What We've Tried:

1. **Initial Chunked Approach**: Basic paragraph-based chunking with summarization
2. **Agent-Based Chunking**: Moved to OpenAI Agents SDK for better tool integration
3. **Semantic Search**: Added concept expansion and related term matching (removed for simplicity, also it was a very basic semantic search)
4. **Character-Based Indexing**: Switched from word to character indexing for precision
5. **Multi-Index Context**: Allow expanding context around multiple locations simultaneously
6. **Duplicate Prevention**: Prevent clustered search results within configurable distance
7. **Answer Choice Focus**: Explicitly search for terms from all answer options
8. **Robust Answer Extraction**: Handle various response formats with fallback logic
9. **Configurable Parameters**: Allow agent to adjust search parameters dynamically
10. **Dataset Shuffling**: Better early sampling for performance assessment

### Key Insights:

- **Precise pattern matching** outperforms semantic search for this task
- **Answer choice keywords** are crucial for finding distinguishing evidence
- **Multi-stage iterative search** provides better coverage than single-pass approaches
- **Character-based indexing** is more precise than word-based indexing
- **Duplicate prevention** improves search result diversity
- **Configurable parameters** allow adaptation to different question types


Maybe more importantly, ignoring accuracy, I was able to increase concurrency from 5 to 30 (where rate limiting/context length was bottleneck) when I started using the agent. 
So, even if the agent wasn't particularly more accurate, it spent a lot less work in trying to answer the question. This intuitively makes sense because the tools allow us to skip a lot of tokens that we don't need to look at.