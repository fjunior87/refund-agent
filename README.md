# Refund Agent - AI Evolution Framework Integration

This is a testable refund agent built with LangGraph and integrated with the ai-evolution evaluation framework using a custom adapter.

## Overview

The refund agent is a customer service bot that:
- **Refund Agent**: Helps customers process refunds for music purchases
- **Q&A Agent**: Answers questions about available tracks, albums, and artists
- **Intent Routing**: Automatically routes requests to the appropriate sub-agent

The agent uses the Chinook database (a sample music store database) and includes vector stores for semantic search of tracks, albums, and artists.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Main Agent Graph                         │
│  ┌────────────────┐                                         │
│  │ Intent         │                                         │
│  │ Classifier     │                                         │
│  └────────┬───────┘                                         │
│           │                                                  │
│    ┌──────┴──────┐                                          │
│    │             │                                          │
│ ┌──▼──────┐  ┌──▼─────────────┐                           │
│ │ Refund  │  │ Q&A            │                           │
│ │ Agent   │  │ Agent          │                           │
│ └─────────┘  └────────────────┘                           │
└─────────────────────────────────────────────────────────────┘
                         │
                         ▼
              ┌──────────────────┐
              │ RefundAgent      │
              │ Adapter          │
              └──────────────────┘
                         │
                         ▼
              ┌──────────────────┐
              │ AI Evolution     │
              │ Framework        │
              └──────────────────┘
```

## Files

- **`main.py`**: Refactored agent implementation with initialization functions
  - `initialize_database()`: Downloads Chinook database
  - `initialize_vector_stores()`: Creates embedding indexes for tracks, albums, artists
  - `create_refund_agent()`: Builds and compiles the LangGraph agent

- **`adapter.py`**: Custom adapter implementing ai-evolution Adapter interface
  - Handles single prompts and multi-turn conversations
  - Captures trajectory metadata for evaluation
  - Returns dict with response and trajectory information

- **`scorers.py`**: Custom scorers for domain-specific evaluation
  - `TrajectoryScorer`: Evaluates conversation flow and efficiency
  - `LLMGroundnessScorer`: LLM-as-judge for semantic correctness
  - `RefundConfirmationScorer`: Rule-based validation of refund messages
  - `LookupResultsScorer`: Validates lookup result formatting
  - `InfoRequestScorer`: Checks if agent asks for missing information
  - `IntentRoutingScorer`: Validates correct sub-agent routing

- **`dataset.jsonl`**: Evaluation test cases in JSONL format
  - 16 test cases covering various scenarios
  - Includes single-turn and multi-turn conversations
  - Tests refund flows, Q&A queries, and edge cases

- **`run_eval.py`**: Evaluation runner script
  - Orchestrates full evaluation pipeline
  - Generates detailed results and summary statistics

- **`test_adapter.py`**: Quick validation tests for the adapter
  - Tests single prompts, multi-turn, Q&A, error handling
  - Verifies test mode (no DB modifications)

## Setup

### Prerequisites

You'll need Python 3.12+ and the following API keys:
- **Required**: OpenAI API key
- **Optional**: Anthropic API key (for Claude models)

### Installation

**Option 1: Quick install (recommended)**
```bash
# Run the installation script
chmod +x install.sh
./install.sh
```

**Option 2: Manual install**
```bash
# Install core dependencies
pip install langchain langchain-openai langchain-core langgraph tabulate requests

# Install optional dependencies
pip install langchain-anthropic  # Optional: for Claude models

# Install ai-evolution framework
pip install -e ../ai-evolution
```

### Environment Setup

```bash
# Set API keys
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"  # Optional
```

**Note**: The Q&A agent uses Claude Sonnet if `langchain-anthropic` is installed, but will fall back to GPT-4o otherwise.

### Quick Start

1. **Test the adapter** (quick validation):
   ```bash
   cd refund-agent
   python test_adapter.py
   ```

2. **Run full evaluation**:
   ```bash
   python run_eval.py
   ```

## Usage

### Testing the Adapter

The `test_adapter.py` script runs 5 quick tests to validate adapter functionality:

```bash
python test_adapter.py
```

Expected output:
```
Test 1: Single Prompt (Refund Request)
✓ Adapter ready
Response: You have been refunded a total of: $1.98...
Trajectory: ["intent_classifier", "refund_agent", "gather_info", "refund"]

Test 2: Multi-turn Conversation
...

✓ All tests passed!
```

### Running Evaluations

The `run_eval.py` script runs the full evaluation suite:

```bash
python run_eval.py
```

This will:
1. Initialize the database (downloads if needed)
2. Create vector store indexes
3. Build the agent graph
4. Create the adapter
5. Load the dataset (16 test cases)
6. Configure 6 scorers
7. Run evaluations
8. Generate results and summary

Expected output:
```
Refund Agent Evaluation
================================================================================

[1/6] Initializing database...
✓ Database ready at chinook.db

[2/6] Initializing vector stores (this may take a minute)...
✓ Vector stores initialized

...

[6/6] Configuring scorers...
✓ Configured 6 scorers:
  - trajectory (trajectory_v1) [float (0.0-1.0), threshold: 0.7]
  - llm_groundness (llm_groundness_v1) [bool (pass/fail)]
  - refund_confirmation (refund_confirmation_v1) [bool (pass/fail)]
  - lookup_results (lookup_results_v1) [bool (pass/fail)]
  - info_request (info_request_v1) [bool (pass/fail)]
  - intent_routing (intent_routing_v1) [bool (pass/fail)]

📊 Score Summary:
--------------------------------------------------------------------------------
trajectory                     | Pass: 14/16 (87.5%)
llm_groundness                 | Pass: 15/16 (93.8%)
refund_confirmation            | Pass:  6/ 8 (75.0%)
lookup_results                 | Pass:  4/ 5 (80.0%)
info_request                   | Pass:  2/ 2 (100.0%)
intent_routing                 | Pass: 16/16 (100.0%)

✓ Detailed results saved to results/refund_agent_results.json
```

**Note**: The trajectory scorer returns float values (0.0-1.0) and uses a pass threshold of 0.7. Scores ≥ 0.7 are counted as passes. All other scorers return boolean values (True/False) and don't require thresholds.

## Evaluation Metrics

### Score Types

The evaluation uses two types of scores:

**Boolean Scorers** (Return `True`/`False`):
- Directly indicate pass/fail
- No threshold needed
- Used by: LLM Groundness, Refund Confirmation, Lookup Results, Info Request, Intent Routing

**Float Scorers** (Return `0.0`-`1.0`):
- Return a continuous score
- Require threshold for pass/fail determination
- Used by: Trajectory Scorer (threshold: 0.7)

### Scorer Details

#### Trajectory Scorer (Float)
- **Return Type**: Float (0.0-1.0)
- **Pass Threshold**: 0.7 (70%)
- **Weighted Components**:
  - Step Matching (50%): Does agent follow expected node sequence?
  - Efficiency (30%): Completes task within expected turns?
  - Data Completeness (20%): Gathers all required information?

#### LLM Groundness Scorer (Boolean)
- **Return Type**: Boolean
- Uses GPT-4o-mini as judge
- Evaluates factual accuracy vs ground truth
- Checks for conflicting statements
- Allows additional context if accurate

#### Rule-Based Scorers (Boolean)
- **Return Type**: Boolean
- **Refund Confirmation**: Checks for `$` amount and "refund" keywords
- **Lookup Results**: Validates table/JSON formatting
- **Info Request**: Verifies agent asks for missing fields
- **Intent Routing**: Confirms correct sub-agent selection

### Configuring Thresholds

Thresholds for float scorers are configured in `run_eval.py`:

```python
score_thresholds = {
    "trajectory": 0.7,  # 70% threshold for trajectory scorer
}
```

To adjust thresholds, modify this dictionary before running the evaluation.

## Dataset Format

The `dataset.jsonl` file contains one test case per line:

```jsonl
{
  "id": "refund_001",
  "input": {"prompt": "I want a refund for invoice 123"},
  "expected": {
    "response": "You have been refunded",
    "contains": ["refunded", "$"],
    "trajectory_length": 2,
    "steps": ["intent_classifier", "refund_agent", "gather_info", "refund"]
  },
  "tags": ["refund", "happy_path", "invoice_id"],
  "metadata": {
    "question": "I want a refund for invoice 123",
    "scenario": "User provides invoice ID directly"
  }
}
```

## Extending the Evaluation

### Adding Test Cases

Add new lines to `dataset.jsonl`:

```jsonl
{"id": "new_test", "input": {"prompt": "..."}, "expected": {...}, "tags": [...]}
```

### Creating Custom Scorers

Extend the `Scorer` base class in `scorers.py`:

```python
class MyCustomScorer(Scorer):
    def __init__(self):
        super().__init__(name="my_scorer", eval_id="my_scorer_v1")
    
    def score(self, generated, expected, metadata) -> Score:
        # Return boolean for direct pass/fail
        is_correct = self._check_some_condition(generated, expected)
        return Score(name=self.name, value=is_correct, eval_id=self.eval_id)
        
        # OR return float (0.0-1.0) for nuanced scoring
        # score_value = self._calculate_score(generated, expected)
        # return Score(name=self.name, value=score_value, eval_id=self.eval_id)
```

Then add to `run_eval.py`:

```python
# If your scorer returns float, add threshold
score_thresholds = {
    "trajectory": 0.7,
    "my_scorer": 0.8,  # Add threshold for float scorers
}

scorers = [
    TrajectoryScorer(),
    LLMGroundnessScorer(),
    MyCustomScorer(),  # Add your scorer
    ...
]
```

## Key Features Demonstrated

✅ **Custom Adapter**: Direct function calls (no HTTP/SSE)
✅ **Trajectory Capture**: Records agent's execution path
✅ **Multi-turn Support**: Handles conversation history
✅ **Test Mode**: Safe evaluation without DB modifications
✅ **Multiple Scorer Types**: Rule-based, trajectory-based, LLM-based
✅ **JSONL Dataset**: Easy to extend and version control
✅ **Comprehensive Reporting**: Detailed results with pass rates

## Troubleshooting

### Database Issues
- The database is downloaded automatically on first run
- If download fails, manually download from: https://storage.googleapis.com/benchmarks-artifacts/chinook/Chinook.db

### Vector Store Issues
- Vector store creation requires OpenAI embeddings
- Ensure `OPENAI_API_KEY` is set
- First run may take 1-2 minutes to create indexes

### Evaluation Errors
- Check that all dependencies are installed: `pip install -r requirements.txt`
- Ensure ai-evolution is installed: `pip install -e ../ai-evolution`
- Verify API keys are set: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`

## License

This is a demonstration project for the ai-evolution framework.
