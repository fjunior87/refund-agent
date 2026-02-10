# Refund Agent - Quick Start Guide

Get started with the refund agent evaluation in 3 simple steps!

## Prerequisites

**Quick Install:**
```bash
# Run the installation script
./install.sh

# Set environment variables
export OPENAI_API_KEY="your-openai-api-key"
export ANTHROPIC_API_KEY="your-anthropic-api-key"  # Optional
```

**Manual Install:**
```bash
# Install dependencies
pip install langchain langgraph langchain-openai langchain-anthropic langchain-core tabulate requests
pip install -e ../ai-evolution

# Set environment variables
export OPENAI_API_KEY="your-openai-api-key"
export ANTHROPIC_API_KEY="your-anthropic-api-key"  # Optional
```

**Note**: The Anthropic API key is optional. If not provided, the Q&A agent will use OpenAI's GPT-4o instead of Claude.

## Quick Test (2 minutes)

Test the adapter with sample prompts:

```bash
python test_adapter.py
```

This runs 5 quick tests:
- ✓ Single refund request
- ✓ Multi-turn conversation
- ✓ Q&A intent routing
- ✓ Error handling
- ✓ Test mode verification

## Full Evaluation (5-10 minutes)

Run the complete evaluation suite:

```bash
python run_eval.py
```

This will:
1. Download Chinook database (if needed)
2. Initialize vector stores for semantic search
3. Create the refund agent graph
4. Load 16 test cases from `dataset.jsonl`
5. Run 6 different scorers on each test case
6. Generate detailed results in `results/refund_agent_results.json`

## Understanding Results

After running `run_eval.py`, you'll see:

```
📊 Score Summary:
--------------------------------------------------------------------------------
trajectory                     | Pass: 14/16 (87.5%)
llm_groundness                 | Pass: 15/16 (93.8%)
refund_confirmation            | Pass:  6/ 8 (75.0%)
lookup_results                 | Pass:  4/ 5 (80.0%)
info_request                   | Pass:  2/ 2 (100.0%)
intent_routing                 | Pass: 16/16 (100.0%)
```

### What Each Scorer Measures

| Scorer | Score Type | Threshold | What It Checks |
|--------|------------|-----------|----------------|
| **trajectory** | Float (0.0-1.0) | 0.7 | Does agent follow expected conversation flow? |
| **llm_groundness** | Boolean | N/A | Is response factually correct? (LLM judge) |
| **refund_confirmation** | Boolean | N/A | Does refund message include $ amount? |
| **lookup_results** | Boolean | N/A | Are lookup results formatted properly? |
| **info_request** | Boolean | N/A | Does agent ask for missing information? |
| **intent_routing** | Boolean | N/A | Does agent route to correct sub-agent? |

**Score Types**:
- **Boolean**: Returns `True` (pass) or `False` (fail) directly
- **Float**: Returns a score from 0.0-1.0, requires threshold to determine pass/fail
  - Example: Trajectory score of 0.75 ≥ 0.7 threshold = **Pass**
  - Example: Trajectory score of 0.65 < 0.7 threshold = **Fail**

## Example Test Cases

### 1. Simple Refund (Happy Path)
```
Input: "I want a refund for invoice 123"
Expected: Agent processes refund immediately
```

### 2. Missing Information
```
Input: "I need a refund"
Expected: Agent asks for name, phone, or invoice ID
```

### 3. Lookup Flow
```
Input: "My name is Aaron Mitchell, phone +1 (204) 452-6452, refund Led Zeppelin"
Expected: Agent looks up purchases and presents options
```

### 4. Q&A Intent
```
Input: "How many songs do you have by James Brown?"
Expected: Agent routes to Q&A and searches tracks
```

## Next Steps

1. **Review Results**: Check `results/refund_agent_results.json` for detailed scores
2. **Add Test Cases**: Edit `dataset.jsonl` to add new scenarios
3. **Customize Scorers**: Modify `scorers.py` to add domain-specific validation
4. **Adjust Thresholds**: Edit thresholds in `run_eval.py` for float scorers:
   ```python
   score_thresholds = {
       "trajectory": 0.7,  # Change to 0.8 for stricter evaluation
   }
   ```
5. **Iterate**: Update agent logic in `main.py` and re-evaluate

## Files Overview

```
refund-agent/
├── main.py              # Agent implementation (refactored)
├── adapter.py           # Custom ai-evolution adapter
├── scorers.py           # 6 custom scorers
├── dataset.jsonl        # 16 test cases
├── run_eval.py          # Evaluation runner
├── test_adapter.py      # Quick adapter tests
├── requirements.txt     # Dependencies
├── install.sh           # Installation script
├── README.md            # Full documentation
└── QUICKSTART.md        # This file
```

## Troubleshooting

**Problem**: Database download fails
```bash
# Solution: Check internet connection or download manually
wget https://storage.googleapis.com/benchmarks-artifacts/chinook/Chinook.db
```

**Problem**: Vector store creation slow
```bash
# Solution: Normal on first run (1-2 minutes)
# Vector stores cache embeddings for ~3500 tracks/albums/artists
```

**Problem**: Import errors
```bash
# Solution: Ensure all dependencies are installed
pip install -r requirements.txt

# For LangChain import errors specifically:
pip install langchain langchain-openai langchain-anthropic langchain-core
```

**Problem**: API key errors
```bash
# Solution: Set environment variables
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Support

For issues or questions:
1. Check the full [README.md](README.md)
2. Review the [ai-evolution documentation](../ai-evolution/README.md)
3. Check example code in the plan file

---

Happy evaluating! 🚀
