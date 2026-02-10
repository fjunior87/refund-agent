# Installing Dependencies

## The Issue

You're getting import errors because required packages are not installed in your Python environment.

## Current Environment

- Python: 3.12.10
- Location: `/Users/franciscojunior/.local/bin/python`
- Currently installed: `langchain`, `langchain-core`, `langchain-openai`, `openai`
- **Missing**: `langgraph`, `langchain-anthropic`, `tabulate`

## Quick Fix

Run this command from the refund-agent directory:

```bash
cd /Users/franciscojunior/Workspace/harness/code/refund-agent

# Install all required packages
pip install langgraph langchain-openai langchain-anthropic tabulate requests

# Install ai-evolution (if not already installed)
pip install -e ../ai-evolution
```

## Verify Installation

After installing, verify everything works:

```bash
# Test imports
python -c "from langgraph.prebuilt import create_react_agent; print('✓ LangGraph OK')"
python -c "from langchain_openai import ChatOpenAI; print('✓ LangChain OpenAI OK')"
python -c "from main import initialize_database; print('✓ Main imports OK')"

# Run quick test
python test_adapter.py
```

## Alternative: Use Virtual Environment

If you want to isolate dependencies:

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install langgraph langchain-openai langchain-anthropic langchain-core tabulate requests
pip install -e ../ai-evolution

# Run tests
python test_adapter.py
```

## What's Installed Where

Based on the error traceback, you have packages installed in:
```
/Users/franciscojunior/Workspace/personal/autogen_test/harness_agent/venv/lib/python3.12/site-packages/
```

This suggests you might be using a virtual environment from a different project. Make sure you're in the correct environment or create a new one for this project.

## Updated requirements.txt

The requirements.txt has been fixed and now contains:

```
langgraph
langchain
langchain-openai
langchain-anthropic
langchain-core
tabulate
requests

-e ../ai-evolution
```

Just run `pip install -r requirements.txt` to install everything.
