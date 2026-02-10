#!/bin/bash
# Installation script for refund-agent dependencies

echo "=========================================="
echo "Installing Refund Agent Dependencies"
echo "=========================================="

# Check if we're in the right directory
if [ ! -f "requirements.txt" ]; then
    echo "Error: requirements.txt not found. Please run this script from the refund-agent directory."
    exit 1
fi

# Install core dependencies
echo ""
echo "[1/3] Installing LangChain and related packages..."
pip install langchain langchain-openai langchain-core langgraph

echo ""
echo "[2/3] Installing optional dependencies..."
pip install langchain-anthropic || echo "⚠ langchain-anthropic install failed (optional)"

echo ""
echo "[3/3] Installing other dependencies..."
pip install tabulate requests

# Install ai-evolution if the directory exists
if [ -d "../ai-evolution" ]; then
    echo ""
    echo "[4/3] Installing ai-evolution SDK..."
    pip install -e ../ai-evolution
else
    echo ""
    echo "⚠ ai-evolution directory not found at ../ai-evolution"
    echo "Please install ai-evolution manually or adjust the path in requirements.txt"
fi

echo ""
echo "=========================================="
echo "Installation Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Set environment variables:"
echo "   export OPENAI_API_KEY='your-key'"
echo "   export ANTHROPIC_API_KEY='your-key'  # Optional"
echo ""
echo "2. Run tests:"
echo "   python test_adapter.py"
echo ""
echo "3. Run evaluation:"
echo "   python run_eval.py"
echo ""
