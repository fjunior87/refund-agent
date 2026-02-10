"""Custom adapter for the refund agent to integrate with ai-evolution framework."""

import sys
import os

# Add ai-evolution to path if installed as editable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ai-evolution", "src"))

from aieval.adapters.base import Adapter
from typing import Any


class RefundAgentAdapter(Adapter):
    """Adapter for the refund agent that calls the LangGraph directly."""
    
    def __init__(self, graph):
        """Initialize the adapter with a compiled LangGraph.
        
        Args:
            graph: Compiled LangGraph agent
        """
        self.graph = graph
    
    async def generate(
        self,
        input_data: dict[str, Any],
        model: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate output using the refund agent.
        
        Args:
            input_data: Input dictionary containing either:
                - "prompt": Single user prompt string
                - "messages": List of message dicts for multi-turn conversation
            model: Model name (ignored, agent uses configured models)
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with:
                - "response": The agent's response text
                - "trajectory": Metadata about the execution path
        """
        # Handle single prompt or multi-turn messages
        if "prompt" in input_data:
            messages = [{"role": "user", "content": input_data["prompt"]}]
        elif "messages" in input_data:
            messages = input_data["messages"]
        else:
            raise ValueError("input_data must contain either 'prompt' or 'messages'")
        
        # Initialize state
        state = {"messages": messages}
        config = {"configurable": {"env": "test"}}  # Always run in test mode for evaluations
        
        # Capture trajectory by streaming events
        trajectory_steps = []
        
        try:
            # Stream through graph execution to capture trajectory
            async for event in self.graph.astream(state, config=config):
                # event is dict with node_name as key
                for node_name, node_state in event.items():
                    # Skip special nodes
                    if node_name not in ["__start__", "__end__"]:
                        trajectory_steps.append(node_name)
            
            # Get final state
            result = await self.graph.ainvoke(state, config=config)
            
            # Extract response
            response = result.get("followup")
            if not response:
                # Fallback to last message content if followup not set
                if result.get("messages") and len(result["messages"]) > 0:
                    last_message = result["messages"][-1]
                    response = last_message.content if hasattr(last_message, 'content') else str(last_message)
                else:
                    response = "No response generated"
            
            # Return response with trajectory metadata
            return {
                "response": response,
                "trajectory": {
                    "steps": trajectory_steps,
                    "turns": len(messages),
                    "final_state": {
                        "followup": result.get("followup"),
                        "invoice_id": result.get("invoice_id"),
                        "invoice_line_ids": result.get("invoice_line_ids"),
                        "customer_first_name": result.get("customer_first_name"),
                        "customer_last_name": result.get("customer_last_name"),
                        "customer_phone": result.get("customer_phone"),
                    }
                }
            }
        except Exception as e:
            # Return error information
            return {
                "response": f"Error: {str(e)}",
                "trajectory": {
                    "steps": trajectory_steps,
                    "turns": len(messages),
                    "error": str(e)
                }
            }
    
    def get_metadata(self) -> dict[str, Any]:
        """Return adapter metadata."""
        return {
            "name": "RefundAgentAdapter",
            "type": "function_call",
            "description": "Direct function call adapter for LangGraph refund agent"
        }
