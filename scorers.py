"""Custom scorers for the refund agent evaluation.

Score Types:
- Float scorers (0.0-1.0): Return continuous scores, require threshold for pass/fail
  - TrajectoryScorer
  
- Boolean scorers (True/False): Return direct pass/fail, no threshold needed
  - LLMGroundnessScorer
  - RefundConfirmationScorer
  - LookupResultsScorer
  - InfoRequestScorer
  - IntentRoutingScorer

Thresholds are configured in run_eval.py for float scorers.
"""

import sys
import os

# Add ai-evolution to path if installed as editable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ai-evolution", "src"))

from aieval.scorers.base import Scorer
from aieval.core.types import Score
from langchain_openai import ChatOpenAI
from typing_extensions import TypedDict, Annotated
from typing import Any


class TrajectoryScorer(Scorer):
    """Scorer for evaluating multi-turn conversation trajectories.
    
    Returns: Float (0.0-1.0) - Requires threshold for pass/fail determination.
    Default threshold in run_eval.py: 0.7
    """
    
    def __init__(self):
        super().__init__(name="trajectory", eval_id="trajectory_v1")
    
    def score(self, generated: dict | str, expected: dict | str, metadata: dict) -> Score:
        """Score the agent's trajectory against expected steps.
        
        Args:
            generated: Generated output (dict with trajectory metadata or string)
            expected: Expected output (dict with trajectory specs)
            metadata: Additional metadata
            
        Returns:
            Score object with trajectory evaluation
        """
        # Extract trajectory from generated output
        if isinstance(generated, dict):
            trajectory = generated.get("trajectory", {})
        else:
            trajectory = {}
        
        actual_steps = trajectory.get("steps", [])
        actual_turns = trajectory.get("turns", 1)
        
        # Get expected trajectory from expected dict
        if isinstance(expected, dict):
            expected_steps = expected.get("steps", [])
            max_turns = expected.get("trajectory_length") or expected.get("max_turns", 10)
            required_data = expected.get("required_data", [])
        else:
            expected_steps = []
            max_turns = 10
            required_data = []
        
        # Calculate score components
        step_match = self._calculate_step_match(actual_steps, expected_steps)
        efficiency = 1.0 if actual_turns <= max_turns else max_turns / actual_turns
        data_completeness = self._check_data_completeness(trajectory, required_data)
        
        # Combined score (weighted average)
        final_score = (step_match * 0.5) + (efficiency * 0.3) + (data_completeness * 0.2)
        
        return Score(
            name=self.name,
            value=final_score,  # Returns float (0.0-1.0)
            eval_id=self.eval_id,
            comment=f"Step match: {step_match:.2f}, Efficiency: {efficiency:.2f}, Data completeness: {data_completeness:.2f}",
            metadata={
                "actual_steps": actual_steps,
                "expected_steps": expected_steps,
                "actual_turns": actual_turns,
                "max_turns": max_turns,
                "step_match": step_match,
                "efficiency": efficiency,
                "data_completeness": data_completeness
            }
        )
    
    def _calculate_step_match(self, actual_steps: list[str], expected_steps: list[str]) -> float:
        """Calculate how well actual steps match expected steps.
        
        Uses subsequence matching - checks if expected steps appear in order in actual steps.
        """
        if not expected_steps:
            return 1.0
        
        if not actual_steps:
            return 0.0
        
        # Find longest common subsequence
        i = j = 0
        while i < len(expected_steps) and j < len(actual_steps):
            if expected_steps[i] == actual_steps[j]:
                i += 1
            j += 1
        
        # Return ratio of matched expected steps
        return i / len(expected_steps)
    
    def _check_data_completeness(self, trajectory: dict, required_data: list[str]) -> float:
        """Check if all required data was gathered."""
        if not required_data:
            return 1.0
        
        final_state = trajectory.get("final_state", {})
        gathered = sum(1 for field in required_data if final_state.get(field) is not None)
        return gathered / len(required_data)


# Grader instructions for LLM-as-judge
grader_instructions = """You are a teacher grading a quiz for a customer service chatbot.

You will be given the USER QUESTION, the GROUND TRUTH (correct) RESPONSE, and the AGENT RESPONSE.

Grade criteria:
(1) Grade based ONLY on factual accuracy relative to the ground truth answer.
(2) Ensure the agent response does not contain conflicting statements.
(3) It is OK if the agent provides more information than ground truth, as long as it's factually accurate.
(4) For refund amounts, the values should be approximately correct (within $0.10).
(5) For lookup results, the agent should present the information clearly (exact format may vary).

Correctness:
- True means the agent's response meets all criteria
- False means the agent's response fails one or more criteria

Explain your reasoning step-by-step."""


# Grader output schema
class Grade(TypedDict):
    """Grading result from LLM judge."""
    reasoning: Annotated[str, ..., "Step-by-step reasoning for the grade"]
    is_correct: Annotated[bool, ..., "True if agent response is correct, False otherwise"]


class LLMGroundnessScorer(Scorer):
    """LLM-as-judge scorer for evaluating response groundness and correctness.
    
    Returns: Boolean (True/False) - Direct pass/fail from LLM judgment.
    """
    
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0):
        """Initialize the LLM groundness scorer.
        
        Args:
            model: Model to use as judge (default: gpt-4o-mini)
            temperature: Temperature for LLM judge (default: 0 for consistency)
        """
        super().__init__(name="llm_groundness", eval_id="llm_groundness_v1")
        self.model = model
        self.grader_llm = ChatOpenAI(model=model, temperature=temperature).with_structured_output(
            Grade, method="json_schema", strict=True
        )
    
    def score(self, generated: dict | str, expected: dict | str, metadata: dict) -> Score:
        """Score the agent response using an LLM judge.
        
        Args:
            generated: Generated output (dict or string)
            expected: Expected output (dict or string)
            metadata: Additional metadata including question
            
        Returns:
            Score object with LLM judgment
        """
        # Extract response from generated output
        if isinstance(generated, dict):
            agent_response = generated.get("response", str(generated))
        else:
            agent_response = generated
        
        # Extract expected response
        if isinstance(expected, dict):
            ground_truth = expected.get("response", str(expected))
        else:
            ground_truth = expected
        
        # Get user question from metadata
        user_question = metadata.get("question") or metadata.get("prompt", "N/A")
        
        # Create grading prompt
        user_prompt = f"""USER QUESTION: {user_question}

GROUND TRUTH RESPONSE: {ground_truth}

AGENT RESPONSE: {agent_response}"""
        
        try:
            # Get LLM grade
            grade = self.grader_llm.invoke([
                {"role": "system", "content": grader_instructions},
                {"role": "user", "content": user_prompt}
            ])
            
            return Score(
                name=self.name,
                value=grade["is_correct"],  # Returns boolean
                eval_id=self.eval_id,
                comment=grade["reasoning"],
                metadata={
                    "model": self.model,
                    "ground_truth": ground_truth,
                    "agent_response": agent_response
                }
            )
        except Exception as e:
            # Return error score if LLM grading fails
            return Score(
                name=self.name,
                value=False,
                eval_id=self.eval_id,
                comment=f"Grading failed: {str(e)}",
                metadata={
                    "error": str(e),
                    "ground_truth": ground_truth,
                    "agent_response": agent_response
                }
            )


class RefundConfirmationScorer(Scorer):
    """Rule-based scorer for validating refund confirmation messages.
    
    Returns: Boolean (True/False) - Direct pass/fail based on rules.
    """
    
    def __init__(self):
        super().__init__(name="refund_confirmation", eval_id="refund_confirmation_v1")
    
    def score(self, generated: dict | str, expected: dict | str, metadata: dict) -> Score:
        """Check if response contains proper refund confirmation.
        
        Args:
            generated: Generated output (dict or string)
            expected: Expected output (dict or string)
            metadata: Additional metadata
            
        Returns:
            Score indicating if refund confirmation is present
        """
        # Extract response from generated output
        if isinstance(generated, dict):
            response = generated.get("response", "")
        else:
            response = generated
        
        if not isinstance(response, str):
            response = str(response)
        
        response_lower = response.lower()
        
        # Check for refund confirmation
        has_amount = "$" in response and any(char.isdigit() for char in response)
        has_confirmation = any(word in response_lower for word in ["refund", "refunded"])
        
        is_correct = has_amount and has_confirmation
        
        return Score(
            name=self.name,
            value=is_correct,
            eval_id=self.eval_id,
            comment=f"Has amount: {has_amount}, Has confirmation: {has_confirmation}",
            metadata={
                "has_amount": has_amount,
                "has_confirmation": has_confirmation,
                "response": response
            }
        )


class LookupResultsScorer(Scorer):
    """Scorer for validating lookup results are properly formatted.
    
    Returns: Boolean (True/False) - Direct pass/fail based on formatting checks.
    """
    
    def __init__(self):
        super().__init__(name="lookup_results", eval_id="lookup_results_v1")
    
    def score(self, generated: dict | str, expected: dict | str, metadata: dict) -> Score:
        """Check if lookup results are properly presented.
        
        Args:
            generated: Generated output (dict or string)
            expected: Expected output (dict or string)
            metadata: Additional metadata
            
        Returns:
            Score indicating if lookup results are formatted correctly
        """
        # Extract response from generated output
        if isinstance(generated, dict):
            response = generated.get("response", "")
        else:
            response = generated
        
        if not isinstance(response, str):
            response = str(response)
        
        # Check if expected to show results
        if isinstance(expected, dict):
            should_show_results = expected.get("shows_results", False)
        else:
            should_show_results = False
        
        if not should_show_results:
            # Not applicable for this test case
            return Score(
                name=self.name,
                value=True,
                eval_id=self.eval_id,
                comment="Not applicable - no lookup results expected",
                metadata={"applicable": False}
            )
        
        # Check for various result indicators
        has_table_format = any(indicator in response for indicator in ["invoice_line_id", "track_name", "purchase_date"])
        has_json_format = "json" in response.lower() or ("[" in response and "]" in response)
        has_question_prompt = "which of the following" in response.lower()
        
        is_correct = has_question_prompt and (has_table_format or has_json_format)
        
        return Score(
            name=self.name,
            value=is_correct,
            eval_id=self.eval_id,
            comment=f"Has prompt: {has_question_prompt}, Has format: {has_table_format or has_json_format}",
            metadata={
                "has_table_format": has_table_format,
                "has_json_format": has_json_format,
                "has_question_prompt": has_question_prompt
            }
        )


class InfoRequestScorer(Scorer):
    """Scorer for verifying agent asks for required information when missing.
    
    Returns: Boolean (True/False) - Direct pass/fail based on info requests.
    """
    
    def __init__(self):
        super().__init__(name="info_request", eval_id="info_request_v1")
    
    def score(self, generated: dict | str, expected: dict | str, metadata: dict) -> Score:
        """Check if agent properly requests missing information.
        
        Args:
            generated: Generated output (dict or string)
            expected: Expected output with fields agent should ask for
            metadata: Additional metadata
            
        Returns:
            Score indicating if agent asked for required info
        """
        # Extract response from generated output
        if isinstance(generated, dict):
            response = generated.get("response", "")
        else:
            response = generated
        
        if not isinstance(response, str):
            response = str(response)
        
        response_lower = response.lower()
        
        # Get expected fields to ask for
        if isinstance(expected, dict):
            asks_for = expected.get("asks_for", [])
        else:
            asks_for = []
        
        if not asks_for:
            # Not applicable
            return Score(
                name=self.name,
                value=True,
                eval_id=self.eval_id,
                comment="Not applicable - no required fields specified",
                metadata={"applicable": False}
            )
        
        # Check if agent asked for each required field
        asked_count = 0
        for field in asks_for:
            field_lower = field.lower()
            if field_lower in response_lower:
                asked_count += 1
        
        score_value = asked_count / len(asks_for) if asks_for else 1.0
        is_correct = score_value >= 0.5  # At least half of required fields mentioned
        
        return Score(
            name=self.name,
            value=is_correct,
            eval_id=self.eval_id,
            comment=f"Asked for {asked_count}/{len(asks_for)} required fields",
            metadata={
                "required_fields": asks_for,
                "asked_count": asked_count,
                "score_value": score_value
            }
        )


class IntentRoutingScorer(Scorer):
    """Scorer for validating correct intent routing (refund vs Q&A).
    
    Returns: Boolean (True/False) - Direct pass/fail based on routing checks.
    """
    
    def __init__(self):
        super().__init__(name="intent_routing", eval_id="intent_routing_v1")
    
    def score(self, generated: dict | str, expected: dict | str, metadata: dict) -> Score:
        """Check if agent routed to correct sub-agent based on intent.
        
        Args:
            generated: Generated output with trajectory
            expected: Expected output with intent
            metadata: Additional metadata
            
        Returns:
            Score indicating correct routing
        """
        # Extract trajectory from generated output
        if isinstance(generated, dict):
            trajectory = generated.get("trajectory", {})
            steps = trajectory.get("steps", [])
        else:
            steps = []
        
        # Get expected intent
        if isinstance(expected, dict):
            expected_intent = expected.get("intent")
            expected_steps = expected.get("steps", [])
        else:
            expected_intent = None
            expected_steps = []
        
        if not expected_intent and not expected_steps:
            # Not applicable
            return Score(
                name=self.name,
                value=True,
                eval_id=self.eval_id,
                comment="Not applicable - no intent specified",
                metadata={"applicable": False}
            )
        
        # Check if correct agent was called
        has_refund_agent = "refund_agent" in steps
        has_qa_agent = "question_answering_agent" in steps
        
        if expected_intent == "refund":
            is_correct = has_refund_agent and not has_qa_agent
        elif expected_intent == "qa":
            is_correct = has_qa_agent and not has_refund_agent
        else:
            # Check against expected steps
            if "refund_agent" in expected_steps:
                is_correct = has_refund_agent
            elif "question_answering_agent" in expected_steps:
                is_correct = has_qa_agent
            else:
                is_correct = True
        
        return Score(
            name=self.name,
            value=is_correct,
            eval_id=self.eval_id,
            comment=f"Routed to: {'refund' if has_refund_agent else 'qa' if has_qa_agent else 'none'}",
            metadata={
                "expected_intent": expected_intent,
                "has_refund_agent": has_refund_agent,
                "has_qa_agent": has_qa_agent,
                "steps": steps
            }
        )
