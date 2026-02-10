"""Evaluation script for the refund agent using ai-evolution framework."""

import asyncio
import json
import sys
import os
from pathlib import Path

# Add ai-evolution to path if installed as editable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ai-evolution", "src"))

from aieval.sdk.runner import EvaluationRunner
from aieval.core.types import DatasetItem

from adapter import RefundAgentAdapter
from main import initialize_database, initialize_vector_stores, create_refund_agent
from scorers import (
    TrajectoryScorer,
    LLMGroundnessScorer,
    RefundConfirmationScorer,
    LookupResultsScorer,
    InfoRequestScorer,
    IntentRoutingScorer
)


def load_dataset_from_jsonl(jsonl_path: str) -> list[DatasetItem]:
    """Load dataset from JSONL file.
    
    Args:
        jsonl_path: Path to JSONL file
        
    Returns:
        List of DatasetItem objects
    """
    dataset = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                dataset.append(DatasetItem(
                    id=item["id"],
                    input=item["input"],
                    expected=item.get("expected", {}),
                    tags=item.get("tags", []),
                    metadata=item.get("metadata", {})
                ))
    return dataset


async def main():
    """Run the refund agent evaluation."""
    print("=" * 80)
    print("Refund Agent Evaluation")
    print("=" * 80)
    
    # Configuration
    dataset_path = "dataset.jsonl"
    db_path = "chinook.db"
    
    # Score thresholds for float-valued scorers
    # Boolean scorers (True/False) don't need thresholds
    score_thresholds = {
        "trajectory": 0.7,  # Trajectory scorer needs 70% to pass
    }
    
    # Step 1: Initialize database
    print("\n[1/6] Initializing database...")
    try:
        initialize_database(db_path)
        print(f"✓ Database ready at {db_path}")
    except Exception as e:
        print(f"✗ Database initialization failed: {e}")
        return
    
    # Step 2: Initialize vector stores
    print("\n[2/6] Initializing vector stores (this may take a minute)...")
    try:
        track_store, artist_store, album_store = initialize_vector_stores(db_path)
        print("✓ Vector stores initialized")
    except Exception as e:
        print(f"✗ Vector store initialization failed: {e}")
        return
    
    # Step 3: Create refund agent
    print("\n[3/6] Creating refund agent graph...")
    try:
        graph = create_refund_agent(track_store, artist_store, album_store, db_path)
        print("✓ Agent graph compiled")
    except Exception as e:
        print(f"✗ Agent creation failed: {e}")
        return
    
    # Step 4: Create adapter
    print("\n[4/6] Creating custom adapter...")
    adapter = RefundAgentAdapter(graph)
    print("✓ Adapter ready")
    
    # Step 5: Load dataset
    print(f"\n[5/6] Loading dataset from {dataset_path}...")
    try:
        dataset = load_dataset_from_jsonl(dataset_path)
        print(f"✓ Loaded {len(dataset)} test cases")
    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        return
    
    # Step 6: Configure scorers
    print("\n[6/6] Configuring scorers...")
    scorers = [
        TrajectoryScorer(),                         # Returns float (0.0-1.0)
        LLMGroundnessScorer(model="gpt-4o-mini"),  # Returns bool
        RefundConfirmationScorer(),                 # Returns bool
        LookupResultsScorer(),                      # Returns bool
        InfoRequestScorer(),                        # Returns bool
        IntentRoutingScorer()                       # Returns bool
    ]
    print(f"✓ Configured {len(scorers)} scorers:")
    for scorer in scorers:
        score_type = "float (0.0-1.0)" if scorer.name in score_thresholds else "bool (pass/fail)"
        threshold_info = f", threshold: {score_thresholds[scorer.name]}" if scorer.name in score_thresholds else ""
        print(f"  - {scorer.name} ({scorer.eval_id}) [{score_type}{threshold_info}]")
    
    # Run evaluation
    print("\n" + "=" * 80)
    print("Running Evaluation")
    print("=" * 80 + "\n")
    
    runner = EvaluationRunner()
    
    try:
        results = await runner.run(
            dataset=dataset,
            adapter=adapter,
            scorers=scorers,
            experiment_name="refund_agent_eval",
            metadata={
                "dataset": dataset_path,
                "adapter": "RefundAgentAdapter",
                "agent_type": "LangGraph",
                "db": db_path
            }
        )
        
        # Print summary
        print("\n" + "=" * 80)
        print("Evaluation Complete")
        print("=" * 80)
        
        if results:
            print(f"\n✓ Evaluated {len(dataset)} test cases")
            print(f"✓ Generated {len(results.scores)} scores")
            
            # Calculate pass rates by scorer
            print("\n📊 Score Summary:")
            print("-" * 80)
            
            # Default thresholds for float scorers
            score_thresholds = {
                "trajectory": 0.7,  # 70% threshold for trajectory scorer
            }
            
            scorer_results = {}
            for score in results.scores:
                scorer_name = score.name
                if scorer_name not in scorer_results:
                    scorer_results[scorer_name] = {"pass": 0, "fail": 0, "total": 0}
                
                scorer_results[scorer_name]["total"] += 1
                
                # Determine if score passed based on type
                if isinstance(score.value, bool):
                    # Boolean score: True = pass, False = fail
                    passed = score.value
                else:
                    # Float score: apply threshold
                    threshold = score_thresholds.get(scorer_name, 0.5)  # Default 0.5 if not specified
                    passed = score.value >= threshold
                
                if passed:
                    scorer_results[scorer_name]["pass"] += 1
                else:
                    scorer_results[scorer_name]["fail"] += 1
            
            for scorer_name, stats in scorer_results.items():
                pass_rate = (stats["pass"] / stats["total"] * 100) if stats["total"] > 0 else 0
                print(f"{scorer_name:30} | Pass: {stats['pass']:2}/{stats['total']:2} ({pass_rate:5.1f}%)")
            
            # Save detailed results
            results_dir = Path("results")
            results_dir.mkdir(exist_ok=True)
            
            results_file = results_dir / "refund_agent_results.json"
            with open(results_file, 'w') as f:
                json.dump({
                    "experiment": results.to_dict(),
                    "summary": scorer_results
                }, f, indent=2)
            
            print(f"\n✓ Detailed results saved to {results_file}")
        else:
            print("\n✗ No results generated")
    
    except Exception as e:
        print(f"\n✗ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 80)
    print("Evaluation complete!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
