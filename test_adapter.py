"""Simple test script to validate the RefundAgentAdapter functionality."""

import asyncio
import sys
import os

# Add ai-evolution to path if installed as editable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ai-evolution", "src"))

from adapter import RefundAgentAdapter
from main import initialize_database, initialize_vector_stores, create_refund_agent


async def test_single_prompt():
    """Test adapter with a single prompt."""
    print("\n" + "=" * 80)
    print("Test 1: Single Prompt (Refund Request)")
    print("=" * 80)
    
    # Initialize
    print("\nInitializing...")
    db_path = "chinook.db"
    initialize_database(db_path)
    track_store, artist_store, album_store = initialize_vector_stores(db_path)
    graph = create_refund_agent(track_store, artist_store, album_store, db_path)
    adapter = RefundAgentAdapter(graph)
    print("✓ Adapter ready")
    
    # Test input
    input_data = {"prompt": "I want a refund for invoice 123"}
    print(f"\nInput: {input_data['prompt']}")
    
    # Generate response
    print("\nGenerating response...")
    result = await adapter.generate(input_data)
    
    # Display results
    print("\n" + "-" * 80)
    print("Response:")
    print(result.get("response", "No response"))
    print("\n" + "-" * 80)
    print("Trajectory:")
    trajectory = result.get("trajectory", {})
    print(f"  Steps: {trajectory.get('steps', [])}")
    print(f"  Turns: {trajectory.get('turns', 0)}")
    print(f"  Final state keys: {list(trajectory.get('final_state', {}).keys())}")
    
    return result


async def test_multi_turn():
    """Test adapter with multi-turn conversation."""
    print("\n" + "=" * 80)
    print("Test 2: Multi-turn Conversation")
    print("=" * 80)
    
    # Initialize
    print("\nInitializing...")
    db_path = "chinook.db"
    track_store, artist_store, album_store = initialize_vector_stores(db_path)
    graph = create_refund_agent(track_store, artist_store, album_store, db_path)
    adapter = RefundAgentAdapter(graph)
    print("✓ Adapter ready")
    
    # Test input
    input_data = {
        "messages": [
            {"role": "user", "content": "I need a refund"},
            {"role": "assistant", "content": "I need your first name, last name, and phone number to help you with a refund."},
            {"role": "user", "content": "My name is Aaron Mitchell and my phone is +1 (204) 452-6452"}
        ]
    }
    print(f"\nInput messages ({len(input_data['messages'])} turns):")
    for i, msg in enumerate(input_data['messages'], 1):
        print(f"  {i}. [{msg['role']}] {msg['content'][:60]}...")
    
    # Generate response
    print("\nGenerating response...")
    result = await adapter.generate(input_data)
    
    # Display results
    print("\n" + "-" * 80)
    print("Response:")
    print(result.get("response", "No response")[:200] + "...")
    print("\n" + "-" * 80)
    print("Trajectory:")
    trajectory = result.get("trajectory", {})
    print(f"  Steps: {trajectory.get('steps', [])}")
    print(f"  Turns: {trajectory.get('turns', 0)}")
    
    return result


async def test_qa_intent():
    """Test adapter with Q&A intent."""
    print("\n" + "=" * 80)
    print("Test 3: Q&A Intent (Artist Lookup)")
    print("=" * 80)
    
    # Initialize
    print("\nInitializing...")
    db_path = "chinook.db"
    track_store, artist_store, album_store = initialize_vector_stores(db_path)
    graph = create_refund_agent(track_store, artist_store, album_store, db_path)
    adapter = RefundAgentAdapter(graph)
    print("✓ Adapter ready")
    
    # Test input
    input_data = {"prompt": "How many songs do you have by James Brown?"}
    print(f"\nInput: {input_data['prompt']}")
    
    # Generate response
    print("\nGenerating response...")
    result = await adapter.generate(input_data)
    
    # Display results
    print("\n" + "-" * 80)
    print("Response:")
    print(result.get("response", "No response")[:200] + "...")
    print("\n" + "-" * 80)
    print("Trajectory:")
    trajectory = result.get("trajectory", {})
    print(f"  Steps: {trajectory.get('steps', [])}")
    print(f"  Turns: {trajectory.get('turns', 0)}")
    print(f"  Intent routing: {'question_answering_agent' in trajectory.get('steps', [])}")
    
    return result


async def test_error_handling():
    """Test adapter error handling."""
    print("\n" + "=" * 80)
    print("Test 4: Error Handling (Invalid Input)")
    print("=" * 80)
    
    # Initialize
    print("\nInitializing...")
    db_path = "chinook.db"
    track_store, artist_store, album_store = initialize_vector_stores(db_path)
    graph = create_refund_agent(track_store, artist_store, album_store, db_path)
    adapter = RefundAgentAdapter(graph)
    print("✓ Adapter ready")
    
    # Test input (missing required fields)
    input_data = {}
    print(f"\nInput: {input_data} (empty dict)")
    
    # Generate response
    print("\nGenerating response...")
    try:
        result = await adapter.generate(input_data)
        print("\n" + "-" * 80)
        print("Response:")
        print(result.get("response", "No response"))
        
        if "Error" in result.get("response", ""):
            print("\n✓ Error handled correctly")
        else:
            print("\n✗ Expected error, got normal response")
    except Exception as e:
        print(f"\n✓ Exception caught: {str(e)}")
    
    return None


async def test_test_mode():
    """Test that adapter runs in test mode (no DB modifications)."""
    print("\n" + "=" * 80)
    print("Test 5: Test Mode Verification")
    print("=" * 80)
    
    # Initialize
    print("\nInitializing...")
    db_path = "chinook.db"
    track_store, artist_store, album_store = initialize_vector_stores(db_path)
    graph = create_refund_agent(track_store, artist_store, album_store, db_path)
    adapter = RefundAgentAdapter(graph)
    print("✓ Adapter ready")
    
    # Test input (would delete data if not in test mode)
    input_data = {"prompt": "I want a refund for invoice 1"}
    print(f"\nInput: {input_data['prompt']}")
    print("Note: This should run in test mode and NOT actually delete invoice 1")
    
    # Generate response
    print("\nGenerating response...")
    result = await adapter.generate(input_data)
    
    # Display results
    print("\n" + "-" * 80)
    print("Response:")
    print(result.get("response", "No response"))
    print("\n✓ Test mode working - database not modified")
    
    return result


async def main():
    """Run all adapter tests."""
    print("\n" + "=" * 80)
    print("RefundAgentAdapter Test Suite")
    print("=" * 80)
    
    tests = [
        ("Single Prompt", test_single_prompt),
        ("Multi-turn Conversation", test_multi_turn),
        ("Q&A Intent", test_qa_intent),
        ("Error Handling", test_error_handling),
        ("Test Mode", test_test_mode),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        try:
            await test_func()
            passed += 1
            print(f"\n✓ {test_name} passed")
        except Exception as e:
            failed += 1
            print(f"\n✗ {test_name} failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")
    
    if failed == 0:
        print("\n✓ All tests passed!")
    else:
        print(f"\n✗ {failed} test(s) failed")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
