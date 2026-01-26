from rag_langgraph import query_patents
import sys

# Mocking input/output if needed, but query_patents prints to stdout which is fine.
print("Running test query...")
try:
    query_patents("What is the main claim of the patent?", session_id="test_session")
    print("Test finished successfully.")
except Exception as e:
    print(f"Test failed: {e}")
    sys.exit(1)
