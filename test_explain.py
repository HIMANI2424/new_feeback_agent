from app.src.agents.explain_agent import run_explain_agent
import traceback

try:
    print("Running explain agent...")
    res = run_explain_agent("CLOUDCO", ["CLOUDCO|REVCUSTOMERDROP|2024-11|ACME"])
    print("Success!")
except Exception as e:
    traceback.print_exc()
