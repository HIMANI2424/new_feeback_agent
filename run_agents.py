import sys
from pprint import pprint

from app.src.agents.conversation_agent import build_conversation_graph
from app.src.agents.recommend_agent import RECOMMEND_GRAPH
from app.src.agents.present_agent import PRESENT_GRAPH
from app.src.core.state import ConversationState, RecommendState, PresentState


def main():
    print("--- 1. Initializing Conversation Graph ---")
    CONV_GRAPH = build_conversation_graph()
    
    state: ConversationState = {
        "messages": [],
        "zavvis": {},
        "slots": {},
    }
    
    def step(user_text: str, current_state: ConversationState) -> ConversationState:
        current_state["messages"].append({"role": "user", "content": user_text})
        new_state = CONV_GRAPH.invoke(current_state)
        reply = new_state["messages"][-1]["content"]
        print(f"\nUSER: {user_text}")
        print(f"BOT : {reply}")
        return new_state

    # 1) Start analysis
    print("\n--- 2. Setting Company Context ---")
    state = step("Analyze CLOUDCO", state)
    
    # 2) Run detection
    print("\n--- 3. Running Detect Agent ---")
    state = step("run detection", state)
    
    anomaly_events = state["zavvis"].get("anomaly_events", [])
    print(f"\n[Info] Detected {len(anomaly_events)} anomalies.")
    
    if not anomaly_events:
        print("No anomalies detected. Exiting.")
        return
        
    print("\n--- 4. Running Explain Agent ---")
    state = step("explain the biggest customer revenue drop", state)
    
    # 3) Recommend
    print("\n--- 5. Running Recommend Agent ---")
    # Finding a specific event key based on the explanation provided
    event_key = None
    rca_results = state["zavvis"].get("rca_results", [])
    for r in rca_results:
        # Just grab the first explained event
        event_key = r["event_key"]
        break
        
    if not event_key:
        print("No RCA results found. Ensure explain agent ran correctly.")
        # Fallback to the first anomaly
        event_key = anomaly_events[0]["event_key"]
        
    print(f"[Info] Selected event key for recommendation: {event_key}")
    state["selected_event_key"] = event_key
    
    initial_rec: RecommendState = {
        "messages": state["messages"],
        "company_id": state["zavvis"]["company_id"],
        "selected_event_key": event_key,
        "rca_results": rca_results,
        "measures": [],
    }
    
    rec_state = RECOMMEND_GRAPH.invoke(initial_rec)
    print("\n[Recommend Results] Structured measures:")
    for measure in rec_state["measures"]:
        print(f"  - {measure.get('label')} (Owner: {measure.get('owner')})")
        
    print("\n[Recommend Results] Analyst recommendation:")
    for m in rec_state["messages"]:
        if hasattr(m, "role") and m.role == "assistant":
            print(f"  {m.content}")
        elif isinstance(m, dict) and m.get("role") == "assistant":
            print(f"  {m.get('content')}")
            
    # 4) Present
    print("\n--- 6. Running Present Agent ---")
    present_state: PresentState = {
        "company_id": state["zavvis"]["company_id"],
        "selected_event_key": state["selected_event_key"],
        "anomaly_events": anomaly_events,
        "rca_results": rca_results,
        "recommendations": rec_state["measures"],
    }
    
    out = PRESENT_GRAPH.invoke(present_state)
    html = out.get("html_report", "")
    
    print("\n[Present Results] Generated HTML snippet:")
    print(html[:1000] + "...\n(Truncated)")
    
    print("\n--- Pipeline Completed Successfully! ---")


if __name__ == "__main__":
    main()
