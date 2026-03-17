import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def chat(company_id: str, message: str, state: dict = None):
    print(f"\nUSER: {message}")
    payload = {
        "company_id": company_id,
        "message": message,
        "state": state
    }
    response = requests.post(f"{BASE_URL}/chat", json=payload)
    response.raise_for_status()
    data = response.json()

    print(f"BOT: {data['reply']}")
    return data["state"]

def main():
    print("WARNING: Make sure your FastAPI server is running on http://127.0.0.1:8000\n")
    
    company = "PERFECTCO" # A company with no data -> 0 anomalies -> NORMAL
    
    # 1. Detect
    print("--- 1. Detect Agent ---")
    state = chat(company, f"Analyze {company} for anomalies")

    # 2. Explain
    print("\n--- 2. Explain Agent ---")
    state = chat(company, "Explain the biggest issue", state)

    # 3. Recommend
    print("\n--- 3. Recommend Agent ---")
    state = chat(company, "What do you recommend we do about it?", state)

    # 4. Present
    print("\n--- 4. Present Agent ---")
    state = chat(company, "Generate an HTML report", state)
    
    # 5. Get the HTML Report payload
    print("\n--- 5. Fetching HTML Report directly from /report/html ---")
    report_res = requests.post(f"{BASE_URL}/report/html", json={"state": state})
    report_res.raise_for_status()
    html = report_res.json().get("html_report", "")
    
    print("\n--- Report HTML Snippet ---")
    print(html[:600] + "\n...(Truncated)")
    
    with open("normal_report.html", "w") as f:
        f.write(html)
    print("\n[+] Report saved to normal_report.html")

if __name__ == "__main__":
    main()
