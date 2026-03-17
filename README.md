# Zavvis Detect Agent - AI Financial Anomalies Pipeline

Welcome to the **Zavvis AI CFO Backend**! This repository houses a sophisticated LangGraph-based framework designed to act as an autonomous Financial Analyst. The system ingests ledger and metric data from the Zavvis Metric Mart, detects financial anomalies, performs root-cause analysis, and generates actionable business recommendations—all strictly isolated by individual company tenants.

---

## 🌟 Core Features & capabilities

This backend is powered by a multi-agent orchestration pipeline that executes the following lifecycle automatically:

1. **Detect Agent (`detect_agent.py`)** 🔎
   - Ingests raw financial metrics directly from the Metric Mart.
   - Computes statistical baselines (utilizing historical State Memory) to identify variances in revenue, payments, vendors, and journal postings.
   - Flags mathematically significant anomalies.

2. **Explain Agent (`explain_agent.py`)** 🧠
   - Loads the raw transactional evidence (e.g., specific invoice IDs, general ledger rows) driving the anomaly.
   - Uses an LLM to synthesize this raw evidence into a deep, human-readable Root Cause Analysis (RCA) explaining *why* the metrics shifted.

3. **Recommend Agent (`recommend_agent.py`)** 📋
   - Acts as a Deterministic Rule Engine.
   - Maps the identified anomalies (Signal + Driver) to predefined `playbooks.json` templates.
   - Generates structured, high-confidence business actions (Immediate & Systemic controls) categorized by financial impact.

4. **Present Agent (`present_agent.py`)** 📊
   - Synthesizes all data—AI Root Cause Analysis, Raw Deterministic Builders, Ledger Evidence, and Recommended Actions—into a beautiful, easily consumable HTML Executive Report.
   - Contains a robust "Normal Week" state that gracefully bypasses forensics to issue a clean "Control Assurance" weekly report when zero anomalies are present.

5. **Conversation Orchestrator (`conversation_agent.py`)** 💬
   - The State router that ties everything together. It handles natural language requests ("Analyze CLOUDCO"), invokes the LangGraph sub-agents sequentially, and manages the State Memory context natively.

---

## 🚀 Recent Architecture Overhaul & Production Readiness

This system was recently overhauled for absolute production-readiness by our team. Key architectural achievements include:

* **Strict Tenant Isolation (Realm Purity):** Deprecated the legacy multi-tenant/Fractional CFO logic. The execution state is now rigidly bound to a single `company_id` at the edge, ensuring absolute data security and zero cross-company blending.
* **Metric Mart Integration:** Ripped out hard-coded notebook CSVs and cleanly wired the data loaders (`data_loader.py`) to the central `/data` directory representing our centralized Metric Mart.
* **Normal Week Reporting:** Engineered a fallback state where a company exhibiting zero variances doesn't crash the pipeline, but natively outputs a confident "Zavvis Weekly Control Report."
* **Advanced Data Rendering:** Upgraded the Present Agent to natively render both the LLM outputs and the underlying pre-LLM Evidence arrays simultaneously within the UI.
* **Cloud Native:** Completely Dockerized the environment (`Dockerfile`, `.dockerignore`) and built an automated infrastructure script (`deploy_azure.sh`) to effortlessly push the entire FastAPI wrapper to **Azure Container Apps**.

---

## 🛠 Getting Started

### Local Development
1. Clone the repository.
2. Ensure you have Python 3.12+ installed.
3. Activate your virtual environment and run:
   ```bash
   pip install -r requirements.txt
   ```
4. Setup your `.env` file with your `OPENAI_API_KEY`.
5. Start the local server:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

### Azure Cloud Deployment
The deployment is entirely automated for Azure Container Apps. 
1. Log into your Azure CLI (`az login`).
2. Execute the bash script:
   ```bash
   bash deploy_azure.sh
   ```
3. The script will inherently build the Docker image, push it to Azure Container Registry (ACR), and expose the live `/chat` and `/docs` endpoints on a public URL! 

---

## 👏 Acknowledgments

Massive thanks to the team for driving this project to completion:
* **Alexis Hidalgo-Gato:** For shaping the core idea, providing invaluable strategic inputs, and seamlessly collaborating to help build this architecture.
* **Tanvie:** For rigorous pipeline testing and ironing out the deterministic logic!
* **Padmavathy:** For architecting the data schema for the Metric Mart!
* **LJ White:** For integrating this backend intelligence into the beautiful Frontend Chatbot experience!
