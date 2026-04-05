# meeting_agent
**Python
Python 3.11 ✅ — fully supported. Both langgraph and langchain support 3.9 through 3.12. No issues.

requirements.txt (pinned to latest stable)
langgraph==1.1.6
langchain==1.2.15
langchain-openai==1.1.12
langchain-core>=0.3.0
streamlit==1.56.0
python-dotenv>=1.0.0
Why these specific versions matter:
langgraph>=1.0.0 — the code uses get_stream_writer, InjectedState, InjectedStore, and Command with stream_mode=["values", "custom"]. All of these landed and stabilised in the 1.x line. Anything below 0.3.x will break.
langchain-core>=0.3.0 — RunnableConfig, HumanMessage, AIMessage come from here. It installs automatically as a dependency of langchain but pinning avoids accidental downgrades.
langchain-openai>=1.0.0 — the code uses ChatOpenAI with base_url for enterprise gateway support. This param exists in 1.x cleanly.

.env file (required for both projects)
OPENAI_API_KEY=your_key_here
OPENAI_BASE_URL=https://your-enterprise-gateway/v1
OPENAI_MODEL=gpt-4o-mini
OPENAI_BASE_URL is what routes through Capgemini GenAI Gateway instead of hitting OpenAI directly — this is the ZScaler-safe path.

Install command
bashpython -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt

Run commands
bash# Project 1
cd meeting_agent
streamlit run app.py

# Project 2
cd onboarding_agent
streamlit run app.py

One thing to verify before running
get_stream_writer import path in tools.py / all tool files:
pythonfrom langgraph.config import get_stream_writer
**
