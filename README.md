# A2A Job Application Assistant

A two-agent pipeline that turns a job description + your resume into a tailored
application bundle. Built on the A2A (Agent-to-Agent) protocol with **LangGraph**
and **CrewAI** talking over HTTP.

```
┌─────────────┐
│  CLI Client │  src/cli.py
└──────┬──────┘
       │ POST /generate
       ▼
┌──────────────────────────┐
│   Orchestrator  :8000    │  src/orchestrator.py
│   (sequential pipeline)  │
└──────┬───────────────┬───┘
       │ A2A (HTTP)    │ A2A (HTTP)
       ▼               ▼
┌────────────────┐ ┌────────────────────┐
│ LangGraph      │ │ CrewAI             │
│ Adapter  :8001 │ │ Adapter    :8002   │
└──────┬─────────┘ └─────────┬──────────┘
       ▼                     ▼
  JD Analyzer          Application Writer Crew
  (graph workflow)     (Resume Tailor +
                        Cover Letter Writer +
                        Interview Coach)
```

## Setup

Requires Python 3.10+. macOS users: use a venv (PEP 668).

```bash
cd a2a-job-helper
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

cp .env.example .env
# edit .env and set OPENAI_API_KEY
```

## Run

```bash
chmod +x run.sh stop.sh
./run.sh                # starts ports 8001, 8002, 8000 in background (logs/*.log)
python src/cli.py       # interactive prompt
./stop.sh               # stops all three services
```

The CLI will:
1. Ask for a JD (text or URL — end text input with `---` on its own line).
2. Ask for your resume PDF path.
3. Ask which artifacts you want.
4. Drop them under `./outputs/<timestamp>/`:
   - `fit_analysis.md` — score, matched/missing skills, ATS tips
   - `tailored_resume.md`
   - `cover_letter.md`
   - `interview_prep.md`
   - `raw_response.json` (full bundle for debugging)

## Smoke test

```bash
curl -s http://localhost:8001/ | head   # JD Analyzer AgentCard
curl -s http://localhost:8002/ | head   # Application Writer AgentCard
curl -s http://localhost:8000/ | head   # orchestrator + connected agents
```

## Project layout

```
src/
├── cli.py
├── orchestrator.py
├── adapters/
│   ├── langgraph/ (adapter.py + run.py, port 8001)
│   └── crewai/    (adapter.py + run.py, port 8002)
└── subagents/
    ├── langgraph/jd_analyzer.py
    └── crewai/application_crew.py
```

## Troubleshooting

- **"Port in use"** on startup — another service is bound. `lsof -i:8000` (or 8001/8002) to find it, then kill it.
- **No response / hangs** — CrewAI calls can take a few minutes on gpt-4o. Check `logs/crewai-adapter.log`.
- **"Resume not found"** — the orchestrator expands `~` but otherwise expects an absolute path.
- **URL scrape fails** — some job boards block non-browser clients; paste the JD text instead.
