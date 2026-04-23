"""A2A Orchestrator for the Job Application Assistant.

Runs a fixed two-step pipeline:
    1. Call JD Analyzer (LangGraph, port 8001) with {jd_input, resume_path}
       -> receives {jd_struct, resume_struct, analysis}
    2. Call Application Writer (CrewAI, port 8002) with the analyzer output +
       the requested output list -> receives {tailored_resume, cover_letter, interview_prep}

The orchestrator hands back a bundle with fit_analysis (if requested), the raw
structured extractions, and whichever writer artifacts were produced.
"""

import json
import os
import uuid
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# --- A2A protocol types -----------------------------------------------------

class AgentCard(BaseModel):
    name: str
    description: str
    url: str
    version: str
    capabilities: Dict[str, bool]
    defaultInputModes: List[str]
    defaultOutputModes: List[str]
    skills: List[Dict[str, Any]]


class Part(BaseModel):
    type: str = "text"
    text: Optional[str] = None


class Message(BaseModel):
    role: str
    parts: List[Part]
    messageId: str
    taskId: Optional[str] = None
    contextId: Optional[str] = None


class MessageSendParams(BaseModel):
    message: Message


class SendMessageRequest(BaseModel):
    id: str
    params: MessageSendParams


class TaskStatus(BaseModel):
    state: str
    message: Optional[Message] = None


class Task(BaseModel):
    id: str
    context_id: str
    status: TaskStatus
    created_time: str = Field(default_factory=lambda: str(uuid.uuid4()))
    updated_time: str = Field(default_factory=lambda: str(uuid.uuid4()))


class SendMessageSuccessResponse(BaseModel):
    id: str
    result: Task


class SendMessageResponse(BaseModel):
    root: SendMessageSuccessResponse


# --- Remote agent plumbing --------------------------------------------------

class RemoteAgentConnection:
    """Handles connection to a remote A2A agent."""

    def __init__(self, agent_card: AgentCard, agent_url: str):
        self.agent_card = agent_card
        self.agent_url = agent_url
        # Long timeout — CrewAI calls can be slow.
        self.client = httpx.AsyncClient(timeout=600.0)

    async def send_message(self, message_request: SendMessageRequest) -> SendMessageResponse:
        response = await self.client.post(
            f"{self.agent_url}/messages",
            json=message_request.model_dump(),
            timeout=600.0,
        )
        response.raise_for_status()
        return SendMessageResponse.model_validate(response.json())


class Orchestrator:
    """Two-agent sequential pipeline orchestrator."""

    def __init__(self):
        self.remote_agents: Dict[str, RemoteAgentConnection] = {}
        self.agent_cards: Dict[str, AgentCard] = {}
        # Friendly role key -> base URL.
        self.agent_urls = {
            "jd_analyzer": "http://localhost:8001",
            "application_writer": "http://localhost:8002",
        }
        # role key -> actual AgentCard.name once handshake completes
        self.role_to_name: Dict[str, str] = {}

    async def initialize(self) -> None:
        for role, url in self.agent_urls.items():
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.get(url)
                    resp.raise_for_status()
                    card = AgentCard.model_validate(resp.json())
                self.remote_agents[card.name] = RemoteAgentConnection(card, url)
                self.agent_cards[card.name] = card
                self.role_to_name[role] = card.name
                print(f"Connected to agent: {card.name} at {url}")
            except Exception as e:
                print(f"Failed to connect to agent at {url}: {e}")

    async def _call_agent(self, role: str, payload: Dict[str, Any]) -> str:
        """Send a JSON-encoded payload to the named role and return the
        response text (which the adapters also JSON-encode)."""
        if role not in self.role_to_name:
            raise RuntimeError(
                f"Agent role '{role}' not connected. Known roles: {list(self.role_to_name)}"
            )
        agent_name = self.role_to_name[role]
        connection = self.remote_agents[agent_name]

        task_id = str(uuid.uuid4())
        context_id = str(uuid.uuid4())
        message_id = str(uuid.uuid4())

        request = SendMessageRequest(
            id=message_id,
            params=MessageSendParams(
                message=Message(
                    role="user",
                    parts=[Part(type="text", text=json.dumps(payload))],
                    messageId=message_id,
                    taskId=task_id,
                    contextId=context_id,
                )
            ),
        )

        response = await connection.send_message(request)
        task = response.root.result
        if task.status.state != "completed":
            text = ""
            if task.status.message and task.status.message.parts:
                text = task.status.message.parts[0].text or ""
            raise RuntimeError(f"Agent '{role}' returned state={task.status.state}: {text}")

        if not (task.status.message and task.status.message.parts):
            raise RuntimeError(f"Agent '{role}' returned no message parts")
        return task.status.message.parts[0].text or ""


# --- FastAPI app ------------------------------------------------------------

app = FastAPI(title="A2A Job Application Assistant")
orchestrator = Orchestrator()


class GenerateRequest(BaseModel):
    jd: str
    resume_path: str
    outputs: List[str] = Field(
        default_factory=lambda: [
            "fit_analysis",
            "tailored_resume",
            "cover_letter",
            "interview_prep",
        ]
    )


@app.on_event("startup")
async def _startup() -> None:
    await orchestrator.initialize()


@app.get("/")
async def root():
    return {
        "name": "A2A Job Application Assistant",
        "agents": list(orchestrator.agent_cards.keys()),
    }


@app.post("/generate")
async def generate(req: GenerateRequest):
    # Input validation
    if not req.jd or not req.jd.strip():
        raise HTTPException(status_code=400, detail="'jd' is required")
    if not req.resume_path.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="'resume_path' must point to a .pdf file")
    resume_path = os.path.expanduser(req.resume_path)
    if not os.path.isfile(resume_path):
        raise HTTPException(status_code=400, detail=f"Resume not found: {resume_path}")

    known_outputs = {"fit_analysis", "tailored_resume", "cover_letter", "interview_prep"}
    outputs = [o for o in req.outputs if o in known_outputs]
    if not outputs:
        raise HTTPException(status_code=400, detail=f"No recognized outputs in {req.outputs}")

    # Step 1: JD Analyzer
    try:
        analyzer_text = await orchestrator._call_agent(
            "jd_analyzer",
            {"jd_input": req.jd, "resume_path": resume_path},
        )
        analyzer = json.loads(analyzer_text)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"JD Analyzer failed: {e}")

    jd_struct = analyzer.get("jd_struct", {})
    resume_struct = analyzer.get("resume_struct", {})
    analysis = analyzer.get("analysis", {})

    # Step 2: Application Writer (skip if nothing else requested)
    writer_outputs = [o for o in outputs if o != "fit_analysis"]
    writer: Dict[str, str] = {}
    if writer_outputs:
        try:
            writer_text = await orchestrator._call_agent(
                "application_writer",
                {
                    "jd_struct": jd_struct,
                    "resume_struct": resume_struct,
                    "analysis": analysis,
                    "requested_outputs": writer_outputs,
                },
            )
            writer = json.loads(writer_text) or {}
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Application Writer failed: {e}")

    bundle: Dict[str, Any] = {
        "jd_struct": jd_struct,
        "resume_struct": resume_struct,
    }
    if "fit_analysis" in outputs:
        bundle["fit_analysis"] = analysis
    for key in ("tailored_resume", "cover_letter", "interview_prep"):
        if key in writer:
            bundle[key] = writer[key]

    return bundle


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
