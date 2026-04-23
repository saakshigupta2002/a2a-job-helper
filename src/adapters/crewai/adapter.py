"""CrewAI Application Writer A2A Adapter.

Wraps the CrewAI Application Writer Crew as an A2A-speaking FastAPI service on port 8002.
Accepts a JSON-encoded payload in the A2A message text with:
    jd_struct, resume_struct, analysis, requested_outputs
and returns a JSON-encoded dict of requested artifacts in the A2A response text.
"""

import json
import uuid
from typing import Dict, List, Optional, Any, Union

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

# Import the CrewAI crew
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
from src.subagents.crewai.application_crew import run_crew

# A2A protocol types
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

# Create FastAPI app
app = FastAPI(title="Application Writer A2A Adapter")

# In-memory storage for tasks
tasks: Dict[str, Task] = {}

# Agent card definition
AGENT_CARD = {
    "name": "Application Writer",
    "description": "A three-role CrewAI crew (Resume Tailor, Cover Letter Writer, Interview Coach) that generates tailored application artifacts from a fit analysis.",
    "url": "http://localhost:8002/",
    "version": "1.0.0",
    "capabilities": {
        "streaming": False,
        "pushNotifications": False,
        "stateTransitionHistory": False
    },
    "defaultInputModes": ["text"],
    "defaultOutputModes": ["text"],
    "skills": [
        {
            "id": "application_generation",
            "name": "Application Artifact Generation",
            "description": "Given a JD + resume + fit analysis, produces a tailored resume, cover letter, and/or interview prep.",
            "tags": ["resume", "cover_letter", "interview"],
            "examples": [
                "Generate tailored_resume, cover_letter, and interview_prep for this JD + resume."
            ]
        }
    ]
}

@app.get("/")
async def get_agent_card():
    """Return the agent card."""
    return AGENT_CARD

@app.post("/messages")
async def handle_message(request: SendMessageRequest):
    """Handle incoming A2A messages."""
    message = request.params.message

    task_id = message.taskId or str(uuid.uuid4())
    context_id = message.contextId or str(uuid.uuid4())

    query = ""
    for part in message.parts:
        if part.type == "text" and part.text:
            query += part.text

    if not query:
        raise HTTPException(status_code=400, detail="No text content in message")

    task = Task(
        id=task_id,
        context_id=context_id,
        status=TaskStatus(state="working")
    )
    tasks[task_id] = task

    try:
        try:
            payload = json.loads(query)
        except json.JSONDecodeError:
            raise ValueError(
                "Application Writer expects a JSON-encoded payload with keys "
                "'jd_struct', 'resume_struct', 'analysis', 'requested_outputs'."
            )

        result = run_crew(payload)
        response = json.dumps(result)

        task.status = TaskStatus(
            state="completed",
            message=Message(
                role="assistant",
                parts=[Part(type="text", text=response)],
                messageId=str(uuid.uuid4()),
                taskId=task_id,
                contextId=context_id
            )
        )

        return SendMessageResponse(
            root=SendMessageSuccessResponse(
                id=request.id,
                result=task
            )
        )
    except Exception as e:
        task.status = TaskStatus(
            state="error",
            message=Message(
                role="assistant",
                parts=[Part(type="text", text=f"Error: {str(e)}")],
                messageId=str(uuid.uuid4()),
                taskId=task_id,
                contextId=context_id
            )
        )

        return SendMessageResponse(
            root=SendMessageSuccessResponse(
                id=request.id,
                result=task
            )
        )

@app.get("/tasks/{task_id}")
async def get_task(task_id: str):
    """Get task status."""
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    return tasks[task_id]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
