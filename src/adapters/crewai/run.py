#!/usr/bin/env python3
"""Application Writer A2A Adapter Runner."""

import uvicorn
from adapter import app

if __name__ == "__main__":
    print("Starting Application Writer A2A Adapter (CrewAI)")
    print("Agent Card: http://localhost:8002/")
    print("A2A Endpoints: POST /messages, GET /tasks/{task_id}")
    uvicorn.run(app, host="0.0.0.0", port=8002)
