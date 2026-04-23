#!/usr/bin/env python3
"""JD Analyzer A2A Adapter Runner."""

import uvicorn
from adapter import app

if __name__ == "__main__":
    print("Starting JD Analyzer A2A Adapter (LangGraph)")
    print("Agent Card: http://localhost:8001/")
    print("A2A Endpoints: POST /messages, GET /tasks/{task_id}")
    uvicorn.run(app, host="0.0.0.0", port=8001)
