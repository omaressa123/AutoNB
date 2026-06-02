import os
import uuid
import json
import asyncio
from typing import List, Optional
import sys
from fastapi import FastAPI, UploadFile, File, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import pandas as pd
import redis.asyncio as redis
from utils import MockRedis

from orchestrator import Orchestrator

app = FastAPI(title="AutoNB API")

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Fix Windows-specific ZMQ warning for notebook execution
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Redis connection for session storage with fallback to MockRedis
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
try:
    redis_client = redis.from_url(REDIS_URL, decode_responses=True)
except Exception as e:
    print(f"Warning: Could not connect to Redis at {REDIS_URL}. Using MockRedis instead.")
    redis_client = MockRedis()

# Orchestrator handles the logic
orchestrator = Orchestrator(redis_client)

@app.post("/api/session/upload")
async def upload_file(response: Response, file: UploadFile = File(...)):
    """
    Upload endpoint that triggers the full automatic pipeline.
    """
    session_id = str(uuid.uuid4())
    response.set_cookie(key="session_id", value=session_id, httponly=True)
    
    # Save file temporarily
    temp_dir = f"temp_uploads/{session_id}"
    os.makedirs(temp_dir, exist_ok=True)
    file_path = os.path.join(temp_dir, file.filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())
    
    # Process upload through orchestrator (triggers full pipeline)
    result = await orchestrator.handle_upload(session_id, file_path)
    return result

@app.get("/api/session/{session_id}/notebook")
async def get_notebook(session_id: str):
    notebook = await orchestrator.get_notebook(session_id)
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook not found")
    return notebook

@app.get("/api/session/{session_id}/download")
async def download_notebook(session_id: str):
    file_path = await orchestrator.get_download_path(session_id)
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    from fastapi.responses import FileResponse
    return FileResponse(
        file_path, 
        filename="AutoNB_Analysis.ipynb", 
        media_type="application/x-ipynb+json"
    )

@app.delete("/api/session/{session_id}")
async def delete_session(session_id: str):
    await orchestrator.purge_session(session_id)
    return {"status": "success"}

# Serve the single-file frontend from the root directory
# We use an absolute path relative to this file to avoid 404 errors
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app.mount("/", StaticFiles(directory=BASE_DIR, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
