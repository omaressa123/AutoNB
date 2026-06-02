import os
import json
import nbformat
import pandas as pd
from typing import Dict, Any, List
from modules.ingestor import Ingestor
from modules.auditor import Auditor
from modules.cleaner import Cleaner
from modules.explorer import Explorer
from modules.modeler import Modeler
from modules.assembler import Assembler
from utils import MockRedis
import redis

class Orchestrator:
    def __init__(self, redis_client):
        self.redis = redis_client
        self.fallback_redis = MockRedis()
        self.use_fallback = isinstance(redis_client, MockRedis)
        self.ingestor = Ingestor()
        self.auditor = Auditor()
        self.cleaner = Cleaner()
        self.explorer = Explorer()
        self.modeler = Modeler()
        self.assembler = Assembler()

    async def _get_session_data(self, session_id: str) -> Dict[str, Any]:
        try:
            if self.use_fallback:
                data = await self.fallback_redis.get(f"session:{session_id}")
            else:
                data = await self.redis.get(f"session:{session_id}")
            return json.loads(data) if data else {}
        except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError):
            self.use_fallback = True
            data = await self.fallback_redis.get(f"session:{session_id}")
            return json.loads(data) if data else {}

    async def _save_session_data(self, session_id: str, data: Dict[str, Any]):
        try:
            if self.use_fallback:
                await self.fallback_redis.set(f"session:{session_id}", json.dumps(data), ex=7200)
            else:
                await self.redis.set(f"session:{session_id}", json.dumps(data), ex=7200)
        except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError):
            self.use_fallback = True
            await self.fallback_redis.set(f"session:{session_id}", json.dumps(data), ex=7200)

    async def handle_upload(self, session_id: str, file_path: str) -> Dict[str, Any]:
        """
        Runs the entire AutoNB pipeline automatically:
        Ingest -> Audit -> Clean -> Explore -> Model -> Assemble
        """
        # 1. Ingest
        df, ingest_cells, schema = await self.ingestor.process(file_path)
        
        # 2. Initial Audit
        audit_cells, quality_report = await self.auditor.process(df)
        
        # 3. Automatic Cleaning (Best Practices)
        # We pass a default instruction for the rule-based cleaner
        clean_cells, df_clean, q_after = await self.cleaner.process(df, "Automatic cleaning: Fix missing values and handle outliers.")
        
        # 4. Exploratory Data Analysis
        explorer_cells = await self.explorer.process(df_clean)
        
        # 5. Automatic Modeling (Supervised/Unsupervised)
        modeler_cells = await self.modeler.process(df_clean, session_id)
        
        # 6. Combine all cells
        all_cells = ingest_cells + audit_cells + clean_cells + explorer_cells + modeler_cells
        
        # 7. Store state
        session_data = {
            "session_id": session_id,
            "file_path": file_path,
            "cells": all_cells,
            "quality_history": [quality_report, q_after],
            "schema": schema,
            "current_q": q_after["score"]
        }
        await self._save_session_data(session_id, session_data)
        
        return {
            "session_id": session_id,
            "schema": schema,
            "quality": q_after
        }

    async def get_notebook(self, session_id: str) -> Dict[str, Any]:
        session_data = await self._get_session_data(session_id)
        if not session_data:
            return None
        working_dir = f"temp_uploads/{session_id}"
        return await self.assembler.process(session_data["cells"], working_dir=working_dir)

    async def get_download_path(self, session_id: str) -> str:
        session_data = await self._get_session_data(session_id)
        if not session_data:
            return None
        
        working_dir = f"temp_uploads/{session_id}"
        notebook = await self.assembler.process(session_data["cells"], working_dir=working_dir)
        os.makedirs(working_dir, exist_ok=True)
        file_path = f"{working_dir}/output.ipynb"
        with open(file_path, "w", encoding="utf-8") as f:
            nbformat.write(notebook, f)
        return file_path

    async def purge_session(self, session_id: str):
        if self.use_fallback:
            await self.fallback_redis.delete(f"session:{session_id}")
        else:
            await self.redis.delete(f"session:{session_id}")
            
        import shutil
        temp_dir = f"temp_uploads/{session_id}"
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
