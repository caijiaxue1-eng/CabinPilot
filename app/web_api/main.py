"""Run locally: python -m uvicorn app.web_api.main:app --host 127.0.0.1 --port 8000"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app.services import amap
from app.services.contracts import SERVICE_INPUTS, ServiceName
from app.services.gateway import execute_service
from app.services.providers import ProviderError
from app.web_api.service import WebService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class ManualPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str
    value: str | int | float | bool


class ChatBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: Identifier | None = None
    thread_id: Identifier = "web-demo"
    message: str = Field(min_length=1, max_length=1500)


class ServiceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service: ServiceName
    args: dict = Field(default_factory=dict)


def create_app(mode: str | None = None) -> FastAPI:
    app = FastAPI(title="CabinPilot API", version="0.1.0",
                  description="本机模拟驾驶及智能座舱 Agent 接口；无外部认证，请勿暴露公网。")
    default_user_id = os.getenv("CABINPILOT_USER_ID", "").strip() or "demo-user"
    if len(default_user_id) > 80:
        raise ValueError("CABINPILOT_USER_ID must contain no more than 80 characters")
    app.state.service = WebService(mode or os.getenv("CABINPILOT_WEB_MODE", "demo"))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=False,
        allow_methods=["GET", "PATCH", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    def health():
        return {"ok": True, "mode": app.state.service.mode, "user_id": default_user_id}

    @app.get("/api/meta")
    def meta():
        return {"mode": app.state.service.mode,
                "shared_simulator": app.state.service.mode == "real",
                "simulation_only": True,
                "notice": "演示模式是确定性规则引擎，不是 LLM。真实模式使用已有 LangGraph 和车辆模拟器。"}

    @app.get("/api/vehicle/state")
    def state():
        return {"state": app.state.service.state()}

    @app.patch("/api/vehicle/state")
    def manual_control(body: ManualPatch):
        try:
            return app.state.service.control(body.field, body.value)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"模拟器操作异常：{type(exc).__name__}") from exc

    @app.post("/api/chat")
    def chat(body: ChatBody):
        try:
            return app.state.service.chat(body.message, body.user_id or default_user_id, body.thread_id)
        except Exception as exc:
            # Do not expose Authorization, API keys, or upstream response bodies.
            name = type(exc).__name__
            status = 503 if "RateLimit" in name or "Connection" in name else 502
            raise HTTPException(status_code=status, detail=f"Agent 调用失败（{name}），本次没有自动切换到演示模式。") from exc

    @app.get("/api/events")
    def events():
        return {"events": app.state.service.events()}

    @app.post("/api/services")
    def query_service(body: ServiceBody):
        try:
            args = SERVICE_INPUTS[body.service].model_validate(body.args)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()[0]["msg"]) from exc
        return execute_service(body.service, args)

    @app.get("/api/services/amap/preview")
    def amap_preview(path: Annotated[str, Query(min_length=3, max_length=1200)]):
        if not amap.enabled():
            raise HTTPException(status_code=404, detail="高德地图预览未启用")
        try:
            image, media_type = amap.route_preview(path)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="路线预览的轨迹坐标无效") from exc
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return Response(image, media_type=media_type,
                        headers={"Cache-Control": "private, max-age=300", "X-Content-Type-Options": "nosniff"})

    @app.get("/api/memory/{user_id}")
    def memory(user_id: str):
        if not 1 <= len(user_id) <= 80:
            raise HTTPException(422, detail="无效用户ID")
        try:
            return {"preference": app.state.service.memory(user_id)}
        except Exception as exc:
            raise HTTPException(500, detail=f"读取记忆失败：{type(exc).__name__}") from exc

    @app.get("/api/evaluation/summary")
    def evaluation():
        return app.state.service.evaluation(PROJECT_ROOT)

    return app


app = create_app()
