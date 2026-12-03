# ВАЖНО: без `from __future__ import annotations` — FastAPI разбирает аннотации параметров.
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse

from src.api.schemas import ThresholdsUpdate, ZonesUpdate


def _dump(model) -> dict:
    """pydantic v2 (model_dump) и v1 (dict) одинаково."""
    return model.model_dump(exclude_none=True) if hasattr(model, "model_dump") else model.dict(exclude_none=True)


def create_app(service=None, config_path: str | None = None) -> FastAPI:
    """
    service=None  -> при старте сервер сам загрузит конфиг, модели и запустит конвейер.
    service=<obj> -> готовый сервис (тесты подставляют заглушку).
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned = None
        if service is None:
            from src.service import build_service   # ленивый импорт: тяжёлые зависимости

            owned = build_service(config_path)
            owned.start()
            app.state.service = owned
        yield
        if owned is not None:
            owned.stop()

    app = FastAPI(title="Industrial Vision API", version="1.0", lifespan=lifespan)
    if service is not None:
        app.state.service = service

    def svc(request: Request):
        return request.app.state.service

    def pipe(request: Request):
        """Конвейер; если модели не загрузились — честный 503, а не 500."""
        pipeline = svc(request).pipeline
        if pipeline is None:
            raise HTTPException(status_code=503, detail="Pipeline is not loaded (см. /status)")
        return pipeline

    # ---------- состояние ----------

    @app.get("/health")
    def health(request: Request):
        """Живость самого API (камера и модели — в /status)."""
        return {"status": "ok", "uptime_sec": svc(request).state.snapshot()["uptime_sec"]}

    @app.get("/status")
    def status(request: Request):
        return svc(request).state.snapshot()

    @app.get("/cameras")
    def cameras(request: Request):
        return svc(request).state.cameras()

    @app.get("/metrics")
    def metrics(request: Request):
        service_ = svc(request)
        data = service_.state.metrics()
        data["storage"] = {
            "disk_mb": service_.storage.disk_usage_mb(),
            "events_by_status": service_.storage.count_by_status(),
        }
        return data

    # ---------- события ----------

    @app.get("/events")
    def list_events(
        request: Request,
        limit: int = Query(50, ge=1, le=500),
        event_type: str | None = None,
        status: str | None = Query(None, description="new | delivered"),
        since: str | None = Query(None, description="ISO-время, например 2026-11-22T10:00:00+00:00"),
    ):
        return svc(request).storage.list_events(
            limit=limit, event_type=event_type, status=status, since=since
        )

    @app.get("/events/{event_id}")
    def event_by_id(event_id: str, request: Request):
        event = svc(request).storage.get_event(event_id)
        if event is None:
            raise HTTPException(status_code=404, detail="Event not found")
        return event

    @app.get("/events/{event_id}/snapshot")
    def event_snapshot(event_id: str, request: Request):
        path = svc(request).storage.snapshot_path(event_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Snapshot not found")
        return FileResponse(str(path), media_type="image/jpeg")

    @app.post("/events/{event_id}/ack")
    def ack_event(event_id: str, request: Request):
        """Внешняя система подтверждает получение: status new -> delivered."""
        event = svc(request).storage.mark_status(event_id, "delivered")
        if event is None:
            raise HTTPException(status_code=404, detail="Event not found")
        return event

    # ---------- конфигурация ----------

    @app.get("/config/thresholds")
    def get_thresholds(request: Request):
        return pipe(request).get_thresholds()

    @app.post("/config/thresholds")
    def update_thresholds(update: ThresholdsUpdate, request: Request):
        values = _dump(update)
        if not values:
            raise HTTPException(status_code=400, detail="Передайте хотя бы один порог")
        try:
            return pipe(request).apply_thresholds(values)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.get("/config/zones")
    def get_zones(request: Request):
        return pipe(request).get_zones()

    @app.post("/config/zones")
    def update_zones(update: ZonesUpdate, request: Request):
        try:
            return {"updated": pipe(request).set_zones(update.zones)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    return app


# uvicorn src.api.app:app — модели загрузятся при старте сервера, а не при импорте
app = create_app()
