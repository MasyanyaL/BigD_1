from pydantic import BaseModel, Field


class ThresholdsUpdate(BaseModel):
    """Тело POST /config/thresholds. Передавайте только то, что меняете."""

    person_confidence: float | None = Field(None, ge=0.0, le=1.0)
    fire_confidence: float | None = Field(None, ge=0.0, le=1.0)
    smoke_confidence: float | None = Field(None, ge=0.0, le=1.0)
    spill_confidence: float | None = Field(None, ge=0.0, le=1.0)


class ZonesUpdate(BaseModel):
    """Тело POST /config/zones: полигоны в нормированных координатах [0..1]."""

    zones: dict[str, list[list[float]]]
