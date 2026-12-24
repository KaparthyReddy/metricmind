"""The model service: numbers in, quantiles out. It has no access to the warehouse, the catalog or the policies."""
import secrets
from datetime import date
from typing import Optional

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from ..config import get_settings
from ..errors import MetricMindError
from .predictors import Predictor, build_local_predictor


class PredictRequest(BaseModel):
    values: list[float] = Field(min_length=28, max_length=2000)
    last_date: date
    horizon: int = Field(ge=1, le=180)
    metric: str = Field(default="series", max_length=64, pattern=r"^[A-Za-z0-9_.\[\]=-]*$")

    @field_validator("values")
    @classmethod
    def _finite_and_non_negative(cls, v: list[float]) -> list[float]:
        arr = np.asarray(v, dtype=float)
        if not np.all(np.isfinite(arr)) or np.any(arr < 0):
            raise ValueError("values must be finite and not negative")
        return v


class PredictResponse(BaseModel):
    point: list[float]
    lower: list[float]
    upper: list[float]
    model: str
    backtest: dict[str, float]
    notes: list[str]


def create_app(predictor: Optional[Predictor] = None, *, api_key: Optional[str] = None) -> FastAPI:
    settings = get_settings()
    predictor = predictor or build_local_predictor(settings)
    key = api_key if api_key is not None else settings.forecast_api_key
    app = FastAPI(title="metricmind forecast service")
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc: RequestValidationError) -> JSONResponse:
        # say which field is wrong and why, but never echo the submitted values back
        detail = [{"loc": [str(x) for x in e.get("loc", ())], "msg": str(e.get("msg", ""))} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    def require_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        if key and not (x_api_key and secrets.compare_digest(x_api_key, key)):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "predictor": predictor.name}

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_key)])
    def predict(req: PredictRequest) -> PredictResponse:
        try:
            p = predictor.predict(np.asarray(req.values, dtype=float), req.last_date, req.horizon, req.metric)
        except MetricMindError as e:
            raise HTTPException(status_code=422, detail=e.message) from e
        return PredictResponse(point=[float(x) for x in p.point], lower=[float(x) for x in p.lower],
                               upper=[float(x) for x in p.upper], model=p.model,
                               backtest={k: float(v) for k, v in p.backtest.items()}, notes=p.notes)

    return app
