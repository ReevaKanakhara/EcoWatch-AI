"""EcoWatch AI backend."""

import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import date

import ee
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from analysis import TooCloudyError, run_analysis
from satellite import PROJECT_ID

MAX_SIDE_KM = 5.0
ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:3000"
).split(",")

log = logging.getLogger("ecowatch")
state = {"earth_engine": False}


@asynccontextmanager
async def lifespan(app):
    try:
        ee.Initialize(project=PROJECT_ID)
        state["earth_engine"] = True
    except Exception:
        log.exception("Earth Engine did not start")
    yield


app = FastAPI(title="EcoWatch AI API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Area(BaseModel):
    west: float = Field(ge=-180, le=180)
    south: float = Field(ge=-80, le=80)
    east: float = Field(ge=-180, le=180)
    north: float = Field(ge=-80, le=80)


class Period(BaseModel):
    start: date
    end: date


class AnalyzeRequest(BaseModel):
    area: Area
    before: Period
    after: Period

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "area": {
                        "west": 92.930,
                        "south": 23.150,
                        "east": 92.950,
                        "north": 23.170,
                    },
                    "before": {"start": "2024-01-01", "end": "2024-03-31"},
                    "after": {"start": "2026-01-01", "end": "2026-03-31"},
                }
            ]
        }
    }


def error(status_code, code, message):
    return JSONResponse(
        status_code=status_code,
        content={"status": "error", "code": code, "message": message},
    )


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    return error(400, "bad_request", "The area or dates are missing or wrong.")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": False,
        "earth_engine_connected": state["earth_engine"],
    }


@app.post("/analyze")
def analyze(body: AnalyzeRequest):
    area = body.area
    if area.west >= area.east or area.south >= area.north:
        return error(400, "bad_request", "The box on the map is not valid.")

    middle = math.radians((area.south + area.north) / 2)
    height_km = (area.north - area.south) * 111.32
    width_km = (area.east - area.west) * 111.32 * math.cos(middle)
    if max(height_km, width_km) > MAX_SIDE_KM:
        return error(400, "area_too_large", "Choose a box up to 5 km x 5 km.")

    before, after = body.before, body.after
    if not (before.start <= before.end < after.start <= after.end):
        return error(
            400,
            "bad_request",
            "Each period must start before it ends, and 'before' must come first.",
        )

    if not state["earth_engine"]:
        return error(
            503, "earth_engine_unavailable", "Satellite service is not available."
        )

    try:
        return run_analysis(
            area.model_dump(),
            (before.start, before.end),
            (after.start, after.end),
        )
    except TooCloudyError:
        return error(
            422,
            "too_cloudy",
            "No clear enough pictures for these dates. Try different dates.",
        )
    except Exception:
        log.exception("Analysis failed")
        return error(
            503,
            "earth_engine_unavailable",
            "The satellite analysis failed. Please try again.",
        )
