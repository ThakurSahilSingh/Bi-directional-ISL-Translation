"""
ISL Translation System — FastAPI Backend Entry Point
"""
from __future__ import annotations

import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.routes import health, sign_to_text, text_to_sign
from app.services.model_service import ModelService

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    colorize=True,
)
logger.add(
    LOG_DIR / "app.log",
    rotation="10 MB",
    retention="7 days",
    level="DEBUG",
    enqueue=True,          # thread-safe async logging
)

# ── Lifespan (replaces deprecated @app.on_event) ─────────────────────────────
model_service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting ISL Translation System …")
    model_service.load_models()
    app.state.model_service = model_service
    logger.info("Models loaded — system ready ✓")
    yield
    # Shutdown
    logger.info("Shutting down ISL Translation System.")


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ISL Translation System",
    description=(
        "Bidirectional Indian Sign Language ↔ Text Translation.\n\n"
        "- **Sign → Text**: POST `/api/sign-to-text` or WebSocket `/api/ws/sign-to-text`\n"
        "- **Text → Sign**: POST `/api/text-to-sign`"
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware ────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every HTTP request with timing."""
    start = time.perf_counter()
    response = await call_next(request)
    duration = (time.perf_counter() - start) * 1000
    logger.debug(f"{request.method} {request.url.path}  → {response.status_code}  ({duration:.1f} ms)")
    return response


# ── Global exception handler ─────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs for details."},
    )


# ── Routers ──────────────────────────────────────────────────────────────────
app.include_router(health.router,        prefix="/api", tags=["Health"])
app.include_router(sign_to_text.router,  prefix="/api", tags=["Sign → Text"])
app.include_router(text_to_sign.router,  prefix="/api", tags=["Text → Sign"])


# ── Serve built React frontend (production mode) ──────────────────────────────
FRONTEND_BUILD = Path(__file__).resolve().parents[2] / "frontend" / "build"
if FRONTEND_BUILD.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_BUILD), html=True), name="frontend")
    logger.info(f"Serving frontend from {FRONTEND_BUILD}")


@app.get("/api")
async def api_root():
    return {
        "message": "ISL Translation System API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }
