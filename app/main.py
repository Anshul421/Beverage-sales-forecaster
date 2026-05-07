"""
FastAPI Application — Beverage Sales Forecasting Service.
"""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.api.routes import router

# ── Create FastAPI App ──
app = FastAPI(
    title="Beverage Sales Forecasting API",
    description=(
        "A production-style forecasting service that trains multiple models "
        "(ARIMA, Exponential Smoothing, Prophet, XGBoost) for each US state, "
        "automatically selects the best performing model, and serves "
        "8-week sales predictions via REST API."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS Middleware ──
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount Routes ──
app.include_router(router)


# ── Mount Static Files ──
_static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")


# ── Root Endpoint — Serve Dashboard ──
@app.get("/")
async def root():
    dashboard = os.path.join(_static_dir, "index.html")
    if os.path.exists(dashboard):
        return FileResponse(dashboard)
    return {
        "service": "Beverage Sales Forecasting API",
        "version": "1.0.0",
        "docs": "/docs",
    }
