"""
NeuroRoute FastAPI application entry point.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.core.exceptions import (
    NeuroRouteError,
    neuroroute_exception_handler,
    http_exception_handler,
    generic_exception_handler,
)
from app.database.migrations import init_db
from app.database.base import get_engine

from app.api.routes import health, inference, documents, analytics, models, settings as settings_route

configure_logging()
logger = get_logger(__name__)
app_settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and load ML artifacts on startup."""
    logger.info("NeuroRoute starting up", env=app_settings.app_env)

    # Create all tables
    await init_db()
    logger.info("Database initialized")

    # Seed default model providers
    await _seed_model_providers()

    # Pre-load complexity estimator to warm up sklearn model
    from app.ai.complexity.estimator import get_estimator
    get_estimator()
    logger.info("Complexity estimator loaded")

    yield  # Application runs here

    logger.info("NeuroRoute shutting down")
    engine = get_engine()
    await engine.dispose()


async def _seed_model_providers():
    """Insert default model provider records if they don't exist."""
    from app.database.base import get_session_factory
    from app.models.db_models import ModelProvider
    from sqlalchemy import select
    import uuid

    factory = get_session_factory()
    async with factory() as db:
        result = await db.execute(select(ModelProvider))
        existing = result.scalars().all()
        if existing:
            return

        providers = [
            ModelProvider(
                id=str(uuid.uuid4()),
                provider_name="gemini",
                model_name=app_settings.gemini_model,
                model_type="llm",
                capabilities={"reasoning": True, "code": True, "multimodal": False},
                enabled=app_settings.is_gemini_available,
                configuration={"model": app_settings.gemini_model},
            ),
            ModelProvider(
                id=str(uuid.uuid4()),
                provider_name="ollama",
                model_name=app_settings.ollama_model,
                model_type="llm",
                capabilities={"reasoning": False, "code": True, "multimodal": False},
                enabled=True,
                configuration={"base_url": app_settings.ollama_base_url},
            ),
        ]
        for p in providers:
            db.add(p)
        await db.commit()
        logger.info("Default model providers seeded")


# Rate limiter
limiter = Limiter(key_func=get_remote_address)

# Create FastAPI app
app = FastAPI(
    title="NeuroRoute API",
    description="Self-Optimizing AI Inference Architecture",
    version=app_settings.version,
    lifespan=lifespan,
)

# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[app_settings.frontend_url, "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exception handlers
app.add_exception_handler(NeuroRouteError, neuroroute_exception_handler)
app.add_exception_handler(HTTPException, http_exception_handler)
app.add_exception_handler(Exception, generic_exception_handler)

# Routers
app.include_router(health.router)
app.include_router(inference.router)
app.include_router(documents.router)
app.include_router(analytics.router)
app.include_router(models.router)
app.include_router(settings_route.router)


@app.get("/")
async def root():
    return {
        "service": "NeuroRoute",
        "version": app_settings.version,
        "docs": "/docs",
    }
