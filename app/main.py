"""FastAPI entrypoint for Case A Bank Account Fraud Detection API."""

import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader

from app.model_service import FraudModelService
from app.schemas import FraudApplicationRequest, HealthResponse, PredictResponse

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "fraud_model.joblib")))
META_PATH = Path(os.getenv("META_PATH", str(BASE_DIR / "models" / "fraud_model_meta.json")))
MODEL_NAME = os.getenv("MODEL_NAME", "fraud-hgb")
MODEL_VERSION = os.getenv("MODEL_VERSION") or None
API_KEY = os.getenv("API_KEY", "fraud-case-a-secret-key-2026")

api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)
model_service = FraudModelService(
    model_path=MODEL_PATH,
    meta_path=META_PATH,
    model_name=MODEL_NAME,
    model_version_override=MODEL_VERSION,
)


def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Validate static x-api-key header."""
    cleaned_key = api_key.strip() if api_key else ""
    if not cleaned_key or not hmac.compare_digest(cleaned_key, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return cleaned_key


@asynccontextmanager
async def lifespan(_app: FastAPI):
    model_service.load()
    yield


app = FastAPI(
    title="Bank Account Fraud Detection API (Case A)",
    description=(
        "REST API untuk deteksi penipuan pembukaan rekening bank (BAF Base, HistGradientBoostingClassifier). "
        "Autentikasi endpoint `/predict` menggunakan static API key pada header `x-api-key`. "
        "Di Swagger UI, klik tombol **Authorize** di kanan atas dan masukkan nilai `x-api-key` terlebih dahulu."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    swagger_ui_parameters={"persistAuthorization": True},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect root path to Swagger OpenAPI documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """Healthcheck endpoint reporting model readiness."""
    return HealthResponse(
        status="ok" if model_service.is_loaded else "error",
        model_name=model_service.model_name,
        model_version=model_service.model_version,
        model_loaded=model_service.is_loaded,
        features_count=len(model_service.features),
        threshold=model_service.threshold,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"],
    summary="Predict account opening fraud probability",
    responses={
        401: {"description": "Invalid or missing x-api-key header"},
        503: {"description": "Model artifact not loaded"},
    },
)
def predict(
    payload: FraudApplicationRequest,
    _api_key: str = Security(verify_api_key),
) -> PredictResponse:
    """Run fraud inference for a single bank account opening application."""
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded",
        )
    result = model_service.predict_one(payload.model_dump())
    return PredictResponse(**result)
