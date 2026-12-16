
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.videos import router as videos_router

app = FastAPI(
    title="Sentinel AI",
    description="AI-powered video threat detection and monitoring platform",
    version="0.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


THREAT_CATEGORIES = [
    "Fighting and violence",
    "Dangerous objects",
    "Suspicious activities",
    "Unauthorized entry",
    "Emergencies",
    "Theft and robbery",
    "Crowd-related threats",
    "Other threats"
]


@app.get("/")
async def home():
    return {
        "application": "Sentinel AI",
        "version": "0.2.0",
        "status": "running",
        "message": "Welcome to Sentinel AI"
    }


@app.get("/api/health")
async def health():
    return {
        "status": "healthy",
        "backend": "running",
        "video_upload_api": "initialized",
        "video_processing_engine": "not initialized",
        "ai_engine": "not initialized",
        "database": "not initialized"
    }


@app.get("/api/system")
async def system_information():
    return {
        "application": "Sentinel AI",
        "platform": "Windows",
        "processing_mode": "offline-first",
        "threat_categories": THREAT_CATEGORIES
    }


app.include_router(videos_router)
