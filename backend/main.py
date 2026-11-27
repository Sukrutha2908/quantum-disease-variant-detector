
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core.auth import init_user_db
from backend.routes.auth import router as auth_router
from backend.routes.upload import router as upload_router

app = FastAPI(
    title="Quantum Disease Variant Detector API",
    description="Classical and Quantum Machine Learning Genomic Research Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    init_user_db()


@app.get("/")
def home():
    return {
        "message": "Quantum Disease Variant Detector API",
        "status": "running"
    }


@app.get("/api/health")
def health():
    return {"status": "healthy"}


app.include_router(auth_router)
app.include_router(upload_router)