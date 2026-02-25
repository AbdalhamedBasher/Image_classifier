"""
RadiologyAI - FastAPI Application
Medical image classifier agent to assist radiologists with chest X-ray diagnosis.
"""

import os
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# Global instances (initialized on startup)
classifier = None
rag_engine = None
report_generator = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize ML models and RAG engine on startup."""
    global classifier, rag_engine, report_generator

    print("\n" + "=" * 60)
    print("  RadiologyAI — Starting Up")
    print("=" * 60)

    # Load .env file if it exists
    env_file = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_file):
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip()

    # Initialize components
    from classifier import ChestXRayClassifier
    from rag_engine import MedicalRAGEngine
    from report_generator import ReportGenerator

    print("\n[1/3] Loading chest X-ray classifier...")
    classifier = ChestXRayClassifier()

    print("\n[2/3] Initializing medical knowledge base...")
    rag_engine = MedicalRAGEngine()

    print("\n[3/3] Setting up report generator...")
    report_generator = ReportGenerator()

    print("\n" + "=" * 60)
    print("  RadiologyAI — Ready!")
    print("  Open http://localhost:8000 in your browser")
    print("=" * 60 + "\n")

    yield

    print("\nRadiologyAI shutting down...")


# Create FastAPI app
app = FastAPI(
    title="RadiologyAI",
    description="AI-powered chest X-ray classifier to assist radiologists with diagnosis",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def serve_frontend():
    """Serve the main web UI."""
    index_path = os.path.join(static_dir, "index.html")
    if not os.path.exists(index_path):
        return JSONResponse(
            {"error": "Frontend not found. Ensure static/index.html exists."},
            status_code=404,
        )
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "classifier_loaded": classifier is not None,
        "rag_ready": rag_engine is not None,
        "report_generator_ready": report_generator is not None,
    }


@app.post("/api/analyze")
async def analyze_image(file: UploadFile = File(...)):
    """
    Analyze a chest X-ray image.
    Returns classification results, RAG context, and diagnostic report.
    """
    if not classifier or not rag_engine or not report_generator:
        raise HTTPException(status_code=503, detail="Models are still loading. Please wait.")

    # Validate file type
    allowed_types = ["image/png", "image/jpeg", "image/jpg", "image/bmp", "image/tiff", "image/webp"]
    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Upload a PNG, JPEG, BMP, TIFF, or WebP image."
        )

    try:
        # Read the uploaded image
        image_bytes = await file.read()

        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded.")

        if len(image_bytes) > 50 * 1024 * 1024:  # 50MB limit
            raise HTTPException(status_code=400, detail="File too large. Maximum 50MB.")

        # Step 1: Classify the image
        classification_results = await asyncio.to_thread(
            classifier.classify, image_bytes
        )

        # Step 2: Get RAG context for significant findings
        significant_pathologies = list(
            classification_results.get("significant_findings", {}).keys()
        )

        # If no significant findings, query for general normal findings
        if not significant_pathologies:
            significant_pathologies = ["normal chest X-ray", "no significant findings"]

        rag_context = await asyncio.to_thread(
            rag_engine.query, significant_pathologies
        )

        # Step 3: Generate diagnostic report
        report = await report_generator.generate_report(
            classification_results, rag_context, file.filename or "uploaded_image"
        )

        return {
            "success": True,
            "filename": file.filename,
            "classification": classification_results,
            "knowledge_context": rag_context,
            "report": report,
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Analysis error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}. Please try with a different image."
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
