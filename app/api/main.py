import os
import time
import logging
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from dotenv import load_dotenv

from app.scraper.resume_parser import parse_resume
from app.ml.scorer import score_resume, load_models, train_models
from app.ml.skill_matcher import SkillMatcher
from app.rag.pipeline import generate_analysis
from app.api.metrics import (
    TOTAL_ANALYSES, FAILED_ANALYSES,
    ANALYSIS_LATENCY, ACTIVE_ANALYSES, SCORE_HISTOGRAM
)

load_dotenv()
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ─── Global State ─────────────────────────────────────────────
models = {}
skill_matcher = SkillMatcher()

# ─── Rate Limiting ────────────────────────────────────────────
request_counts = {}
RATE_LIMIT = 10

def check_rate_limit(ip: str) -> bool:
    now = time.time()
    if ip not in request_counts:
        request_counts[ip] = []
    request_counts[ip] = [t for t in request_counts[ip] if now - t < 60]
    if len(request_counts[ip]) >= RATE_LIMIT:
        return False
    request_counts[ip].append(now)
    return True


# ─── App Lifecycle ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global models
    log.info("Loading ML models...")
    try:
        models = load_models()
        log.info("ML models loaded successfully")
    except Exception as e:
        log.warning(f"Model load failed: {e} — training now...")
        train_models()
        models = load_models()
    yield
    log.info("Shutting down VibeCheck API")


# ─── FastAPI App ──────────────────────────────────────────────
app = FastAPI(
    title="VibeCheck API",
    description="AI-powered resume analyzer",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

Instrumentator().instrument(app).expose(app)

app.mount("/static", StaticFiles(directory="app/frontend/static"), name="static")
templates = Jinja2Templates(directory="app/frontend/templates")


# ─── Routes ───────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "models_loaded": len(models) > 0,
        "version": "1.0.0"
    }


@app.post("/analyze")
async def analyze_resume(
    request: Request,
    file: UploadFile = File(...),
    target_role: str = Form(...)
):
    # Rate limiting
    client_ip = request.client.host
    if not check_rate_limit(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait 1 minute."
        )

    # File validation
    if not file.filename.endswith('.pdf'):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted"
        )

    content = await file.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="File too large. Maximum size is 5MB"
        )

    if not target_role.strip():
        raise HTTPException(
            status_code=400,
            detail="Target role is required"
        )

    TOTAL_ANALYSES.inc()
    ACTIVE_ANALYSES.inc()
    start_time = time.time()

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            parsed = parse_resume(tmp_path, target_role)
            scores = score_resume(parsed, models)
            skill_analysis = skill_matcher.analyze(parsed)
            ai_analysis = generate_analysis(
                parsed, scores, skill_analysis, target_role
            )

            SCORE_HISTOGRAM.observe(scores["profile_score"])

            result = {
                "target_role": target_role,
                "detected_domain": parsed.get("detected_domain"),
                "profile_score": scores["profile_score"],
                "grade": scores["grade"],
                "career_stage": scores["career_stage"],
                "score_breakdown": scores["score_breakdown"],
                "ats_score": skill_analysis["ats_score"],
                "semantic_score": skill_analysis["semantic_score"],
                "combined_skill_score": skill_analysis["combined_skill_score"],
                "matched_skills": skill_analysis["matched_skills"],
                "missing_skills": skill_analysis["missing_skills"],
                "years_experience": parsed.get("years_experience", 0),
                "skills_found": parsed.get("skills", []),
                "certifications": parsed.get("certifications", []),
                "roast": ai_analysis.get("roast", ""),
                "verdict": ai_analysis.get("verdict", ""),
                "top_gaps": ai_analysis.get("top_gaps", []),
                "action_plan": ai_analysis.get("action_plan", []),
                "encouragement": ai_analysis.get("encouragement", ""),
                "analysis_time": round(time.time() - start_time, 2)
            }

            ANALYSIS_LATENCY.observe(time.time() - start_time)
            return JSONResponse(content=result)

        finally:
            Path(tmp_path).unlink(missing_ok=True)

    except HTTPException:
        raise
    except Exception as e:
        FAILED_ANALYSES.inc()
        log.error(f"Analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    finally:
        ACTIVE_ANALYSES.dec()
