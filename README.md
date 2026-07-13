# VibeCheck — AI Career Intelligence Platform

AI-powered LinkedIn profile analyzer that scores your profile,
identifies skill gaps, and roasts you into improvement.

## Stack
- FastAPI + Redis + PostgreSQL
- sentence-transformers + scikit-learn + ChromaDB
- Groq (Llama 3.1 70B) + LangChain RAG
- Docker + GitHub Actions + SonarQube

## Live
vibecheck.thevibesclub.in

## Setup
cp .env.example .env
# Add your API keys
pip install -r requirements.txt
uvicorn app.api.main:app --reload
