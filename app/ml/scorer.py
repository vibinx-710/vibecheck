import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

def extract_features(parsed_resume: dict) -> np.ndarray:
    features = [
        parsed_resume.get("years_experience", 0),
        parsed_resume.get("skills_count", 0),
        parsed_resume.get("primary_skills_count", 0),
        parsed_resume.get("education_level", 0),
        parsed_resume.get("certifications_count", 0),
        parsed_resume.get("contact_score", 0),
        parsed_resume.get("word_count", 0) / 100,
        float(parsed_resume.get("has_summary", False)),
        float(parsed_resume.get("has_experience", False)),
        float(parsed_resume.get("has_education", False)),
        float(parsed_resume.get("has_projects", False)),
        float(parsed_resume.get("has_achievements", False)),
        parsed_resume.get("sections_count", 0),
    ]
    return np.array(features).reshape(1, -1)

def generate_training_data(n_samples: int = 1000) -> tuple:
    np.random.seed(42)
    data = []
    labels = []
    cluster_labels = []

    for _ in range(n_samples):
        years_exp = min(np.random.exponential(4), 30)
        skills_count = np.random.poisson(8)
        primary_skills = min(skills_count, np.random.poisson(5))
        education = np.random.choice([0, 1, 2, 3, 4], p=[0.05, 0.10, 0.55, 0.25, 0.05])
        certs = np.random.poisson(1)
        contact = np.random.randint(2, 6)
        word_count = np.random.normal(400, 150) / 100
        has_summary = np.random.choice([0, 1], p=[0.3, 0.7])
        has_exp = np.random.choice([0, 1], p=[0.05, 0.95])
        has_edu = np.random.choice([0, 1], p=[0.1, 0.9])
        has_projects = np.random.choice([0, 1], p=[0.4, 0.6])
        has_achievements = np.random.choice([0, 1], p=[0.5, 0.5])
        sections = sum([has_summary, has_exp, has_edu, has_projects, has_achievements])

        score = (
            min(years_exp * 3, 20) +
            min(skills_count * 1.5, 20) +
            education * 5 +
            min(certs * 5, 15) +
            contact * 1.5 +
            sections * 2 +
            min(word_count * 2, 8) +
            has_projects * 5
        )
        score = min(max(score, 0), 100)

        if years_exp < 1:
            cluster = 0
        elif years_exp < 3:
            cluster = 1
        elif years_exp < 6:
            cluster = 2
        elif years_exp < 12:
            cluster = 3
        else:
            cluster = 4

        row = [years_exp, skills_count, primary_skills, education,
               certs, contact, word_count, has_summary, has_exp,
               has_edu, has_projects, has_achievements, sections]

        data.append(row)
        labels.append(score)
        cluster_labels.append(cluster)

    return np.array(data), np.array(labels), np.array(cluster_labels)

def train_models():
    log.info("Generating training data...")
    X, y_scores, y_clusters = generate_training_data(2000)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scores, test_size=0.2, random_state=42
    )
    score_model = GradientBoostingRegressor(
        n_estimators=200, max_depth=4,
        learning_rate=0.1, random_state=42
    )
    score_model.fit(X_train, y_train)
    y_pred = score_model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_scaled, y_clusters, test_size=0.2, random_state=42
    )
    career_model = RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=42
    )
    career_model.fit(X_train_c, y_train_c)
    y_pred_c = career_model.predict(X_test_c)
    acc = accuracy_score(y_test_c, y_pred_c)

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans.fit(X_scaled)

    joblib.dump(score_model, MODELS_DIR / "score_model.pkl")
    joblib.dump(career_model, MODELS_DIR / "career_model.pkl")
    joblib.dump(kmeans, MODELS_DIR / "kmeans_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

    log.info(f"Models saved. RMSE: {rmse:.2f}, Career Accuracy: {acc:.4f}")
    return {"score_rmse": rmse, "career_accuracy": acc}

def load_models() -> dict:
    models = {}
    try:
        models["scorer"] = joblib.load(MODELS_DIR / "score_model.pkl")
        models["career"] = joblib.load(MODELS_DIR / "career_model.pkl")
        models["kmeans"] = joblib.load(MODELS_DIR / "kmeans_model.pkl")
        models["scaler"] = joblib.load(MODELS_DIR / "scaler.pkl")
        log.info("All models loaded")
    except FileNotFoundError:
        log.warning("Models not found — training now...")
        train_models()
        return load_models()
    return models

CAREER_STAGES = {
    0: "Student / Entry Level",
    1: "Junior",
    2: "Mid Level",
    3: "Senior",
    4: "Lead / Principal"
}

def score_resume(parsed_resume: dict, models: dict) -> dict:
    features = extract_features(parsed_resume)
    features_scaled = models["scaler"].transform(features)

    raw_score = models["scorer"].predict(features_scaled)[0]
    profile_score = round(float(np.clip(raw_score, 0, 100)), 1)

    career_stage_id = int(models["career"].predict(features_scaled)[0])
    career_stage = CAREER_STAGES.get(career_stage_id, "Mid Level")

    cluster_id = int(models["kmeans"].predict(features_scaled)[0])

    years_exp = parsed_resume.get("years_experience", 0)
    skills_count = parsed_resume.get("skills_count", 0)
    education_level = parsed_resume.get("education_level", 0)
    certs_count = parsed_resume.get("certifications_count", 0)
    sections_count = parsed_resume.get("sections_count", 0)

    breakdown = {
        "experience_score": round(min(years_exp * 3, 20), 1),
        "skills_score": round(min(skills_count * 1.5, 20), 1),
        "education_score": round(education_level * 5, 1),
        "certifications_score": round(min(certs_count * 5, 15), 1),
        "completeness_score": round(sections_count * 2, 1),
    }

    return {
        "profile_score": profile_score,
        "career_stage": career_stage,
        "career_stage_id": career_stage_id,
        "cluster_id": cluster_id,
        "score_breakdown": breakdown,
        "grade": get_grade(profile_score)
    }

def get_grade(score: float) -> str:
    if score >= 85: return "A"
    elif score >= 70: return "B"
    elif score >= 55: return "C"
    elif score >= 40: return "D"
    else: return "F"
