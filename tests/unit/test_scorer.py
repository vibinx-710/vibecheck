import pytest
import numpy as np
from app.ml.scorer import (
    extract_features, generate_training_data,
    train_models, score_resume, load_models, get_grade
)

@pytest.fixture(scope="module")
def trained_models():
    train_models()
    return load_models()

def test_extract_features():
    resume = {
        "years_experience": 5, "skills_count": 10,
        "primary_skills_count": 7, "education_level": 2,
        "certifications_count": 2, "contact_score": 4,
        "word_count": 500, "has_summary": True,
        "has_experience": True, "has_education": True,
        "has_projects": True, "has_achievements": False,
        "sections_count": 4
    }
    features = extract_features(resume)
    assert features.shape == (1, 13)
    assert features[0][0] == 5

def test_generate_training_data():
    X, y_scores, y_clusters = generate_training_data(100)
    assert X.shape == (100, 13)
    assert all(0 <= s <= 100 for s in y_scores)
    assert all(0 <= c <= 4 for c in y_clusters)

def test_train_models():
    metrics = train_models()
    assert metrics["career_accuracy"] > 0.7
    assert metrics["score_rmse"] < 20

def test_score_resume(trained_models):
    resume = {
        "years_experience": 5, "skills_count": 12,
        "primary_skills_count": 8, "education_level": 2,
        "certifications_count": 2, "contact_score": 4,
        "word_count": 600, "has_summary": True,
        "has_experience": True, "has_education": True,
        "has_projects": True, "has_achievements": True,
        "sections_count": 5
    }
    result = score_resume(resume, trained_models)
    assert 0 <= result["profile_score"] <= 100
    assert result["grade"] in ["A", "B", "C", "D", "F"]
    assert "score_breakdown" in result

def test_get_grade():
    assert get_grade(90) == "A"
    assert get_grade(75) == "B"
    assert get_grade(60) == "C"
    assert get_grade(45) == "D"
    assert get_grade(30) == "F"
