import pytest
from unittest.mock import patch, MagicMock
from app.rag.pipeline import (
    retrieve_job_descriptions,
    build_analysis_prompt,
    JOB_DESCRIPTIONS
)

def test_retrieve_job_descriptions_valid_domain():
    jds = retrieve_job_descriptions("devops_cloud", n=2)
    assert "JD 1:" in jds
    assert "JD 2:" in jds
    assert len(jds) > 50

def test_retrieve_job_descriptions_invalid_domain():
    jds = retrieve_job_descriptions("unknown_domain", n=1)
    assert "JD 1:" in jds  # falls back to software_engineering

def test_retrieve_job_descriptions_all_domains():
    for domain in JOB_DESCRIPTIONS.keys():
        jds = retrieve_job_descriptions(domain, n=1)
        assert "JD 1:" in jds

def test_build_analysis_prompt():
    parsed_resume = {
        "detected_domain": "devops_cloud",
        "years_experience": 4.5,
        "skills": ["aws", "kubernetes", "docker"],
        "education_level": 2,
        "certifications": ["aws certified"]
    }
    scores = {
        "profile_score": 72.5,
        "grade": "B",
        "career_stage": "Mid Level"
    }
    skill_analysis = {
        "ats_score": 65.0,
        "semantic_score": 70.0,
        "matched_skills": ["aws", "docker"],
        "missing_skills": ["terraform", "ansible"]
    }
    prompt = build_analysis_prompt(
        parsed_resume, scores, skill_analysis, "DevOps Engineer"
    )
    assert "DevOps Engineer" in prompt
    assert "72.5" in prompt
    assert "aws" in prompt.lower()
    assert "terraform" in prompt.lower()
    assert "JSON" in prompt

def test_prompt_contains_job_descriptions():
    parsed_resume = {
        "detected_domain": "devops_cloud",
        "years_experience": 3,
        "skills": ["aws"],
        "education_level": 2,
        "certifications": []
    }
    prompt = build_analysis_prompt(
        parsed_resume, {}, {}, "DevOps Engineer"
    )
    assert "JD 1:" in prompt
