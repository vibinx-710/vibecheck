import pytest
from app.scraper.resume_parser import (
    extract_skills,
    extract_years_of_experience,
    extract_education_level,
    extract_certifications,
    extract_contact_info,
    detect_domain
)

def test_extract_skills():
    text = "experienced with aws kubernetes docker terraform python"
    skills = extract_skills(text)
    assert "aws" in skills["all_skills"]
    assert "kubernetes" in skills["all_skills"]
    assert "docker" in skills["all_skills"]

def test_extract_skills_by_domain():
    text = "machine learning tensorflow pytorch nlp hugging face"
    skills = extract_skills(text, domain="data_ml_ai")
    assert "data_ml_ai" in skills["by_domain"]
    assert len(skills["primary_domain_skills"]) > 0

def test_extract_years_of_experience():
    text = "5 years of experience in devops"
    years = extract_years_of_experience(text)
    assert years == 5.0

def test_extract_years_from_range():
    text = "software engineer 2020 - 2024 devops engineer 2024 - present"
    years = extract_years_of_experience(text)
    assert years > 0

def test_extract_education_level():
    text = "bachelor of technology computer science"
    level = extract_education_level(text)
    assert level == 2

def test_extract_certifications():
    text = "aws certified solutions architect cka kubernetes"
    certs = extract_certifications(text)
    assert "aws certified" in certs

def test_extract_contact_info():
    text = "john@example.com linkedin.com/in/john github.com/john"
    contact = extract_contact_info(text)
    assert contact["has_email"] == True
    assert contact["has_linkedin"] == True
    assert contact["has_github"] == True

def test_detect_domain_devops():
    assert detect_domain("DevOps Engineer") == "devops_cloud"

def test_detect_domain_ml():
    assert detect_domain("Machine Learning Engineer") == "data_ml_ai"

def test_detect_domain_security():
    assert detect_domain("Cybersecurity Analyst") == "cybersecurity"
