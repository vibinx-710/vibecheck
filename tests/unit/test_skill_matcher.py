import pytest
from app.ml.skill_matcher import SkillMatcher, JOB_REQUIREMENTS

@pytest.fixture
def matcher():
    return SkillMatcher()

def test_ats_score_perfect_match(matcher):
    required = JOB_REQUIREMENTS["devops_cloud"]["required_skills"]
    result = matcher.calculate_ats_score(required, "devops_cloud")
    assert result["ats_score"] == 100.0
    assert len(result["missing_skills"]) == 0

def test_ats_score_no_match(matcher):
    result = matcher.calculate_ats_score([], "devops_cloud")
    assert result["ats_score"] == 0.0

def test_ats_score_partial_match(matcher):
    skills = ["aws", "docker", "kubernetes"]
    result = matcher.calculate_ats_score(skills, "devops_cloud")
    assert 0 < result["ats_score"] < 100
    assert len(result["matched_skills"]) == 3
    assert len(result["missing_skills"]) > 0

def test_missing_skills_returned(matcher):
    result = matcher.calculate_ats_score(["aws"], "devops_cloud")
    assert "kubernetes" in result["missing_skills"] or \
           "docker" in result["missing_skills"]

def test_semantic_similarity(matcher):
    resume_text = """
    Senior DevOps Engineer with 5 years experience in AWS Kubernetes
    Docker Terraform CI/CD pipelines Jenkins monitoring Prometheus Grafana
    """
    score = matcher.calculate_semantic_similarity(resume_text, "devops_cloud")
    assert 0 <= score <= 100
    assert score > 30

def test_analyze_full(matcher):
    parsed_resume = {
        "detected_domain": "devops_cloud",
        "skills": ["aws", "kubernetes", "docker", "terraform"],
        "raw_text": "devops engineer aws kubernetes docker terraform ci/cd"
    }
    result = matcher.analyze(parsed_resume)
    assert "ats_score" in result
    assert "semantic_score" in result
    assert "combined_skill_score" in result
    assert "missing_skills" in result
    assert "matched_skills" in result

def test_unknown_domain_defaults(matcher):
    result = matcher.calculate_ats_score(["python"], "unknown_domain")
    assert result["ats_score"] >= 0
