import pdfplumber
import re
import logging
from pathlib import Path

log = logging.getLogger(__name__)

# Common skills database
TECH_SKILLS = [
    # DevOps & Cloud
    "aws", "azure", "gcp", "kubernetes", "docker", "terraform", "ansible",
    "jenkins", "gitlab", "github actions", "argocd", "helm", "prometheus",
    "grafana", "datadog", "splunk", "elk", "linux", "bash", "python",
    # ML & AI
    "machine learning", "deep learning", "nlp", "tensorflow", "pytorch",
    "scikit-learn", "mlflow", "airflow", "spark", "hadoop", "sql",
    # Development
    "fastapi", "django", "flask", "react", "node.js", "java", "go",
    "rust", "typescript", "javascript", "rest api", "graphql", "mongodb",
    "postgresql", "redis", "kafka", "rabbitmq", "microservices",
    # Soft skills
    "leadership", "communication", "agile", "scrum", "problem solving"
]

EDUCATION_LEVELS = {
    "phd": 4, "doctorate": 4,
    "master": 3, "mtech": 3, "mba": 3, "msc": 3,
    "bachelor": 2, "btech": 2, "bsc": 2, "be": 2,
    "diploma": 1, "certificate": 1
}

CERTIFICATIONS = [
    "aws certified", "azure certified", "gcp certified",
    "cka", "ckad", "cks", "terraform associate",
    "pmp", "scrum master", "cissp", "comptia"
]


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from PDF file."""
    try:
        text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        log.info(f"Extracted {len(text)} characters from PDF")
        return text.lower()
    except Exception as e:
        log.error(f"PDF extraction error: {e}")
        raise


def extract_skills(text: str) -> list:
    """Extract technical skills from resume text."""
    found_skills = []
    for skill in TECH_SKILLS:
        if skill.lower() in text:
            found_skills.append(skill)
    return list(set(found_skills))


def extract_years_of_experience(text: str) -> float:
    """Extract total years of experience from resume text."""
    # Pattern: "X years" or "X+ years"
    patterns = [
        r'(\d+)\+?\s*years?\s*of\s*experience',
        r'(\d+)\+?\s*years?\s*experience',
        r'experience\s*of\s*(\d+)\+?\s*years?',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))

    # Count year ranges in experience section (e.g. 2020-2023)
    year_ranges = re.findall(r'(20\d{2})\s*[-–]\s*(20\d{2}|present|current)', text, re.IGNORECASE)
    if year_ranges:
        total_years = 0
        current_year = 2026
        for start, end in year_ranges:
            end_year = current_year if end.lower() in ['present', 'current'] else int(end)
            total_years += max(0, end_year - int(start))
        return min(total_years, 30)  # cap at 30 years

    return 0.0


def extract_education_level(text: str) -> int:
    """Extract highest education level (1-4 scale)."""
    max_level = 0
    for keyword, level in EDUCATION_LEVELS.items():
        if keyword in text:
            max_level = max(max_level, level)
    return max_level


def extract_certifications(text: str) -> list:
    """Extract professional certifications."""
    found_certs = []
    for cert in CERTIFICATIONS:
        if cert.lower() in text:
            found_certs.append(cert)
    return found_certs


def extract_contact_info(text: str) -> dict:
    """Check for contact information completeness."""
    return {
        "has_email": bool(re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text)),
        "has_phone": bool(re.search(r'[\+\d][\d\s\-\(\)]{9,}', text)),
        "has_linkedin": bool(re.search(r'linkedin\.com', text)),
        "has_github": bool(re.search(r'github\.com', text)),
    }


def parse_resume(pdf_path: str) -> dict:
    """
    Main function: parse resume PDF and extract all features.
    Returns structured data for ML models.
    """
    text = extract_text_from_pdf(pdf_path)

    skills = extract_skills(text)
    years_exp = extract_years_of_experience(text)
    education_level = extract_education_level(text)
    certifications = extract_certifications(text)
    contact_info = extract_contact_info(text)

    # Word count as proxy for resume completeness
    word_count = len(text.split())

    # Section detection
    has_summary = any(word in text for word in ["summary", "objective", "about", "profile"])
    has_experience = any(word in text for word in ["experience", "employment", "work history"])
    has_education = any(word in text for word in ["education", "qualification", "academic"])
    has_projects = any(word in text for word in ["project", "portfolio", "built", "developed"])
    has_achievements = any(word in text for word in ["achievement", "award", "recognition", "certified"])

    result = {
        "raw_text": text,
        "skills": skills,
        "skills_count": len(skills),
        "years_experience": years_exp,
        "education_level": education_level,
        "certifications": certifications,
        "certifications_count": len(certifications),
        "contact_info": contact_info,
        "contact_score": sum(contact_info.values()),
        "word_count": word_count,
        "has_summary": has_summary,
        "has_experience": has_experience,
        "has_education": has_education,
        "has_projects": has_projects,
        "has_achievements": has_achievements,
        "sections_count": sum([
            has_summary, has_experience,
            has_education, has_projects, has_achievements
        ])
    }

    log.info(f"Resume parsed: {len(skills)} skills, {years_exp} years exp, education level {education_level}")
    return result
