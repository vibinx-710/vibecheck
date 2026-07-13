import pdfplumber
import re
import logging
from pathlib import Path

log = logging.getLogger(__name__)

# ─── Skills Database by Domain ────────────────────────────────
SKILLS_BY_DOMAIN = {
    "devops_cloud": [
        "aws", "azure", "gcp", "kubernetes", "docker", "terraform", "ansible",
        "jenkins", "gitlab", "github actions", "argocd", "helm", "prometheus",
        "grafana", "datadog", "splunk", "elk", "linux", "bash", "nginx",
        "istio", "vault", "consul", "packer", "vagrant", "puppet", "chef",
        "cloudformation", "pulumi", "crossplane", "openshift", "rancher"
    ],
    "software_engineering": [
        "python", "java", "javascript", "typescript", "go", "rust", "c++",
        "c#", "ruby", "php", "swift", "kotlin", "scala", "react", "angular",
        "vue", "node.js", "django", "fastapi", "flask", "spring", "express",
        "graphql", "rest api", "grpc", "microservices", "kafka", "rabbitmq",
        "redis", "postgresql", "mongodb", "mysql", "elasticsearch", "git"
    ],
    "data_ml_ai": [
        "machine learning", "deep learning", "nlp", "computer vision",
        "tensorflow", "pytorch", "keras", "scikit-learn", "mlflow", "airflow",
        "spark", "hadoop", "databricks", "snowflake", "dbt", "pandas",
        "numpy", "matplotlib", "tableau", "power bi", "looker", "sql",
        "bigquery", "redshift", "hive", "flink", "ray", "kubeflow",
        "hugging face", "langchain", "openai", "llm", "rag", "vector database"
    ],
    "cybersecurity": [
        "penetration testing", "ethical hacking", "soc", "siem", "ids", "ips",
        "firewall", "vpn", "ssl", "tls", "oauth", "zero trust", "devsecops",
        "owasp", "nist", "iso 27001", "burp suite", "metasploit", "wireshark",
        "nmap", "kali linux", "cissp", "ceh", "oscp", "threat intelligence",
        "incident response", "forensics", "malware analysis", "cryptography"
    ],
    "product_management": [
        "product roadmap", "agile", "scrum", "kanban", "jira", "confluence",
        "user stories", "sprint planning", "okr", "kpi", "a/b testing",
        "product analytics", "user research", "wireframing", "figma",
        "stakeholder management", "go to market", "product strategy",
        "competitive analysis", "customer journey", "mvp", "product discovery"
    ],
    "design_ux": [
        "figma", "sketch", "adobe xd", "invision", "zeplin", "photoshop",
        "illustrator", "after effects", "user research", "usability testing",
        "wireframing", "prototyping", "design systems", "accessibility",
        "responsive design", "interaction design", "information architecture",
        "user journey", "heuristic evaluation", "design thinking"
    ],
    "finance_accounting": [
        "financial modeling", "valuation", "excel", "bloomberg", "python",
        "sql", "tableau", "power bi", "gaap", "ifrs", "cfa", "cpa",
        "risk management", "portfolio management", "derivatives", "equity",
        "fixed income", "investment banking", "private equity", "venture capital",
        "financial analysis", "budgeting", "forecasting", "audit"
    ],
    "marketing": [
        "seo", "sem", "google analytics", "google ads", "facebook ads",
        "content marketing", "email marketing", "social media", "hubspot",
        "salesforce", "crm", "marketing automation", "copywriting",
        "brand strategy", "market research", "growth hacking", "ab testing",
        "conversion optimization", "influencer marketing", "video marketing"
    ],
    "healthcare": [
        "ehr", "emr", "hipaa", "hl7", "fhir", "clinical trials", "icd-10",
        "cpt", "medical coding", "nursing", "patient care", "telemedicine",
        "medical imaging", "pharma", "clinical research", "regulatory affairs",
        "fda", "gcp", "sop", "medical devices", "health informatics"
    ],
    "sales": [
        "salesforce", "crm", "cold calling", "lead generation", "pipeline",
        "negotiation", "account management", "b2b", "b2c", "saas sales",
        "enterprise sales", "solution selling", "quota attainment",
        "sales forecasting", "hubspot", "outreach", "linkedin sales navigator"
    ]
}

# Flatten all skills for general extraction
ALL_SKILLS = []
for domain_skills in SKILLS_BY_DOMAIN.values():
    ALL_SKILLS.extend(domain_skills)
ALL_SKILLS = list(set(ALL_SKILLS))

EDUCATION_LEVELS = {
    "phd": 4, "doctorate": 4,
    "master": 3, "mtech": 3, "mba": 3, "msc": 3, "ms": 3,
    "bachelor": 2, "btech": 2, "bsc": 2, "be": 2, "ba": 2,
    "diploma": 1, "certificate": 1, "bootcamp": 1
}

CERTIFICATIONS = [
    "aws certified", "azure certified", "gcp certified",
    "cka", "ckad", "cks", "terraform associate",
    "pmp", "scrum master", "csm", "safe",
    "cissp", "ceh", "oscp", "comptia",
    "cfa", "cpa", "frm",
    "google analytics", "hubspot certified",
    "salesforce certified", "tableau certified"
]

# Job title to domain mapping
ROLE_DOMAIN_MAP = {
    "devops": "devops_cloud",
    "sre": "devops_cloud",
    "cloud": "devops_cloud",
    "platform engineer": "devops_cloud",
    "infrastructure": "devops_cloud",
    "software engineer": "software_engineering",
    "backend": "software_engineering",
    "frontend": "software_engineering",
    "fullstack": "software_engineering",
    "full stack": "software_engineering",
    "developer": "software_engineering",
    "data scientist": "data_ml_ai",
    "machine learning": "data_ml_ai",
    "ml engineer": "data_ml_ai",
    "data engineer": "data_ml_ai",
    "ai engineer": "data_ml_ai",
    "data analyst": "data_ml_ai",
    "security": "cybersecurity",
    "cybersecurity": "cybersecurity",
    "penetration": "cybersecurity",
    "product manager": "product_management",
    "product owner": "product_management",
    "ux": "design_ux",
    "ui designer": "design_ux",
    "designer": "design_ux",
    "finance": "finance_accounting",
    "analyst": "finance_accounting",
    "investment": "finance_accounting",
    "marketing": "marketing",
    "growth": "marketing",
    "seo": "marketing",
    "nurse": "healthcare",
    "doctor": "healthcare",
    "clinical": "healthcare",
    "sales": "sales",
    "account executive": "sales",
    "business development": "sales"
}


def detect_domain(target_role: str) -> str:
    """Detect which domain the target role belongs to."""
    role_lower = target_role.lower()
    for keyword, domain in ROLE_DOMAIN_MAP.items():
        if keyword in role_lower:
            return domain
    return "software_engineering"  # default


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


def extract_skills(text: str, domain: str = None) -> dict:
    """Extract skills from resume, organized by domain."""
    result = {"all_skills": [], "by_domain": {}}

    for domain_name, skills in SKILLS_BY_DOMAIN.items():
        found = [s for s in skills if s.lower() in text]
        if found:
            result["by_domain"][domain_name] = found
            result["all_skills"].extend(found)

    result["all_skills"] = list(set(result["all_skills"]))

    # Primary domain skills
    if domain and domain in SKILLS_BY_DOMAIN:
        result["primary_domain_skills"] = [
            s for s in SKILLS_BY_DOMAIN[domain] if s.lower() in text
        ]
    else:
        result["primary_domain_skills"] = result["all_skills"]

    return result


def extract_years_of_experience(text: str) -> float:
    """Extract total years of experience."""
    patterns = [
        r'(\d+)\+?\s*years?\s*of\s*experience',
        r'(\d+)\+?\s*years?\s*experience',
        r'experience\s*of\s*(\d+)\+?\s*years?',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))

    year_ranges = re.findall(
        r'(20\d{2})\s*[-–]\s*(20\d{2}|present|current)',
        text, re.IGNORECASE
    )
    if year_ranges:
        total_years = 0
        current_year = 2026
        for start, end in year_ranges:
            end_year = current_year if end.lower() in ['present', 'current'] else int(end)
            total_years += max(0, end_year - int(start))
        return min(total_years, 30)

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
    return [cert for cert in CERTIFICATIONS if cert.lower() in text]


def extract_contact_info(text: str) -> dict:
    """Check for contact information completeness."""
    return {
        "has_email": bool(re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text)),
        "has_phone": bool(re.search(r'[\+\d][\d\s\-\(\)]{9,}', text)),
        "has_linkedin": bool(re.search(r'linkedin\.com', text)),
        "has_github": bool(re.search(r'github\.com', text)),
        "has_portfolio": bool(re.search(r'portfolio|website|blog', text)),
    }


def parse_resume(pdf_path: str, target_role: str = "") -> dict:
    """
    Main function: parse resume PDF and extract all features.
    Returns structured data for ML models.
    """
    text = extract_text_from_pdf(pdf_path)
    domain = detect_domain(target_role)

    skills_data = extract_skills(text, domain)
    years_exp = extract_years_of_experience(text)
    education_level = extract_education_level(text)
    certifications = extract_certifications(text)
    contact_info = extract_contact_info(text)

    word_count = len(text.split())

    has_summary = any(w in text for w in ["summary", "objective", "about", "profile"])
    has_experience = any(w in text for w in ["experience", "employment", "work history"])
    has_education = any(w in text for w in ["education", "qualification", "academic"])
    has_projects = any(w in text for w in ["project", "portfolio", "built", "developed"])
    has_achievements = any(w in text for w in ["achievement", "award", "recognition", "certified"])

    return {
        "raw_text": text,
        "detected_domain": domain,
        "target_role": target_role,
        "skills": skills_data["all_skills"],
        "primary_domain_skills": skills_data["primary_domain_skills"],
        "skills_by_domain": skills_data["by_domain"],
        "skills_count": len(skills_data["all_skills"]),
        "primary_skills_count": len(skills_data["primary_domain_skills"]),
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
