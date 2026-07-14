import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import logging
from typing import List

log = logging.getLogger(__name__)

# Job descriptions per role for ATS scoring
JOB_REQUIREMENTS = {
    "devops_cloud": {
        "required_skills": [
            "aws", "azure", "gcp", "kubernetes", "docker", "terraform",
            "ansible", "jenkins", "ci/cd", "linux", "bash", "python",
            "monitoring", "prometheus", "grafana", "git"
        ],
        "description": """Senior DevOps Engineer with expertise in cloud platforms
        AWS Azure GCP, container orchestration Kubernetes Docker, infrastructure
        as code Terraform Ansible, CI/CD pipelines Jenkins GitHub Actions,
        monitoring Prometheus Grafana, Linux bash scripting Python automation"""
    },
    "software_engineering": {
        "required_skills": [
            "python", "java", "javascript", "rest api", "microservices",
            "git", "sql", "docker", "agile", "testing", "react", "node.js"
        ],
        "description": """Software Engineer proficient in programming languages
        Python Java JavaScript TypeScript, REST API GraphQL design, microservices
        architecture, databases SQL PostgreSQL MongoDB, version control Git,
        testing frameworks, agile scrum methodology"""
    },
    "data_ml_ai": {
        "required_skills": [
            "python", "machine learning", "deep learning", "sql", "pandas",
            "numpy", "scikit-learn", "tensorflow", "pytorch", "mlflow",
            "statistics", "data visualization", "spark"
        ],
        "description": """Data Scientist Machine Learning Engineer with Python
        expertise, machine learning deep learning NLP computer vision,
        statistical analysis, data wrangling pandas numpy, ML frameworks
        TensorFlow PyTorch scikit-learn, MLOps MLflow Airflow, SQL databases,
        data visualization Tableau Power BI"""
    },
    "cybersecurity": {
        "required_skills": [
            "penetration testing", "security", "linux", "networking",
            "python", "vulnerability assessment", "incident response",
            "siem", "firewall", "encryption", "cissp", "ethical hacking"
        ],
        "description": """Cybersecurity Engineer with penetration testing
        ethical hacking expertise, security operations SOC SIEM tools,
        vulnerability assessment and management, incident response forensics,
        network security firewall IDS IPS, encryption cryptography,
        security frameworks NIST ISO 27001"""
    },
    "product_management": {
        "required_skills": [
            "product roadmap", "agile", "jira", "user research",
            "stakeholder management", "analytics", "strategy",
            "wireframing", "okr", "go to market"
        ],
        "description": """Product Manager with experience in product strategy
        roadmap planning, agile scrum methodology, user research customer
        discovery, data analytics metrics KPIs OKRs, stakeholder management,
        go-to-market strategy, wireframing prototyping Figma"""
    },
    "design_ux": {
        "required_skills": [
            "figma", "user research", "wireframing", "prototyping",
            "design systems", "usability testing", "adobe xd",
            "interaction design", "accessibility"
        ],
        "description": """UX Designer with Figma Adobe XD expertise,
        user research usability testing, wireframing prototyping,
        design systems component libraries, interaction design,
        accessibility standards, responsive design mobile first"""
    },
    "finance_accounting": {
        "required_skills": [
            "financial modeling", "excel", "sql", "python",
            "accounting", "budgeting", "forecasting", "gaap",
            "financial analysis", "bloomberg"
        ],
        "description": """Finance Analyst with financial modeling valuation
        expertise, Excel advanced skills, Python SQL for data analysis,
        accounting principles GAAP IFRS, budgeting forecasting,
        investment analysis portfolio management, Bloomberg terminal"""
    },
    "marketing": {
        "required_skills": [
            "seo", "google analytics", "content marketing", "social media",
            "email marketing", "crm", "google ads", "copywriting",
            "marketing automation", "ab testing"
        ],
        "description": """Digital Marketing Manager with SEO SEM expertise,
        Google Analytics data analysis, content marketing strategy,
        social media management, email marketing automation,
        CRM Salesforce HubSpot, paid advertising Google Ads Facebook Ads"""
    },
    "healthcare": {
        "required_skills": [
            "clinical", "patient care", "ehr", "hipaa", "medical",
            "healthcare", "clinical trials", "regulatory"
        ],
        "description": """Healthcare Professional with clinical expertise,
        electronic health records EHR EMR systems, HIPAA compliance,
        patient care management, clinical trials research,
        regulatory affairs FDA compliance, medical documentation"""
    },
    "sales": {
        "required_skills": [
            "salesforce", "crm", "negotiation", "lead generation",
            "account management", "b2b", "pipeline", "quota"
        ],
        "description": """Sales Executive with B2B enterprise sales experience,
        CRM Salesforce pipeline management, lead generation prospecting,
        negotiation closing skills, account management customer success,
        quota attainment revenue growth"""
    }
}


class SkillMatcher:
    """
    Matches resume skills against job requirements using:
    1. ATS keyword matching (simple, fast)
    2. Semantic similarity via sentence-transformers (smart)
    """

    def __init__(self):
        self.model = None

    def load_model(self):
        """Load sentence transformer model (lazy loading)."""
        if self.model is None:
            log.info("Loading sentence transformer model...")
            # all-MiniLM-L6-v2 = small but powerful
            # 384 dimensions, fast, good for semantic similarity
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            log.info("Sentence transformer loaded")
        return self.model

    def calculate_ats_score(
        self,
        resume_skills: List[str],
        domain: str
    ) -> dict:
        """
        Calculate ATS (Applicant Tracking System) score.
        Simple keyword matching — what most companies use.
        """
        if domain not in JOB_REQUIREMENTS:
            domain = "software_engineering"

        required = JOB_REQUIREMENTS[domain]["required_skills"]
        resume_skills_lower = [s.lower() for s in resume_skills]

        matched = [s for s in required if s.lower() in resume_skills_lower]
        missing = [s for s in required if s.lower() not in resume_skills_lower]

        ats_score = round((len(matched) / len(required)) * 100, 1) if required else 0

        return {
            "ats_score": ats_score,
            "matched_skills": matched,
            "missing_skills": missing[:10],  # top 10 missing
            "total_required": len(required),
            "total_matched": len(matched)
        }

    def calculate_semantic_similarity(
        self,
        resume_text: str,
        domain: str
    ) -> float:
        """
        Calculate semantic similarity between resume and job description.
        Uses sentence-transformers embeddings + cosine similarity.
        """
        if domain not in JOB_REQUIREMENTS:
            domain = "software_engineering"

        model = self.load_model()
        job_description = JOB_REQUIREMENTS[domain]["description"]

        # Convert text to embeddings (vectors of numbers)
        resume_embedding = model.encode([resume_text[:1000]])  # first 1000 chars
        job_embedding = model.encode([job_description])

        # Cosine similarity: how similar are the two vectors?
        # Returns value between 0 (different) and 1 (identical)
        similarity = cosine_similarity(resume_embedding, job_embedding)[0][0]

        return round(float(similarity) * 100, 1)  # convert to percentage

    def analyze(self, parsed_resume: dict) -> dict:
        """
        Full skill gap analysis combining ATS + semantic similarity.
        """
        domain = parsed_resume.get("detected_domain", "software_engineering")
        resume_skills = parsed_resume.get("skills", [])
        resume_text = parsed_resume.get("raw_text", "")

        # ATS Score
        ats_result = self.calculate_ats_score(resume_skills, domain)

        # Semantic Similarity
        semantic_score = self.calculate_semantic_similarity(resume_text, domain)

        # Combined Score (weighted average)
        combined_score = round(
            (ats_result["ats_score"] * 0.6) + (semantic_score * 0.4), 1
        )

        return {
            "ats_score": ats_result["ats_score"],
            "semantic_score": semantic_score,
            "combined_skill_score": combined_score,
            "matched_skills": ats_result["matched_skills"],
            "missing_skills": ats_result["missing_skills"],
            "total_required": ats_result["total_required"],
            "total_matched": ats_result["total_matched"],
            "domain": domain
        }


# Singleton instance
skill_matcher = SkillMatcher()
