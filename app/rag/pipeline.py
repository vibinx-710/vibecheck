import os
import logging
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

# ─── Job Descriptions Database ────────────────────────────────
# Real-world job descriptions per domain
# These are used to give Groq context about what employers want
JOB_DESCRIPTIONS = {
    "devops_cloud": [
        """Senior DevOps Engineer - 5+ years experience with AWS/Azure/GCP,
        Kubernetes cluster management, Terraform IaC, CI/CD pipelines Jenkins/GitLab,
        monitoring Prometheus/Grafana/Datadog, Linux administration, Python/Bash scripting,
        Docker containerization, security best practices DevSecOps""",

        """Platform Engineer - Expertise in Kubernetes EKS/AKS/GKE, Helm charts,
        ArgoCD GitOps, Terraform/Pulumi, service mesh Istio, observability stack,
        SRE principles, SLA/SLO management, incident response, cost optimization""",

        """Cloud Infrastructure Engineer - AWS certified, VPC networking, EKS,
        RDS Aurora, S3, CloudFront, Route53, IAM security, Cost Explorer,
        Terraform modules, Ansible playbooks, GitHub Actions workflows"""
    ],
    "software_engineering": [
        """Senior Software Engineer - Python/Java/Go expertise, microservices architecture,
        REST/GraphQL APIs, PostgreSQL/MongoDB, Redis caching, Kafka messaging,
        Docker/Kubernetes, TDD/BDD, system design, code review, mentoring""",

        """Backend Engineer - Node.js/Python/Java, distributed systems, API design,
        database optimization SQL/NoSQL, message queues, cloud services AWS/GCP,
        performance tuning, security OWASP, CI/CD, agile scrum""",

        """Full Stack Developer - React/Vue frontend, Node.js/Python backend,
        REST APIs, PostgreSQL, Redis, Docker, AWS deployment, TypeScript,
        unit/integration testing, responsive design, git workflows"""
    ],
    "data_ml_ai": [
        """ML Engineer - Python expertise, TensorFlow/PyTorch deep learning,
        MLflow experiment tracking, Airflow pipelines, Spark data processing,
        model deployment FastAPI/BentoML, A/B testing, feature engineering,
        statistics, SQL/BigQuery, Docker/Kubernetes for ML workloads""",

        """Data Scientist - Machine learning algorithms, statistical analysis,
        Python pandas/numpy/scikit-learn, SQL, Tableau/Power BI visualization,
        A/B testing, NLP, computer vision, Jupyter notebooks, storytelling""",

        """AI Engineer - LLM fine-tuning, RAG pipelines, vector databases Pinecone/Weaviate,
        LangChain/LlamaIndex, prompt engineering, OpenAI/Anthropic APIs,
        MLOps practices, model evaluation, responsible AI"""
    ],
    "cybersecurity": [
        """Security Engineer - Penetration testing OWASP, SIEM Splunk/QRadar,
        incident response, vulnerability management, network security, 
        Python scripting, CISSP/CEH certified, cloud security AWS/Azure,
        DevSecOps, threat modeling, forensics""",

        """SOC Analyst - Security monitoring, SIEM tools, threat hunting,
        malware analysis, incident response, MITRE ATT&CK framework,
        network protocols, log analysis, security automation"""
    ],
    "product_management": [
        """Product Manager - Product strategy, roadmap planning, user research,
        agile/scrum, JIRA, data analytics, A/B testing, stakeholder management,
        go-to-market, OKRs, wireframing Figma, SQL for data analysis""",

        """Senior PM - B2B SaaS experience, enterprise product management,
        customer discovery, competitive analysis, pricing strategy,
        cross-functional leadership, revenue growth, NPS improvement"""
    ],
    "design_ux": [
        """UX Designer - Figma/Sketch expertise, user research, usability testing,
        wireframing, prototyping, design systems, accessibility WCAG,
        interaction design, information architecture, Zeplin handoff""",

        """Product Designer - End-to-end product design, user interviews,
        journey mapping, A/B testing, mobile design iOS/Android,
        design thinking, stakeholder presentations, design ops"""
    ],
    "finance_accounting": [
        """Financial Analyst - Financial modeling, DCF valuation, Excel VBA,
        Python for finance, SQL, Bloomberg, PowerPoint, budgeting,
        forecasting, variance analysis, GAAP/IFRS, CFA preferred""",

        """Investment Banking Analyst - M&A, capital markets, pitch decks,
        LBO modeling, comparable company analysis, due diligence,
        PowerPoint, Excel, Bloomberg, deal execution"""
    ],
    "marketing": [
        """Digital Marketing Manager - SEO/SEM, Google Analytics 4, 
        content strategy, social media, email marketing HubSpot/Mailchimp,
        paid advertising Google/Meta Ads, CRM Salesforce, copywriting,
        marketing automation, conversion optimization, A/B testing""",

        """Growth Marketing - User acquisition, retention strategies,
        product-led growth, referral programs, lifecycle marketing,
        data analysis, SQL, Mixpanel/Amplitude, experimentation"""
    ],
    "healthcare": [
        """Healthcare Data Analyst - EHR systems Epic/Cerner, SQL, Python,
        HIPAA compliance, clinical data analysis, HL7/FHIR standards,
        Tableau/Power BI, statistical analysis, ICD-10 coding""",

        """Clinical Research Coordinator - GCP certification, clinical trials,
        FDA regulations, protocol management, patient recruitment,
        data management, regulatory submissions, IRB processes"""
    ],
    "sales": [
        """Enterprise Account Executive - B2B SaaS sales, Salesforce CRM,
        solution selling, negotiation, quota attainment $1M+,
        outbound prospecting, account mapping, C-suite engagement,
        pipeline management, sales forecasting""",

        """Business Development Manager - Partnership development, lead generation,
        HubSpot, LinkedIn Sales Navigator, cold outreach, deal closing,
        market research, revenue growth, account management"""
    ]
}


def get_groq_client() -> Groq:
    """Initialize Groq client."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in environment variables")
    return Groq(api_key=api_key)


def retrieve_job_descriptions(domain: str, n: int = 2) -> str:
    """
    Retrieve relevant job descriptions for the target domain.
    This is the RETRIEVAL step in RAG.
    """
    jds = JOB_DESCRIPTIONS.get(domain, JOB_DESCRIPTIONS["software_engineering"])
    selected = jds[:n]
    return "\n\n".join([f"JD {i+1}: {jd}" for i, jd in enumerate(selected)])


def build_analysis_prompt(
    parsed_resume: dict,
    scores: dict,
    skill_analysis: dict,
    target_role: str
) -> str:
    """
    Build the prompt for Groq.
    This is the AUGMENTATION step in RAG.
    Combines: resume data + job descriptions + ML scores
    """
    domain = parsed_resume.get("detected_domain", "software_engineering")
    job_descriptions = retrieve_job_descriptions(domain)

    prompt = f"""You are VibeCheck AI — a brutally honest but helpful career coach.

## CANDIDATE PROFILE
Target Role: {target_role}
Years of Experience: {parsed_resume.get('years_experience', 0)}
Skills Found: {', '.join(parsed_resume.get('skills', [])[:15])}
Education Level: {parsed_resume.get('education_level', 0)}/4
Certifications: {', '.join(parsed_resume.get('certifications', []))}

## ML ANALYSIS SCORES
Profile Score: {scores.get('profile_score', 0)}/100 (Grade: {scores.get('grade', 'N/A')})
Career Stage: {scores.get('career_stage', 'Unknown')}
ATS Score: {skill_analysis.get('ats_score', 0)}% keyword match
Semantic Match: {skill_analysis.get('semantic_score', 0)}%
Skills Matched: {', '.join(skill_analysis.get('matched_skills', []))}
Skills Missing: {', '.join(skill_analysis.get('missing_skills', [])[:8])}

## REAL JOB MARKET CONTEXT
{job_descriptions}

## YOUR TASK
Provide a response in this EXACT JSON format:
{{
    "roast": "2-3 sentences brutally honest roast of this resume. Be funny but constructive. Reference specific scores and missing skills.",
    "verdict": "One sentence overall verdict.",
    "top_gaps": ["gap1", "gap2", "gap3", "gap4", "gap5"],
    "action_plan": ["action1", "action2", "action3", "action4", "action5"],
    "encouragement": "One motivating sentence to end on a positive note."
}}

Be specific, reference their actual skills and scores. Keep roast funny but professional."""

    return prompt


def generate_analysis(
    parsed_resume: dict,
    scores: dict,
    skill_analysis: dict,
    target_role: str
) -> dict:
    """
    Generate AI analysis using Groq (Llama 3.1 70B).
    This is the GENERATION step in RAG.
    """
    try:
        client = get_groq_client()
        prompt = build_analysis_prompt(
            parsed_resume, scores, skill_analysis, target_role
        )

        log.info(f"Calling Groq API for {target_role} analysis...")

        response = client.chat.completions.create(
            model="llama-3.1-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are VibeCheck AI. Always respond with valid JSON only. No markdown, no backticks."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.7,
            max_tokens=1000
        )

        raw_response = response.choices[0].message.content.strip()
        log.info("Groq response received")

        # Parse JSON response
        import json
        try:
            result = json.loads(raw_response)
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            result = {
                "roast": raw_response[:200],
                "verdict": "Analysis complete.",
                "top_gaps": skill_analysis.get("missing_skills", [])[:5],
                "action_plan": [
                    f"Learn {skill}" for skill in
                    skill_analysis.get("missing_skills", [])[:5]
                ],
                "encouragement": "Keep improving!"
            }

        return result

    except Exception as e:
        log.error(f"Groq API error: {e}")
        return {
            "roast": f"Your resume scored {scores.get('profile_score', 0)}/100. There's room to grow!",
            "verdict": "Analysis completed with limited AI.",
            "top_gaps": skill_analysis.get("missing_skills", [])[:5],
            "action_plan": [
                f"Add {skill} to your skillset"
                for skill in skill_analysis.get("missing_skills", [])[:5]
            ],
            "encouragement": "Every expert was once a beginner. Keep going!"
        }
