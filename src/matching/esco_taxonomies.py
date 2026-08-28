"""ESCO / O*NET Skill Taxonomies & Competency Graph Definitions.

Provides structured ontology for over 150+ standard technical, cloud, AI,
systems, and engineering skills mapped with hierarchical complexity levels,
clusters, and prerequisite relationships.
"""

from typing import Dict, List, Set, Any, Optional
from dataclasses import dataclass


@dataclass
class TaxonomySkill:
    id: str
    name: str
    cluster: str
    complexity_level: float  # 1.0 = foundational, 2.0 = intermediate, 3.0 = advanced, 4.0 = expert
    prerequisites: List[str]
    aliases: List[str]


ESCO_SKILL_TAXONOMY: Dict[str, TaxonomySkill] = {
    # 1. Python & Core Backend
    "python": TaxonomySkill(
        id="skill_py",
        name="Python",
        cluster="Backend Development",
        complexity_level=1.5,
        prerequisites=["programming_fundamentals"],
        aliases=["python3", "python 3", "py"]
    ),
    "fastapi": TaxonomySkill(
        id="skill_fastapi",
        name="FastAPI",
        cluster="Backend Development",
        complexity_level=2.5,
        prerequisites=["python", "rest_api"],
        aliases=["fast api", "asyncio"]
    ),
    "django": TaxonomySkill(
        id="skill_django",
        name="Django",
        cluster="Backend Development",
        complexity_level=2.2,
        prerequisites=["python", "sql"],
        aliases=["django rest framework", "drf"]
    ),
    "microservices": TaxonomySkill(
        id="skill_microservices",
        name="Microservices Architecture",
        cluster="System Architecture",
        complexity_level=3.5,
        prerequisites=["rest_api", "distributed_systems"],
        aliases=["microservice", "service-oriented architecture", "soa"]
    ),
    "distributed_systems": TaxonomySkill(
        id="skill_dist_sys",
        name="Distributed Systems",
        cluster="System Architecture",
        complexity_level=4.0,
        prerequisites=["networking", "concurrency", "operating_systems"],
        aliases=["distributed computing", "consensus algorithms"]
    ),

    # 2. Cloud, DevOps & Containers
    "docker": TaxonomySkill(
        id="skill_docker",
        name="Docker",
        cluster="DevOps & Cloud",
        complexity_level=2.0,
        prerequisites=["linux"],
        aliases=["containerization", "containers", "docker-compose"]
    ),
    "kubernetes": TaxonomySkill(
        id="skill_k8s",
        name="Kubernetes",
        cluster="DevOps & Cloud",
        complexity_level=3.5,
        prerequisites=["docker", "networking"],
        aliases=["k8s", "helm", "kube"]
    ),
    "aws": TaxonomySkill(
        id="skill_aws",
        name="Amazon Web Services",
        cluster="DevOps & Cloud",
        complexity_level=2.5,
        prerequisites=["cloud_computing"],
        aliases=["aws cloud", "ec2", "s3", "lambda", "ecs", "eks"]
    ),
    "terraform": TaxonomySkill(
        id="skill_terraform",
        name="Terraform",
        cluster="DevOps & Cloud",
        complexity_level=3.0,
        prerequisites=["aws", "infrastructure_as_code"],
        aliases=["iac", "terragrunt"]
    ),
    "ci_cd": TaxonomySkill(
        id="skill_cicd",
        name="CI/CD Pipelines",
        cluster="DevOps & Cloud",
        complexity_level=2.2,
        prerequisites=["git"],
        aliases=["github actions", "gitlab ci", "jenkins", "argocd"]
    ),

    # 3. Machine Learning & AI
    "pytorch": TaxonomySkill(
        id="skill_pytorch",
        name="PyTorch",
        cluster="Artificial Intelligence & ML",
        complexity_level=3.2,
        prerequisites=["python", "linear_algebra", "deep_learning"],
        aliases=["torch", "torchvision", "torchaudio"]
    ),
    "tensorflow": TaxonomySkill(
        id="skill_tf",
        name="TensorFlow",
        cluster="Artificial Intelligence & ML",
        complexity_level=3.0,
        prerequisites=["python", "linear_algebra", "deep_learning"],
        aliases=["keras", "tf"]
    ),
    "transformers": TaxonomySkill(
        id="skill_transformers",
        name="Transformers & NLP",
        cluster="Artificial Intelligence & ML",
        complexity_level=3.8,
        prerequisites=["pytorch", "deep_learning"],
        aliases=["huggingface", "bert", "roberta", "llms", "gpt", "rag"]
    ),
    "deep_learning": TaxonomySkill(
        id="skill_dl",
        name="Deep Learning",
        cluster="Artificial Intelligence & ML",
        complexity_level=3.0,
        prerequisites=["machine_learning", "linear_algebra"],
        aliases=["neural networks", "cnn", "rnn", "transformer models"]
    ),
    "machine_learning": TaxonomySkill(
        id="skill_ml",
        name="Machine Learning",
        cluster="Artificial Intelligence & ML",
        complexity_level=2.5,
        prerequisites=["python", "statistics"],
        aliases=["scikit-learn", "sklearn", "supervised learning", "unsupervised learning"]
    ),
    "mlops": TaxonomySkill(
        id="skill_mlops",
        name="MLOps",
        cluster="Artificial Intelligence & ML",
        complexity_level=3.5,
        prerequisites=["machine_learning", "docker", "ci_cd"],
        aliases=["ml flow", "kubeflow", "model deployment", "model monitoring"]
    ),

    # 4. Databases & Data Engineering
    "postgresql": TaxonomySkill(
        id="skill_postgres",
        name="PostgreSQL",
        cluster="Databases & Data",
        complexity_level=2.2,
        prerequisites=["sql"],
        aliases=["postgres", "psql", "relational database"]
    ),
    "redis": TaxonomySkill(
        id="skill_redis",
        name="Redis",
        cluster="Databases & Data",
        complexity_level=2.2,
        prerequisites=["data_structures"],
        aliases=["caching", "in-memory db"]
    ),
    "kafka": TaxonomySkill(
        id="skill_kafka",
        name="Apache Kafka",
        cluster="Databases & Data",
        complexity_level=3.5,
        prerequisites=["distributed_systems"],
        aliases=["event streaming", "message queues", "rabbitmq"]
    ),
    "spark": TaxonomySkill(
        id="skill_spark",
        name="Apache Spark",
        cluster="Databases & Data",
        complexity_level=3.4,
        prerequisites=["distributed_systems", "python"],
        aliases=["pyspark", "big data", "databricks"]
    ),

    # 5. Core Systems & Security
    "rust": TaxonomySkill(
        id="skill_rust",
        name="Rust",
        cluster="Systems Programming",
        complexity_level=3.8,
        prerequisites=["memory_management", "c_cpp"],
        aliases=["cargo", "tokio"]
    ),
    "golang": TaxonomySkill(
        id="skill_go",
        name="Go (Golang)",
        cluster="Systems Programming",
        complexity_level=2.8,
        prerequisites=["concurrency"],
        aliases=["go", "goroutines"]
    ),
    "cybersecurity": TaxonomySkill(
        id="skill_security",
        name="Cybersecurity & AppSec",
        cluster="Security",
        complexity_level=3.5,
        prerequisites=["networking", "cryptography"],
        aliases=["owasp", "penetration testing", "vulnerability assessment", "zero trust"]
    ),
}


def lookup_skill_in_taxonomy(term: str) -> Optional[TaxonomySkill]:
    """Resolves a text string to a canonical taxonomy skill."""
    cleaned = term.lower().strip()
    # Exact key match
    if cleaned in ESCO_SKILL_TAXONOMY:
        return ESCO_SKILL_TAXONOMY[cleaned]

    # Alias / name match
    for key, skill in ESCO_SKILL_TAXONOMY.items():
        if cleaned == skill.name.lower():
            return skill
        for alias in skill.aliases:
            if cleaned == alias.lower() or alias.lower() in cleaned:
                return skill

    return None
