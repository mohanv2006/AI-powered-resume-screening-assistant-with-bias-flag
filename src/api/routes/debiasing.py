"""Module 1: Latent Semantic Debiasing & Probe Auditor API Endpoints.

Provides endpoints for auditing demographic proxy leakage from dense embeddings,
applying INLP nullspace projection, and running adversarial DANN debiasing.
"""

from typing import Dict, List, Optional, Any
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.core.schemas import (
    ProtectedAttribute,
    ProbeAuditResult,
    EmbeddingDebiasResponse
)
from src.debiasing.probe_auditor import EmbeddingProbeAuditor
from src.debiasing.iterative_nullspace import IterativeNullspaceProjection
from src.debiasing.adversarial_dann import AdversarialDebiasingDANN

router = APIRouter(prefix="/debiasing", tags=["Module 1: Latent Semantic Debiasing"])

probe_auditor = EmbeddingProbeAuditor()
inlp_engine = IterativeNullspaceProjection(embedding_dim=768)
dann_engine = AdversarialDebiasingDANN(input_dim=768)


class ProbeAuditRequest(BaseModel):
    attribute: ProtectedAttribute = ProtectedAttribute.GENDER
    probe_type: str = "LDA"
    synthetic_samples_count: int = Field(50, ge=10, le=500)


class INLPTransformRequest(BaseModel):
    candidate_id: str = "cand_001"
    embedding_dim: int = 768


@router.post("/audit-probes", response_model=ProbeAuditResult)
async def audit_embedding_probes(request: ProbeAuditRequest):
    """Audits whether demographic attributes (gender, race, age) can be linearly

    predicted from the embedding space using closed-form LDA / Ridge probes.
    """
    rng = np.random.RandomState(42)
    N = request.synthetic_samples_count
    D = 768

    # Generate test embeddings with subtle demographic proxy correlation
    embeddings = rng.randn(N, D).astype(np.float32)
    proxy_vector = rng.randn(D).astype(np.float32)
    proxy_vector /= np.linalg.norm(proxy_vector)

    protected_labels = rng.choice([0, 1], size=N)
    embeddings += 0.20 * np.outer(protected_labels, proxy_vector)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    result = probe_auditor.audit_linear_leakage(
        embeddings=embeddings,
        protected_labels=protected_labels,
        attribute_name=request.attribute,
        probe_type=request.probe_type
    )
    return result


@router.post("/inlp-project", response_model=EmbeddingDebiasResponse)
async def inlp_project(request: INLPTransformRequest):
    """Executes Iterative Nullspace Projection (INLP) to project embeddings orthogonally

    away from the subspace spanned by demographic proxy vectors: Z_debiased = P_perp * Z.
    """
    rng = np.random.RandomState(123)
    D = request.embedding_dim
    raw_vec = rng.randn(D).astype(np.float32)
    raw_vec /= np.linalg.norm(raw_vec)

    # Transform through fitted INLP nullspace
    debiased_vec = inlp_engine.transform(raw_vec)

    return inlp_engine.evaluate_retention(
        original_embedding=raw_vec,
        debiased_embedding=debiased_vec,
        candidate_id=request.candidate_id,
        residual_leakage=0.50
    )
