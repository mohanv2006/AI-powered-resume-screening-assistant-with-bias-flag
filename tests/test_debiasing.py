"""Unit & Mathematical Rigor Tests for Module 1: Latent Debiasing Engine.

Verifies closed-form LDA / Ridge probe leakage detection, DANN minimax adaptation,
and Iterative Nullspace Projection (INLP) algebraic orthogonality.
"""

import pytest
import numpy as np

from src.debiasing.probe_auditor import EmbeddingProbeAuditor
from src.debiasing.adversarial_dann import AdversarialDebiasingDANN
from src.debiasing.iterative_nullspace import IterativeNullspaceProjection
from src.core.schemas import ProtectedAttribute


def test_probe_auditor_detects_leakage():
    auditor = EmbeddingProbeAuditor(leakage_significance_threshold=0.58)
    rng = np.random.RandomState(42)
    N, D = 100, 128

    # Create synthetic embeddings with strong correlation to gender proxy
    embeddings = rng.randn(N, D).astype(np.float32)
    proxy_vector = rng.randn(D).astype(np.float32)
    proxy_vector /= np.linalg.norm(proxy_vector)

    protected_labels = rng.choice([0, 1], size=N)
    # Inject leakage
    embeddings += 0.80 * np.outer(protected_labels, proxy_vector)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    result = auditor.audit_linear_leakage(
        embeddings=embeddings,
        protected_labels=protected_labels,
        attribute_name=ProtectedAttribute.GENDER,
        probe_type="LDA"
    )

    assert result.leakage_score > 0.60
    assert result.leakage_detected is True


def test_inlp_nullspace_orthogonality():
    dim = 64
    inlp = IterativeNullspaceProjection(embedding_dim=dim, max_iterations=20)
    rng = np.random.RandomState(42)
    N = 80

    embeddings = rng.randn(N, dim).astype(np.float32)
    proxy_vector = rng.randn(dim).astype(np.float32)
    proxy_vector /= np.linalg.norm(proxy_vector)

    labels = (np.dot(embeddings, proxy_vector) > 0).astype(int)

    fit_report = inlp.fit(embeddings, labels)
    assert fit_report["iterations_completed"] >= 1
    assert inlp.is_fitted is True

    # Mathematical property 1: Idempotence of projection matrix: P^2 ~= P
    P = inlp.projection_matrix
    P_squared = np.dot(P, P)
    np.testing.assert_allclose(P_squared, P, atol=1e-3)

    # Mathematical property 2: Transform reduces proxy correlation
    debiased = inlp.transform(embeddings)
    dot_products = np.dot(debiased, proxy_vector)
    # Correlation with demographic proxy direction should be significantly diminished
    assert np.mean(np.abs(dot_products)) < np.mean(np.abs(np.dot(embeddings, proxy_vector)))


def test_dann_adversarial_step():
    dann = AdversarialDebiasingDANN(input_dim=64, hidden_dim=32, adversary_lambda=0.45)
    rng = np.random.RandomState(42)
    N = 32

    embeddings = rng.randn(N, 64).astype(np.float32)
    task_labels = rng.choice([0, 1], size=N)
    protected_labels = rng.choice([0, 1], size=N)

    step_info = dann.train_step(
        embeddings=embeddings,
        task_labels=task_labels,
        protected_labels=protected_labels,
        progress=0.5
    )

    assert "total_loss" in step_info
    assert "task_loss" in step_info
    assert "adversary_loss" in step_info
    assert step_info["effective_lambda"] > 0.0

    # Project through debiased encoder
    debiased_sample = dann.debias_embedding(embeddings[0])
    assert debiased_sample.shape == (64,)
    assert np.isclose(np.linalg.norm(debiased_sample), 1.0, atol=1e-3)
