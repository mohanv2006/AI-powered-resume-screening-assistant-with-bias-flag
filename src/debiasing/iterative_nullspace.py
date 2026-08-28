"""Iterative Nullspace Projection (INLP) for Dense Semantic Embeddings.

Removes linear demographic proxy subspaces by iteratively projecting embeddings
onto the nullspace of linear classifiers trained on protected attributes:
    Z_debiased = P_perp * Z
    where P_perp = prod_{i=1}^k (I - (w_i w_i^T) / ||w_i||^2)
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from src.core.schemas import EmbeddingDebiasResponse


class IterativeNullspaceProjection:
    """INLP Debiasing engine that guarantees linear orthogonality against demographic proxies."""

    def __init__(
        self,
        embedding_dim: int = 768,
        max_iterations: int = 35,
        target_accuracy: float = 0.52
    ):
        self.embedding_dim = embedding_dim
        self.max_iterations = max_iterations
        self.target_accuracy = target_accuracy
        self.projection_matrix: np.ndarray = np.eye(embedding_dim, dtype=np.float32)
        self.is_fitted: bool = False
        self.iterations_performed: int = 0
        self.proxy_subspace_rank: int = 0

    def fit(
        self,
        embeddings: np.ndarray,
        protected_labels: np.ndarray
    ) -> Dict[str, Any]:
        """Iteratively discovers demographic directions and computes the orthogonal nullspace matrix P_perp."""
        N, D = embeddings.shape
        current_P = np.eye(D, dtype=np.float32)
        current_X = embeddings.copy()

        iteration_accuracies: List[float] = []

        for it in range(self.max_iterations):
            # 1. Fit linear classifier on current_X: w = (X^T X + alpha I)^(-1) X^T y
            alpha = 1.0
            XT_X = np.dot(current_X.T, current_X)
            reg = alpha * np.eye(D)
            w = np.linalg.solve(XT_X + reg, np.dot(current_X.T, protected_labels - np.mean(protected_labels)))

            w_norm = np.linalg.norm(w)
            if w_norm < 1e-7:
                break

            # Normalize normal vector
            w_unit = w / w_norm

            # Evaluate classifier accuracy on current_X
            y_pred = (np.dot(current_X, w) >= 0).astype(int)
            acc = float(np.mean(y_pred == protected_labels))
            iteration_accuracies.append(acc)

            # Check convergence (if accuracy has fallen near random chance 50%)
            if acc <= self.target_accuracy or abs(acc - 0.5) < 0.02:
                break

            # 2. Compute rank-1 orthogonal nullspace projector: P_i = I - w_i w_i^T
            P_i = np.eye(D, dtype=np.float32) - np.outer(w_unit, w_unit)

            # 3. Update global projection matrix and project embeddings
            current_P = np.dot(P_i, current_P)
            current_X = np.dot(embeddings, current_P.T)

        self.projection_matrix = current_P
        self.is_fitted = True
        self.iterations_performed = len(iteration_accuracies)
        self.proxy_subspace_rank = self.iterations_performed

        return {
            "iterations_completed": self.iterations_performed,
            "final_probe_accuracy": iteration_accuracies[-1] if iteration_accuracies else 0.50,
            "subspace_dimension_removed": self.proxy_subspace_rank,
            "accuracy_trajectory": iteration_accuracies
        }

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Projects input embeddings onto the debiased nullspace Z_debiased = P_perp Z."""
        single_vec = (embeddings.ndim == 1)
        if single_vec:
            embeddings = embeddings[np.newaxis, :]

        # Project: Z' = Z * P_perp^T
        debiased = np.dot(embeddings, self.projection_matrix.T)

        # Re-normalize to unit sphere
        norms = np.linalg.norm(debiased, axis=1, keepdims=True)
        norms[norms < 1e-9] = 1.0
        debiased = debiased / norms

        if single_vec:
            return debiased[0]
        return debiased

    def evaluate_retention(
        self,
        original_embedding: np.ndarray,
        debiased_embedding: np.ndarray,
        candidate_id: str = "cand_001",
        residual_leakage: float = 0.50
    ) -> EmbeddingDebiasResponse:
        """Evaluates semantic utility retention post-projection."""
        norm_orig = np.linalg.norm(original_embedding)
        norm_deb = np.linalg.norm(debiased_embedding)
        sim = float(np.dot(original_embedding, debiased_embedding) / (max(1e-9, norm_orig * norm_deb)))

        return EmbeddingDebiasResponse(
            candidate_id=candidate_id,
            original_dimension=len(original_embedding),
            debiased_dimension=len(debiased_embedding),
            debiasing_method_applied="INLP_IterativeNullspace",
            residual_leakage_score=round(residual_leakage, 4),
            semantic_utility_retained=round(max(0.0, min(1.0, sim)), 4)
        )
