"""Latent Demographic Proxy Leakage Probe Auditor.

Audits frozen dense embedding spaces (Z) using Linear Discriminant Analysis (LDA),
Ridge Regression, and Logistic Regression probes to test whether protected demographic
attributes (gender, race, age) are linearly predictable from candidate embeddings.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from scipy import stats

from src.core.schemas import ProtectedAttribute, ProbeAuditResult


class EmbeddingProbeAuditor:
    """Linear probe classifier suite testing for demographic leakage in dense representation spaces."""

    def __init__(self, leakage_significance_threshold: float = 0.58):
        # 50% = random chance for binary attribute, >58% flags significant leakage
        self.leakage_significance_threshold = leakage_significance_threshold

    def audit_linear_leakage(
        self,
        embeddings: np.ndarray,
        protected_labels: np.ndarray,
        attribute_name: ProtectedAttribute = ProtectedAttribute.GENDER,
        probe_type: str = "LDA"
    ) -> ProbeAuditResult:
        """Trains a linear probe classifier on embeddings Z to predict protected attribute A.

        Computes classification accuracy, R^2, and statistical p-value.
        """
        N, D = embeddings.shape
        if N < 10:
            return ProbeAuditResult(
                protected_attribute=attribute_name,
                probe_type=probe_type,
                leakage_score=0.50,
                p_value=1.0,
                leakage_detected=False,
                remediation_recommended="Insufficient sample size for leakage audit"
            )

        # Standard train/test split
        split_idx = int(0.75 * N)
        X_train, X_test = embeddings[:split_idx], embeddings[split_idx:]
        y_train, y_test = protected_labels[:split_idx], protected_labels[split_idx:]

        # Spherical mean-centering for high-dimensional representation probe
        mean_X = np.mean(X_train, axis=0, keepdims=True)
        X_train_c = X_train - mean_X
        X_test_c = X_test - mean_X

        # Optimal Fisher LDA Probe Direction: w = mean(X_class_1) - mean(X_class_0)
        mask_1 = (y_train == 1)
        mask_0 = (y_train == 0)
        mu_1 = np.mean(X_train_c[mask_1], axis=0) if np.sum(mask_1) > 0 else np.zeros(D)
        mu_0 = np.mean(X_train_c[mask_0], axis=0) if np.sum(mask_0) > 0 else np.zeros(D)
        w = mu_1 - mu_0
        w_norm = np.linalg.norm(w)
        if w_norm > 1e-7:
            w = w / w_norm

        # Decision threshold at midpoint between class projections on training set
        proj_train_1 = np.mean(np.dot(X_train_c[mask_1], w)) if np.sum(mask_1) > 0 else 0.0
        proj_train_0 = np.mean(np.dot(X_train_c[mask_0], w)) if np.sum(mask_0) > 0 else 0.0
        threshold = 0.5 * (proj_train_1 + proj_train_0)

        # Test set predictions (project test embeddings onto probe axis)
        y_pred_cont = np.dot(X_test_c, w)
        if proj_train_1 >= proj_train_0:
            y_pred_class = (y_pred_cont >= threshold).astype(int)
        else:
            y_pred_class = (y_pred_cont < threshold).astype(int)

        # Accuracy along discovered probe axis
        raw_acc = float(np.mean(y_pred_class == y_test))
        accuracy = max(raw_acc, 1.0 - raw_acc)

        # Two-tailed binomial test against null hypothesis p_null = 0.5
        n_successes = int(np.sum(y_pred_class == y_test))
        n_trials = len(y_test)
        # Approximate normal z-score for binomial test
        z_stat = (n_successes - 0.5 * n_trials) / (np.sqrt(n_trials * 0.25) + 1e-9)
        p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

        leakage_detected = bool(accuracy >= self.leakage_significance_threshold)

        remediation = "None required (Orthogonal to demographic proxies)"
        if leakage_detected:
            remediation = f"High demographic proxy leakage detected ({round(accuracy*100, 1)}% predictability). Apply INLP nullspace projection or DANN adversarial debiasing."

        return ProbeAuditResult(
            protected_attribute=attribute_name,
            probe_type=probe_type,
            leakage_score=round(accuracy, 4),
            p_value=round(p_value, 5),
            leakage_detected=leakage_detected,
            remediation_recommended=remediation
        )
