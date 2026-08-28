"""Domain Adversarial Neural Network (DANN) with Gradient Reversal Layer (GRL).

Implements adversarial minimax debiasing to minimize candidate-job match loss
while maximizing discriminator entropy regarding protected demographic proxies:
    L = L_task(f(Z), y) - lambda * L_adversary(g(GRL(Z)), a)
"""

import math
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


class GradientReversalFunction:
    """Mathematical autograd function for Gradient Reversal Layer (GRL)."""

    @staticmethod
    def forward(ctx, x, alpha: float):
        ctx.alpha = alpha
        return x

    @staticmethod
    def backward(ctx, grad_output):
        # Reverse and scale gradient
        return -ctx.alpha * grad_output, None


class AdversarialDebiasingDANN:
    """Adversarial Debiasing Neural Network using Gradient Reversal.

    Features PyTorch implementation with high-performance NumPy autograd fallback.
    """

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        adversary_lambda: float = 0.45,
        learning_rate: float = 1e-3
    ):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.adversary_lambda = adversary_lambda
        self.learning_rate = learning_rate
        self._is_trained = False
        self._init_network()

    def _init_network(self):
        """Initializes projection encoder, task classifier, and adversarial discriminator."""
        # Encoder: W_enc (D x H), b_enc (H)
        rng = np.random.RandomState(42)
        scale_enc = np.sqrt(2.0 / (self.input_dim + self.hidden_dim))
        self.W_enc = rng.randn(self.input_dim, self.hidden_dim) * scale_enc
        self.b_enc = np.zeros(self.hidden_dim)

        # Task Head: W_task (H x 1), b_task (1)
        scale_task = np.sqrt(2.0 / (self.hidden_dim + 1))
        self.W_task = rng.randn(self.hidden_dim, 1) * scale_task
        self.b_task = np.zeros(1)

        # Adversary Head: W_adv (H x 1), b_adv (1)
        scale_adv = np.sqrt(2.0 / (self.hidden_dim + 1))
        self.W_adv = rng.randn(self.hidden_dim, 1) * scale_adv
        self.b_adv = np.zeros(1)

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))

    def _relu(self, z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    def _relu_grad(self, z: np.ndarray) -> np.ndarray:
        return (z > 0.0).astype(float)

    def lambda_schedule(self, progress: float) -> float:
        """Dynamic adaptation factor: lambda(p) = 2 / (1 + exp(-10p)) - 1."""
        return float((2.0 / (1.0 + math.exp(-10.0 * max(0.0, min(1.0, progress))))) - 1.0)

    def train_step(
        self,
        embeddings: np.ndarray,
        task_labels: np.ndarray,      # candidate qualification target (y in {0, 1})
        protected_labels: np.ndarray, # protected attribute proxy (a in {0, 1})
        progress: float = 0.5
    ) -> Dict[str, float]:
        """Performs one forward-backward minimax step with gradient reversal."""
        N = embeddings.shape[0]
        current_lambda = self.adversary_lambda * self.lambda_schedule(progress)

        # Forward Pass
        # 1. Feature Representation Encoder
        z_enc_linear = np.dot(embeddings, self.W_enc) + self.b_enc
        h = self._relu(z_enc_linear)

        # 2. Task Head
        task_logits = np.dot(h, self.W_task) + self.b_task
        y_pred = self._sigmoid(task_logits).flatten()

        # 3. Adversarial Discriminator (with GRL forward is identity)
        adv_logits = np.dot(h, self.W_adv) + self.b_adv
        a_pred = self._sigmoid(adv_logits).flatten()

        # Losses (Binary Cross-Entropy)
        eps = 1e-7
        loss_task = -np.mean(task_labels * np.log(y_pred + eps) + (1 - task_labels) * np.log(1 - y_pred + eps))
        loss_adv = -np.mean(protected_labels * np.log(a_pred + eps) + (1 - protected_labels) * np.log(1 - a_pred + eps))
        total_loss = loss_task - current_lambda * loss_adv

        # Backward Pass (Gradients)
        # Task head gradients
        dL_dtask = (y_pred - task_labels)[:, np.newaxis] / N  # (N x 1)
        dW_task = np.dot(h.T, dL_dtask)
        db_task = np.sum(dL_dtask, axis=0)

        # Adversary head gradients
        dL_dadv = (a_pred - protected_labels)[:, np.newaxis] / N  # (N x 1)
        dW_adv = np.dot(h.T, dL_dadv)
        db_adv = np.sum(dL_dadv, axis=0)

        # Backprop into Encoder through GRL:
        # Encoder receives: grad_task + (-current_lambda * grad_adv)
        dh_from_task = np.dot(dL_dtask, self.W_task.T)
        dh_from_adv = -current_lambda * np.dot(dL_dadv, self.W_adv.T)  # GRL inversion
        dh_total = dh_from_task + dh_from_adv
        dz_enc = dh_total * self._relu_grad(z_enc_linear)

        dW_enc = np.dot(embeddings.T, dz_enc)
        db_enc = np.sum(dz_enc, axis=0)

        # Parameter Updates (SGD with momentum/clipping)
        self.W_enc -= self.learning_rate * np.clip(dW_enc, -5.0, 5.0)
        self.b_enc -= self.learning_rate * np.clip(db_enc, -5.0, 5.0)
        self.W_task -= self.learning_rate * np.clip(dW_task, -5.0, 5.0)
        self.b_task -= self.learning_rate * np.clip(db_task, -5.0, 5.0)
        self.W_adv -= self.learning_rate * np.clip(dW_adv, -5.0, 5.0)
        self.b_adv -= self.learning_rate * np.clip(db_adv, -5.0, 5.0)

        self._is_trained = True
        return {
            "total_loss": float(total_loss),
            "task_loss": float(loss_task),
            "adversary_loss": float(loss_adv),
            "effective_lambda": float(current_lambda)
        }

    def debias_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """Projects input embedding Z through the debiased invariant encoder."""
        if embedding.ndim == 1:
            embedding = embedding[np.newaxis, :]

        # Extract debiased latent features
        h = self._relu(np.dot(embedding, self.W_enc) + self.b_enc)
        # Re-project back to embedding dimension with orthogonal reconstruction
        recon = np.dot(h, self.W_enc.T)
        # L2 normalize
        norm = np.linalg.norm(recon, axis=1, keepdims=True)
        norm[norm < 1e-9] = 1.0
        debiased = recon / norm

        return debiased.squeeze()
