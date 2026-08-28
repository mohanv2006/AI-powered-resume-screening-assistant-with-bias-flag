# Antigravity: Enterprise AI Resume Screening & Bias Mitigation Assistant

An enterprise-grade, production-hardened AI resume screening system designed to eliminate algorithmic and human cognitive bias while defending against adversarial prompt injections, invisible white-text, and candidate spoofing.

---

## 🌟 Core System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                 FASTAPI REST & WEBSOCKET GATEWAY            │
├─────────────────────────────────────────────────────────────┤
│ 1. Ingestion & Security Pipeline                            │
│    ├─ Multi-Modal PDF Canvas Sanitizer (RGB ΔE, zero-width) │
│    ├─ Dual-Tier Prompt Injection Guardrails                 │
│    ├─ Deterministic Pydantic Schema Isolation               │
│    └─ Cryptographic HMAC-SHA256 Adversarial Canary Tokens   │
├─────────────────────────────────────────────────────────────┤
│ 2. Semantic Matching & Algorithmic Debiasing (Module 1)     │
│    ├─ Dense Representation Embeddings (MPNet / BGE)         │
│    ├─ Closed-Form LDA & Ridge Demographic Probe Auditor     │
│    ├─ Domain Adversarial Neural Network (DANN + GRL)        │
│    └─ Iterative Nullspace Projection (INLP: Z_deb = P_⊥ Z)  │
├─────────────────────────────────────────────────────────────┤
│ 3. Non-Linear Career Trajectory & Velocity (Module 2)       │
│    ├─ Competency Directed Acyclic Graph (DAG)               │
│    ├─ Skill Acquisition Velocity Index (V_skill)            │
│    ├─ Contextual Gap Categorizer (Caregiving, Military)     │
│    └─ Role Sensitivity Matrix Configuration                 │
├─────────────────────────────────────────────────────────────┤
│ 4. Recruiter Confirmation Bias & Override Monitor (Module 4)│
│    ├─ Longitudinal Disparate Override Ratio (DOR_r) Monitor │
│    ├─ Staged Unmasking (Pre-Interview Anonymization)        │
│    ├─ Mandatory Objective Rubric Friction Gates             │
│    └─ Automated Calibration Training Assigner               │
├─────────────────────────────────────────────────────────────┤
│ 5. Conversational Multilingual Voice Assistant (Module 5)   │
│    ├─ Streaming Speech-to-Text (STT) Query Intent Parser    │
│    ├─ Low-Latency Neural TTS (<500ms TTL)                   │
│    ├─ Multilingual Localization (EN, ES, FR, DE, TA)        │
│    └─ WCAG 2.1 AA Compliant Auditory Earcons & Cues         │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start Guide

### 1. Environment Setup
```powershell
# Clone / navigate to workspace
cd "d:\AI resume screening hack pro"

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Unified Test Suite
```powershell
python -m pytest tests -v
```

### 3. Launch the Production FastAPI Application
```powershell
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```
* **Interactive Web Dashboard:** `http://localhost:8000/`
* **Swagger OpenAPI Documentation:** `http://localhost:8000/docs`
* **Kubernetes Health Check:** `http://localhost:8000/healthz`

---

## 📊 Mathematical Foundations

### 1. Adversarial Debiasing Minimax Loss (DANN)
$$\mathcal{L} = \mathcal{L}_{\text{task}}(f(Z), y) - \lambda(p) \cdot \mathcal{L}_{\text{adversary}}(g(\text{GRL}(Z)), a)$$
$$\lambda(p) = \frac{2}{1 + e^{-10p}} - 1$$

### 2. Iterative Nullspace Projection (INLP)
$$P_{\perp} = \prod_{i=1}^k \left(I - \frac{w_i w_i^T}{\|w_i\|^2}\right), \quad Z_{\text{debiased}} = P_{\perp} Z$$

### 3. Skill Acquisition Velocity Index
$$V_{\text{skill}} = \sum_{i \in \text{Skills}} w_i \cdot \text{RecencyWeight}(t_i) \cdot \text{ComplexityLevel}(s_i)$$
$$\text{RecencyWeight}(t) = 2^{-\frac{\Delta t - \text{SuppressedGaps}}{t_{1/2}}}$$

### 4. Disparate Override Ratio (DOR)
$$\text{DOR}_r = \frac{P(\text{Override Reject} \mid \text{Flagged Group})}{P(\text{Override Reject} \mid \text{Majority Group})}$$

---

## 🛡️ Regulatory Compliance Dossiers
- [EEOC Compliance & Four-Fifths AIR](docs/compliance/EEOC_COMPLIANCE.md)
- [EU AI Act High-Risk AI System Documentation](docs/compliance/EU_AI_ACT.md)
- [GDPR Article 22 & Data Protection Impact Assessment](docs/compliance/GDPR_DPIA.md)
