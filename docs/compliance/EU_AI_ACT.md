# EU AI Act Compliance Dossier (High-Risk AI System - Employment & Recruitment)

## 1. Classification Under the EU AI Act (Regulation (EU) 2024/1689)
Under **Annex III, Point 4(a)** of the EU Artificial Intelligence Act, AI systems intended to be used for recruitment or selection of natural persons, notably for placing targeted job advertisements, screening or filtering applications, and evaluating candidates in the course of interviews or tests, are classified as **High-Risk AI Systems**.

---

## 2. Mandatory High-Risk Compliance Requirements & System Implementation

### Article 9: Risk Management System
* Continuous identification and evaluation of algorithmic discrimination, adversarial prompt injection risks, and recruiter confirmation bias.
* Pre-deployment and post-market testing with adversarial synthetic datasets.

### Article 10: Data & Data Governance
* Candidate datasets are sanitized from explicit PII, demographic proxies, and historical hiring skews.
* High-dimensional embedding spaces are projected through INLP nullspaces to eliminate demographic correlation subspaces.

### Article 11 & Annex IV: Technical Documentation
* Full mathematical formulations of the DANN minimax loss, INLP projection matrices, Skill Velocity indices, and DOR calculations are maintained in this repository.

### Article 12: Record-Keeping & Automated Logging
* Immutable logging of all parsing actions, canvas security scans, canary verifications, AI scoring outputs, and recruiter override justifications.

### Article 13: Transparency & Provision of Information
* Additive SHAP feature scorecards provide human-interpretable rationales explaining exact score drivers.
* Spoken multilingual audio summaries ensure accessibility for diverse recruiting teams.

### Article 14: Human Oversight (Human-in-the-Loop)
* System functions strictly as an assistive screener; final hiring decisions require human action.
* **Friction Gates:** Overriding qualified recommendations requires mandatory non-discriminatory rubric justification.

### Article 15: Accuracy, Robustness & Cybersecurity
* Multi-layer canvas sanitization prevents white-text and micro-text attacks.
* Dual-tier guardrail classifiers intercept imperative prompt injections.
* Cryptographic HMAC canary tokens detect internal execution hijacking.
