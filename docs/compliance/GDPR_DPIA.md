# GDPR Article 22 & Data Protection Impact Assessment (DPIA)

## 1. Scope & Legal Basis
* **Regulation:** General Data Protection Regulation (Regulation (EU) 2016/679).
* **Scope:** Processing candidate personal data during automated/assisted resume screening.

---

## 2. Article 22: Automated Individual Decision-Making
* **Principle:** Data subjects have the right not to be subject to a decision based solely on automated processing which produces legal or similarly significant effects.
* **Architecture Implementation:**
  1. The system operates strictly as a decision-support and candidate prioritization engine.
  2. A human recruiter remains the final decision-maker.
  3. Staged unmasking prevents premature exposure of protected data while allowing recruiters to review complete qualifications before interview scheduling.

---

## 3. Right to Explanation & Transparency (Articles 13-15)
* Every candidate evaluation is decomposed into additive **SHAP feature attributions** indicating positive and negative score drivers (Skill match, Velocity, Trajectory).
* Candidates may request a transparent summary of the criteria evaluated without exposing proprietary algorithmic weights.

---

## 4. Data Minimization & Privacy by Design (Article 25)
* **PII Redactor:** Strips names, phone numbers, emails, physical addresses, and graduation dates at the earliest point of ingestion.
* **Deterministic Schema Isolation:** Untrusted raw text is parsed into isolated, validated Pydantic JSON schemas, discarding extraneous personal details.
* **Retention Policy:** Resumes are processed in ephemeral memory buffers with no unencrypted persistence of raw documents.
