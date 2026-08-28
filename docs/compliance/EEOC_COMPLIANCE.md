# EEOC Uniform Guidelines on Employee Selection Procedures (UGESP) Compliance Dossier

## 1. Regulatory Context & Legal Scope
Under Title VII of the Civil Rights Act of 1964 and the EEOC Uniform Guidelines on Employee Selection Procedures (29 C.F.R. Part 1607), employment selection procedures must not result in disparate impact against protected classes (race, color, religion, sex, national origin, age, disability) unless demonstrated to be job-related and consistent with business necessity.

---

## 2. Mathematical Compliance Architecture

### 2.1 The Four-Fifths (80%) Rule & Adverse Impact Ratio (AIR)
The system programmatically computes the Adverse Impact Ratio across candidate cohorts:
$$\text{AIR} = \frac{\text{Selection Rate}_{\text{Protected Group}}}{\text{Selection Rate}_{\text{Majority Group}}}$$
* **Threshold:** Any candidate selection rate resulting in $\text{AIR} < 0.80$ triggers an automated algorithmic disparity flag and halts pipeline progression.
* **Chi-Square Statistical Significance:** Disparity calculations are cross-validated using $2 \times 2$ contingency tables and $\chi^2$ significance tests ($p < 0.05$).

### 2.2 Latent Demographic Leakage Suppression (Module 1)
* Explicit PII masking alone is insufficient under modern disparate impact jurisprudence.
* The system utilizes **Iterative Nullspace Projection (INLP)** and **Domain Adversarial Neural Networks (DANN)** with Gradient Reversal Layers to eliminate latent demographic proxy vectors ($Z_{\text{debiased}} = P_{\perp} Z$).
* Linear probe auditor classifiers continuously certify that $P(\text{Protected Attribute} \mid Z) \approx \text{Random Chance } (50\%)$.

### 2.3 Non-Discriminatory Career Trajectory (Module 2)
* Chronological time-gap penalties are suppressed for protected reasons (caregiving, military service, medical recovery, independent open-source upskilling).
* Skill competency scoring is evaluated via topological DAG progression rather than uninterrupted tenure.

---

## 3. Human Oversight & Downstream Bias Auditing (Module 4)
* **Disparate Override Ratio (DOR):**
  $$\text{DOR}_r = \frac{P(\text{Override Reject} \mid \text{Flagged Group})}{P(\text{Override Reject} \mid \text{Majority Group})}$$
* When recruiters override AI fairness recommendations to reject qualified protected candidates, structured friction gates enforce objective rubric certifications.
* Longitudinal calibration logs track recruiter bias drift over 30, 60, and 90-day intervals.
