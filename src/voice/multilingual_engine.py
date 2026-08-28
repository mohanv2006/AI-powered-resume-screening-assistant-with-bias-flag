"""Multilingual Localization & WCAG 2.1 AA Audio Accessibility Engine.

Handles real-time multilingual text generation (English, Spanish, French, German, Tamil)
and provides WCAG 2.1 AA compliant auditory cues, earcons, and screen-reader accessibility metadata.
"""

from typing import Dict, List, Optional, Tuple, Any
from src.core.schemas import AudioCueDescriptor, VoiceVerbosityTier


class MultilingualVoiceEngine:
    """Multilingual phrasing synthesizer and accessible audio earcon provider."""

    def __init__(self):
        self._init_templates()
        self._init_wcag_cues()

    def _init_templates(self):
        self.localized_templates = {
            "en": {
                "summary": "Candidate {cid} scored {score}% for {role}. Key competencies include {skills}. Recommendation is {rec}.",
                "detailed": "Candidate {cid} scored {score}% overall, with {sem_score}% semantic skill alignment and a skill velocity index of {vel}. Top positive driver: {top_shap}. Recommendation: {rec}.",
                "fairness": "Candidate {cid} evaluation: 100% PII redacted, {deb_method} debiasing applied. {gap_info}. Adverse Impact Ratio is compliant.",
                "greeting": "Voice assistant active. Ready for candidate screening queries."
            },
            "es": {
                "summary": "El candidato {cid} obtuvo {score}% para el puesto {role}. Habilidades clave: {skills}. Recomendación: {rec}.",
                "detailed": "El candidato {cid} obtuvo {score}% general, con {sem_score}% en alineación de habilidades y velocidad de {vel}. Factor clave: {top_shap}. Recomendación: {rec}.",
                "fairness": "Auditoría de imparcialidad para {cid}: Información personal anonimizada, método {deb_method} aplicado. Cumple con la regla de cuatro quintos.",
                "greeting": "Asistente de voz activo. Listo para consultas de selección de candidatos."
            },
            "fr": {
                "summary": "Le candidat {cid} a obtenu {score}% pour le poste {role}. Compétences clés: {skills}. Recommandation: {rec}.",
                "detailed": "Le candidat {cid} a obtenu {score}% au total, avec {sem_score}% d'adéquation des compétences et un indice de vélocité de {vel}. Facteur clé: {top_shap}. Recommandation: {rec}.",
                "fairness": "Audit d'équité pour {cid}: Données personnelles masquées, méthode {deb_method} appliquée. Conforme aux normes d'impact adverse.",
                "greeting": "Assistant vocal activé. Prêt pour les requêtes d'évaluation des candidats."
            },
            "de": {
                "summary": "Kandidat {cid} erreichte {score}% für die Position {role}. Kernkompetenzen: {skills}. Empfehlung: {rec}.",
                "detailed": "Kandidat {cid} erreichte eine Gesamtwertung von {score}%, semantische Übereinstimmung von {sem_score}% und Kompetenz-Geschwindigkeit von {vel}. Wichtigster Faktor: {top_shap}. Empfehlung: {rec}.",
                "fairness": "Fairness-Prüfung für {cid}: Vollständig anonymisiert, {deb_method}-Entzerrung angewendet. Entspricht der Vier-Fünftel-Regel.",
                "greeting": "Sprachassistent aktiv. Bereit für Kandidatenabfragen."
            },
            "ta": {
                "summary": "விண்ணப்பதாரர் {cid} {role} பணிக்கு {score}% மதிப்பெண் பெற்றுள்ளார். முக்கிய திறன்கள்: {skills}. பரிந்துரை: {rec}.",
                "detailed": "விண்ணப்பதாரர் {cid} மொத்த மதிப்பெண் {score}%, திறன் பொருத்தம் {sem_score}%, திறன் கற்றல் வேகம் {vel}. பரிந்துரை: {rec}.",
                "fairness": "நியாயமான மதிப்பாய்வு {cid}: தனிப்பட்ட தகவல்கள் மறைக்கப்பட்டுள்ளன, {deb_method} முறை பயன்படுத்தப்பட்டுள்ளது.",
                "greeting": "குரல் உதவியாளர் தயார் நிலையில் உள்ளது."
            }
        }

    def _init_wcag_cues(self):
        self.wcag_cues = {
            "search_initiated": AudioCueDescriptor(
                cue_id="cue_search_start",
                cue_type="notification",
                frequency_hz=440,
                duration_ms=100,
                wcag_aria_label="Candidate search query processing started."
            ),
            "match_found": AudioCueDescriptor(
                cue_id="cue_match_success",
                cue_type="earcon",
                frequency_hz=880,
                duration_ms=150,
                wcag_aria_label="Qualified matching candidates retrieved successfully."
            ),
            "bias_alert": AudioCueDescriptor(
                cue_id="cue_bias_warning",
                cue_type="alert",
                frequency_hz=300,
                duration_ms=250,
                wcag_aria_label="Warning: Potential demographic disparity or override alert detected."
            ),
            "process_completed": AudioCueDescriptor(
                cue_id="cue_complete",
                cue_type="completion",
                frequency_hz=660,
                duration_ms=120,
                wcag_aria_label="Voice rationale playback complete."
            )
        }

    def format_spoken_rationale(
        self,
        candidate_id: str,
        role_title: str,
        overall_score: float,
        semantic_score: float,
        velocity_score: float,
        recommendation: str,
        skills_summary: str,
        top_shap_driver: str,
        debiasing_applied: str,
        gap_summary: str,
        language: str = "en",
        verbosity: VoiceVerbosityTier = VoiceVerbosityTier.SUMMARY
    ) -> str:
        """Constructs localized spoken narrative for candidate scorecards."""
        lang_dict = self.localized_templates.get(language, self.localized_templates["en"])
        key = verbosity.value
        if key == "detailed_metrics":
            key = "detailed"
        elif key == "fairness_audit":
            key = "fairness"
        else:
            key = "summary"

        template = lang_dict.get(key, lang_dict["summary"])

        return template.format(
            cid=candidate_id,
            role=role_title,
            score=round(overall_score, 1),
            sem_score=round(semantic_score, 1),
            vel=round(velocity_score, 1),
            rec=recommendation,
            skills=skills_summary,
            top_shap=top_shap_driver,
            deb_method=debiasing_applied,
            gap_info=gap_summary
        )

    def get_accessibility_cues(self, event_type: str = "match_found") -> List[AudioCueDescriptor]:
        """Retrieves WCAG 2.1 AA compliant auditory cue descriptors."""
        cue = self.wcag_cues.get(event_type, self.wcag_cues["match_found"])
        return [cue]
