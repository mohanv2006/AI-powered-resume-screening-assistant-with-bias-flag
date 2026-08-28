/**
 * Antigravity AI Resume Screening & Bias Mitigation Dashboard Client
 */

document.addEventListener('DOMContentLoaded', () => {
  // Voice Assistant Controls
  const voiceSubmitBtn = document.getElementById('voiceSubmitBtn');
  const voiceQueryInput = document.getElementById('voiceQueryInput');
  const voiceLang = document.getElementById('voiceLang');
  const voiceVerbosity = document.getElementById('voiceVerbosity');
  const voiceAudioContainer = document.getElementById('voiceAudioContainer');
  const spokenRationaleText = document.getElementById('spokenRationaleText');
  const audioPlayer = document.getElementById('audioPlayer');
  const voiceLatencyTag = document.getElementById('voiceLatencyTag');

  // Resume Screening Controls
  const screenForm = document.getElementById('screenForm');
  const resumeFileInput = document.getElementById('resumeFileInput');
  const fileNameDisplay = document.getElementById('fileNameDisplay');
  const jobTitleInput = document.getElementById('jobTitleInput');
  const roleDomainSelect = document.getElementById('roleDomainSelect');
  const reqSkillsInput = document.getElementById('reqSkillsInput');
  const debiasStrategySelect = document.getElementById('debiasStrategySelect');
  const screenBtn = document.getElementById('screenBtn');

  // Hero Card Elements
  const heroMatchScore = document.getElementById('heroMatchScore');
  const heroVelocityScore = document.getElementById('heroVelocityScore');
  const candidateBadge = document.getElementById('candidateBadge');
  const recommendationBadge = document.getElementById('recommendationBadge');
  const scorecardSummary = document.getElementById('scorecardSummary');
  const barSemantic = document.getElementById('barSemantic');
  const textSemantic = document.getElementById('textSemantic');
  const barCore = document.getElementById('barCore');
  const textCore = document.getElementById('textCore');
  const barTrajectory = document.getElementById('barTrajectory');
  const textTrajectory = document.getElementById('textTrajectory');
  const shapBarsContainer = document.getElementById('shapBarsContainer');

  // File Upload Drag & Drop Display
  resumeFileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      fileNameDisplay.textContent = e.target.files[0].name;
      fileNameDisplay.classList.add('text-indigo-400', 'font-medium');
    }
  });

  // Handle Voice Query
  voiceSubmitBtn.addEventListener('click', async () => {
    const query = voiceQueryInput.value.trim();
    if (!query) return;

    voiceSubmitBtn.disabled = true;
    voiceSubmitBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i>';

    try {
      const resp = await fetch('/api/v1/voice/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query_text: query,
          language: voiceLang.value,
          verbosity: voiceVerbosity.value
        })
      });

      if (!resp.ok) throw new Error('Voice query failed');
      const data = await resp.json();

      // Display Rationale & Audio
      spokenRationaleText.textContent = data.spoken_rationale_text;
      voiceLatencyTag.textContent = `${data.response_latency_ms}ms TTL`;
      voiceAudioContainer.classList.remove('hidden');

      if (data.audio_stream_base64) {
        audioPlayer.src = `data:${data.audio_format};base64,${data.audio_stream_base64}`;
        audioPlayer.play().catch(e => console.log('Audio autoplay blocked'));
      }
    } catch (err) {
      console.error(err);
      alert('Error querying voice assistant: ' + err.message);
    } finally {
      voiceSubmitBtn.disabled = false;
      voiceSubmitBtn.innerHTML = '<i class="fa-solid fa-paper-plane"></i>';
    }
  });

  // Handle Resume Screening Submission
  screenForm.addEventListener('submit', async (e) => {
    e.preventDefault();

    screenBtn.disabled = true;
    screenBtn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Processing & Debiasing...';

    try {
      const formData = new FormData();
      if (resumeFileInput.files.length > 0) {
        formData.append('file', resumeFileInput.files[0]);
      } else {
        // Create mock resume payload if no file selected
        const blob = new Blob([
          `Candidate Profile
           Experience: Senior Software Engineer at Tech Corp (2021 - Present).
           Developed backend services using Python, FastAPI, Docker, and Kubernetes on AWS.
           Education: B.S. in Computer Science, State University.
           Career Break: 8 months sabbatical for family caregiving and open-source contributions.`
        ], { type: 'text/plain' });
        formData.append('file', blob, 'resume_sample.txt');
      }

      formData.append('job_title', jobTitleInput.value);
      formData.append('job_domain', roleDomainSelect.value);
      formData.append('required_skills', reqSkillsInput.value);
      formData.append('debiasing_strategy', debiasStrategySelect.value);

      const resp = await fetch('/api/v1/resumes/screen', {
        method: 'POST',
        body: formData
      });

      if (!resp.ok) throw new Error('Screening failed');
      const result = await resp.json();

      const sc = result.evaluation_scorecard;
      const sec = result.security_report;

      // Update Hero Cards
      heroMatchScore.textContent = sc.overall_match_score;
      heroVelocityScore.textContent = sc.skill_velocity_score;
      candidateBadge.textContent = sc.candidate_id;
      recommendationBadge.textContent = sc.recommendation.replace('_', ' ');

      scorecardSummary.textContent = result.candidate_profile.anonymized_summary || "Candidate evaluated successfully with full PII redaction.";

      barSemantic.style.width = `${sc.semantic_skill_score}%`;
      textSemantic.textContent = `${sc.semantic_skill_score}%`;

      barTrajectory.style.width = `${sc.experience_trajectory_score}%`;
      textTrajectory.textContent = `${sc.experience_trajectory_score}`;

      // Update SHAP bars
      shapBarsContainer.innerHTML = '';
      sc.shap_attributions.forEach(attr => {
        const isPos = attr.attribution_value >= 0;
        const colorClass = isPos ? 'text-emerald-400' : 'text-rose-400';
        const barColor = isPos ? 'bg-emerald-500' : 'bg-rose-500';
        const valSign = isPos ? `+${attr.attribution_value}` : `${attr.attribution_value}`;
        const pctWidth = Math.min(100, Math.abs(attr.attribution_value) * 4 + 20);

        shapBarsContainer.innerHTML += `
          <div class="space-y-1">
            <div class="flex justify-between text-slate-300 text-[11px]">
              <span>${attr.feature_name}</span>
              <span class="${colorClass} font-mono">${valSign}</span>
            </div>
            <div class="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
              <div class="${barColor} h-full rounded-full" style="width: ${pctWidth}%"></div>
            </div>
          </div>
        `;
      });

      // Update Security Badges
      const secBadge = document.getElementById('securityThreatBadge');
      secBadge.textContent = sec.threat_level.toUpperCase();
      if (sec.is_safe) {
        secBadge.className = 'text-[10px] font-mono uppercase bg-emerald-500/20 text-emerald-300 px-2 py-0.5 rounded-md';
      } else {
        secBadge.className = 'text-[10px] font-mono uppercase bg-rose-500/20 text-rose-300 px-2 py-0.5 rounded-md';
      }

    } catch (err) {
      console.error(err);
      alert('Screening error: ' + err.message);
    } finally {
      screenBtn.disabled = false;
      screenBtn.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Execute Debiased Screening & Audit';
    }
  });
});
