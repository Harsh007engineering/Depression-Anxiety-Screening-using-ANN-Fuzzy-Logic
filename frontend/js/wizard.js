/**
 * NeuroFuzzy Clinical Screening Platform - UI Controller
 * Real OpenPsychometrics DASS-42 Unseen Test Profiles, Dynamic Benchmark, & Theme Engine
 */

import {
  fetchHealth,
  fetchQuestions,
  fetchPersonas,
  fetchRandomPersona,
  submitScreening,
  fetchFuzzyVisuals,
  fetchBenchmark
} from './api.js';
import { initRadarChart, updateRadarChart, initFuzzyCurvesChart, refreshChartsTheme } from './charts.js';

let allQuestions = [];
let responses = new Array(21).fill(0);
let fuzzyVisualsData = null;
let currentTab = 'all';
let activePersonaData = null;
let latestScores = { depression: 0, anxiety: 0, stress: 0 };

document.addEventListener('DOMContentLoaded', async () => {
  initTheme();
  initRadarChart('radarCanvas');

  try {
    // Load verified dataset metrics into navbar dynamically
    fetchHealth().then(updateNavbarHealth).catch(() => {});

    allQuestions = await fetchQuestions();
    renderQuestions();
    updateProgress();

    const personas = await fetchPersonas();
    renderPersonas(personas);

    fuzzyVisualsData = await fetchFuzzyVisuals();

    // Initialize dashboard using first real baseline unseen test respondent
    if (personas && personas.length > 0) {
      applyRealProfile(personas[0]);
      const firstBtn = document.querySelector('.persona-btn');
      if (firstBtn) firstBtn.classList.add('active');
    } else {
      initFuzzyCurvesChart('fuzzyCanvas', fuzzyVisualsData, 'depression');
      handleScreening();
    }
  } catch (err) {
    console.error('Initialization error:', err);
  }

  setupEventListeners();
});

function updateNavbarHealth(health) {
  const pillText = document.getElementById('statusPillText');
  if (!pillText || !health) return;
  const cleaned = health.dataset?.cleaned_rows;
  const mae = health.metrics?.mean_mae;
  if (cleaned && mae !== undefined) {
    pillText.textContent = `OpenPsychometrics (N=${cleaned.toLocaleString()}) • MAE ${mae.toFixed(2)} pts`;
  } else {
    pillText.textContent = 'OpenPsychometrics DASS-42 Active';
  }
}

/* --------------------------------------------------------------------------
   Theme Engine (Light / Dark)
   -------------------------------------------------------------------------- */
function initTheme() {
  const savedTheme = localStorage.getItem('neurofuzzy-theme') ||
    (window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
  applyTheme(savedTheme);

  const toggleBtn = document.getElementById('themeToggleBtn');
  toggleBtn.addEventListener('click', () => {
    const currentTheme = document.documentElement.getAttribute('data-theme') || 'dark';
    const nextTheme = currentTheme === 'dark' ? 'light' : 'dark';
    applyTheme(nextTheme);
  });
}

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('neurofuzzy-theme', theme);

  const sunIcon = document.getElementById('themeIconSun');
  const moonIcon = document.getElementById('themeIconMoon');

  if (theme === 'light') {
    sunIcon.style.display = 'none';
    moonIcon.style.display = 'block';
  } else {
    sunIcon.style.display = 'block';
    moonIcon.style.display = 'none';
  }

  refreshChartsTheme();
  if (fuzzyVisualsData) {
    const subscale = document.getElementById('fuzzySubscaleSelect').value;
    initFuzzyCurvesChart('fuzzyCanvas', fuzzyVisualsData, subscale, latestScores[subscale]);
  }
}

/* --------------------------------------------------------------------------
   Event Listeners Setup
   -------------------------------------------------------------------------- */
function setupEventListeners() {
  // Optional stress sensitivity slider
  const slider = document.getElementById('stressSlider');
  const sliderVal = document.getElementById('stressSliderVal');
  slider.addEventListener('input', (e) => {
    sliderVal.textContent = parseFloat(e.target.value).toFixed(1);
  });

  // Sample random real unseen case from held-out OpenPsychometrics pool
  const randomBtn = document.getElementById('randomCaseBtn');
  if (randomBtn) {
    randomBtn.addEventListener('click', async () => {
      randomBtn.disabled = true;
      try {
        const sample = await fetchRandomPersona();
        document.querySelectorAll('.persona-btn').forEach(b => b.classList.remove('active'));
        applyRealProfile(sample);
      } catch (e) {
        console.error('Failed to load random case:', e);
        alert(`Failed to load random test sample: ${e.message}`);
      } finally {
        randomBtn.disabled = false;
      }
    });
  }

  // Run assessment button
  document.getElementById('analyzeBtn').addEventListener('click', () => {
    handleScreening();
  });

  // Subscale category tabs
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      const target = e.currentTarget;
      target.classList.add('active');
      currentTab = target.dataset.tab;
      filterQuestions();
    });
  });

  // Fuzzy curve subscale select dropdown
  document.getElementById('fuzzySubscaleSelect').addEventListener('change', (e) => {
    if (fuzzyVisualsData) {
      const subscale = e.target.value;
      initFuzzyCurvesChart('fuzzyCanvas', fuzzyVisualsData, subscale, latestScores[subscale]);
    }
  });

  // Benchmark modal open / close
  const benchmarkModal = document.getElementById('benchmarkModal');
  document.getElementById('openBenchmarkBtn').addEventListener('click', async () => {
    benchmarkModal.style.display = 'flex';
    try {
      const bdata = await fetchBenchmark();
      renderBenchmarkTable(bdata);
    } catch (e) {
      console.error(e);
    }
  });

  document.getElementById('closeBenchmarkBtn').addEventListener('click', () => {
    benchmarkModal.style.display = 'none';
  });

  benchmarkModal.addEventListener('click', (e) => {
    if (e.target === benchmarkModal) {
      benchmarkModal.style.display = 'none';
    }
  });

  // Print clinical report sheet
  document.getElementById('printReportBtn').addEventListener('click', () => {
    window.print();
  });
}

/* --------------------------------------------------------------------------
   Questionnaire Rendering & Management
   -------------------------------------------------------------------------- */
function renderQuestions() {
  const container = document.getElementById('questionsContainer');
  container.innerHTML = '';

  const options = [
    { val: 0, text: 'Never', label: '0' },
    { val: 1, text: 'Sometimes', label: '1' },
    { val: 2, text: 'Often', label: '2' },
    { val: 3, text: 'Almost Always', label: '3' }
  ];

  allQuestions.forEach((q, idx) => {
    const itemEl = document.createElement('div');
    itemEl.className = 'question-item';
    itemEl.dataset.subscale = q.subscale.toLowerCase();

    const subClass = `subscale-${q.subscale.toLowerCase()}`;

    itemEl.innerHTML = `
      <div class="question-header">
        <div class="question-text">
          <span class="q-id">Q${q.id}.</span> ${q.text}
        </div>
        <span class="subscale-badge ${subClass}">${q.subscale}</span>
      </div>
      <div class="likert-options">
        ${options.map(opt => `
          <button type="button"
                  class="likert-btn ${responses[idx] === opt.val ? 'selected' : ''}"
                  data-idx="${idx}"
                  data-val="${opt.val}">
            <span>${opt.text}</span>
            <span class="val">(${opt.label})</span>
          </button>
        `).join('')}
      </div>
    `;

    container.appendChild(itemEl);
  });

  container.querySelectorAll('.likert-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      const target = e.currentTarget;
      const qIdx = parseInt(target.dataset.idx);
      const val = parseInt(target.dataset.val);
      responses[qIdx] = val;

      const parentGrid = target.parentElement;
      parentGrid.querySelectorAll('.likert-btn').forEach(b => b.classList.remove('selected'));
      target.classList.add('selected');

      clearActivePersona();
      updateProgress();
    });
  });
}

function filterQuestions() {
  document.querySelectorAll('.question-item').forEach(item => {
    if (currentTab === 'all' || item.dataset.subscale === currentTab) {
      item.style.display = 'block';
    } else {
      item.style.display = 'none';
    }
  });
}

function updateProgress() {
  const answeredCount = responses.filter(v => v !== undefined && v !== null).length;
  const pct = Math.round((answeredCount / 21) * 100);
  document.getElementById('progressCount').textContent = `${answeredCount} / 21 Answered (${pct}%)`;
  document.getElementById('progressFill').style.width = `${pct}%`;
}

/* --------------------------------------------------------------------------
   Real Dataset Profiles & Unseen Test Ground Truth Display
   -------------------------------------------------------------------------- */
function renderPersonas(personas) {
  const grid = document.getElementById('personaGrid');
  grid.innerHTML = '';

  const avatarColors = [
    'linear-gradient(135deg, #10b981 0%, #059669 100%)',
    'linear-gradient(135deg, #06b6d4 0%, #0284c7 100%)',
    'linear-gradient(135deg, #f59e0b 0%, #d97706 100%)',
    'linear-gradient(135deg, #ef4444 0%, #b91c1c 100%)'
  ];

  personas.forEach((p, idx) => {
    const badgeLabel = `#${p.source_row_id || (idx + 1)}`;
    const btn = document.createElement('button');
    btn.className = 'persona-btn';
    btn.dataset.id = p.id;

    btn.innerHTML = `
      <div class="persona-avatar" style="background: ${avatarColors[idx % avatarColors.length]}; font-size: 0.72rem;">
        ${badgeLabel}
      </div>
      <div class="persona-info">
        <strong>${p.name}</strong>
        <span>${p.subtitle}</span>
      </div>
    `;

    btn.addEventListener('click', () => {
      document.querySelectorAll('.persona-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      applyRealProfile(p);
    });

    grid.appendChild(btn);
  });
}

function applyRealProfile(profile) {
  responses = [...profile.responses];
  const stressVal = profile.contextual_stress ?? 0.0;
  document.getElementById('stressSlider').value = stressVal;
  document.getElementById('stressSliderVal').textContent = parseFloat(stressVal).toFixed(1);

  activePersonaData = profile;
  renderQuestions();
  filterQuestions();
  updateProgress();
  handleScreening();
}

function clearActivePersona() {
  activePersonaData = null;
  document.querySelectorAll('.persona-btn').forEach(b => b.classList.remove('active'));
  const gtBox = document.getElementById('groundTruthBox');
  if (gtBox) gtBox.style.display = 'none';
}

function renderGroundTruthComparison(data) {
  const gtBox = document.getElementById('groundTruthBox');
  if (!gtBox) return;
  if (!activePersonaData || !activePersonaData.ground_truth_dass42) {
    gtBox.style.display = 'none';
    return;
  }

  const gt = activePersonaData.ground_truth_dass42;
  const ann = data.ann_projections;
  const raw2x = data.dass21_raw_scores;

  document.getElementById('gtMetaText').textContent =
    `Participant #${activePersonaData.source_row_id} • Age ${activePersonaData.age} (${activePersonaData.country})`;

  document.getElementById('gtComparisonText').innerHTML = `
    <strong>True Full 42-Item Clinical Score:</strong>
    Dep <strong>${gt.depression.score}</strong> (${gt.depression.label}) &bull;
    Anx <strong>${gt.anxiety.score}</strong> (${gt.anxiety.label}) &bull;
    Str <strong>${gt.stress.score}</strong> (${gt.stress.label})
    <br>
    <span style="color:var(--text-muted); font-size:0.75rem;">
      Naive 2&times;21 baseline: ${raw2x.depression} / ${raw2x.anxiety} / ${raw2x.stress} &nbsp;|&nbsp;
      ANN 21&rarr;42 estimate: ${ann.depression.score.toFixed(1)} / ${ann.anxiety.score.toFixed(1)} / ${ann.stress.score.toFixed(1)}
    </span>
  `;
  gtBox.style.display = 'block';
}

/* --------------------------------------------------------------------------
   Inference & Dashboard Updates
   -------------------------------------------------------------------------- */
async function handleScreening() {
  const analyzeBtn = document.getElementById('analyzeBtn');
  analyzeBtn.innerHTML = `
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="spin">
      <circle cx="12" cy="12" r="10" stroke-opacity="0.3"></circle>
      <path d="M12 2a10 10 0 0 1 10 10" stroke-linecap="round"></path>
    </svg>
    <span>Synthesizing Neuro-Fuzzy Assessment...</span>
  `;
  analyzeBtn.disabled = true;

  try {
    const stressVal = parseFloat(document.getElementById('stressSlider').value || '0');
    const data = await submitScreening(responses, stressVal);

    // 1. Update SVG Circular Gauge
    const risk = data.summary.risk_index;
    const triage = data.summary.triage_category;
    const color = data.summary.triage_color;

    document.getElementById('gaugeVal').textContent = `${risk.toFixed(1)}%`;

    const gaugeCircle = document.getElementById('gaugeCircle');
    const circumference = 440;
    const offset = circumference - (circumference * (risk / 100));
    gaugeCircle.style.strokeDashoffset = Math.max(0, offset);
    gaugeCircle.style.stroke = color;

    const triageBadge = document.getElementById('triageBadge');
    triageBadge.textContent = triage;
    triageBadge.style.background = `${color}20`;
    triageBadge.style.color = color;
    triageBadge.style.border = `1px solid ${color}60`;

    // 2. Update Subscale Triad Box Metrics
    const ann = data.ann_projections;
    updateSubscaleBox('dep', ann.depression);
    updateSubscaleBox('anx', ann.anxiety);
    updateSubscaleBox('str', ann.stress);

    // Show explicit note if optional manual stress sensitivity adjustment is > 0
    const stressNote = document.getElementById('contextualStressNote');
    const effStress = data.summary.effective_stress ?? ann.stress.score;
    if (stressVal > 0 && stressNote) {
      stressNote.textContent =
        `Manual Contextual Sensitivity Active (+${(stressVal * 2).toFixed(1)}): FIS evaluated with effective Stress = ${effStress.toFixed(1)}/42 (ANN baseline: ${ann.stress.score.toFixed(1)}/42).`;
      stressNote.style.display = 'block';
    } else if (stressNote) {
      stressNote.style.display = 'none';
    }

    // Show Ground Truth comparison if an unseen real dataset participant is active
    renderGroundTruthComparison(data);

    latestScores = {
      depression: ann.depression.score,
      anxiety: ann.anxiety.score,
      stress: effStress
    };

    if (fuzzyVisualsData) {
      const subscale = document.getElementById('fuzzySubscaleSelect').value;
      initFuzzyCurvesChart('fuzzyCanvas', fuzzyVisualsData, subscale, latestScores[subscale]);
    }

    // 3. Update Chart.js Radar Profile (using effective stress so radar matches FIS inputs)
    updateRadarChart(ann.depression.score, ann.anxiety.score, effStress);

    // 4. Update Explainable AI (XAI) Fired Rules Feed
    renderFiredRules(data.fuzzy_triage.top_fired_rules || []);

    // 5. Update Action Plan Box
    renderActionPlan(data.fuzzy_triage.action_plan, color);

  } catch (err) {
    console.error('Screening failed:', err);
    alert(`Assessment Error: ${err.message}`);
  } finally {
    analyzeBtn.innerHTML = `
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
        <polygon points="5 3 19 12 5 21 5 3"></polygon>
      </svg>
      <span>Run Neuro-Fuzzy Assessment</span>
    `;
    analyzeBtn.disabled = false;
  }
}

function updateSubscaleBox(prefix, dataObj) {
  document.getElementById(`${prefix}ScoreVal`).textContent = `${dataObj.score.toFixed(1)}/42`;
  const tagEl = document.getElementById(`${prefix}LabelTag`);
  tagEl.textContent = dataObj.label;

  const colorMap = {
    'Normal': { bg: 'var(--color-normal-bg)', color: 'var(--color-normal)' },
    'Mild': { bg: 'var(--color-mild-bg)', color: 'var(--color-mild)' },
    'Moderate': { bg: 'var(--color-moderate-bg)', color: 'var(--color-moderate)' },
    'Severe': { bg: 'var(--color-severe-bg)', color: 'var(--color-severe)' },
    'Extremely Severe': { bg: 'var(--color-critical-bg)', color: 'var(--color-critical)' }
  };

  const style = colorMap[dataObj.label] || colorMap['Normal'];
  tagEl.style.background = style.bg;
  tagEl.style.color = style.color;
}

function renderFiredRules(rules) {
  const container = document.getElementById('rulesList');
  container.innerHTML = '';

  if (rules.length === 0) {
    container.innerHTML = `
      <div style="font-size:0.82rem; color:var(--text-muted); padding:0.5rem 0;">
        All indicators within normal baseline. No elevated triage rules activated.
      </div>
    `;
    return;
  }

  rules.forEach(r => {
    const card = document.createElement('div');
    card.className = 'rule-card';
    card.innerHTML = `
      <div class="rule-top-line">
        <span class="rule-title">Rule ${r.rule_id} — ${r.consequent} Tier</span>
        <span class="rule-weight-tag">Weight α = ${r.weight.toFixed(3)}</span>
      </div>
      <div class="rule-desc">${r.description}</div>
    `;
    container.appendChild(card);
  });
}

function renderActionPlan(plan, color) {
  const actionCard = document.getElementById('actionCard');
  actionCard.style.borderColor = `${color}40`;
  actionCard.style.background = `${color}10`;

  const titleEl = document.getElementById('actionTitle');
  titleEl.style.color = color;
  titleEl.innerHTML = `
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
      <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
      <polyline points="22 4 12 14.01 9 11.01"></polyline>
    </svg>
    ${plan.title}
  `;

  document.getElementById('actionText').textContent = plan.recommendation;

  const stepsList = document.getElementById('actionSteps');
  stepsList.innerHTML = '';
  plan.next_steps.forEach(s => {
    const li = document.createElement('li');
    li.textContent = s;
    stepsList.appendChild(li);
  });
}

/* --------------------------------------------------------------------------
   Benchmark Modal Table (Dynamically Populated from Real Metrics)
   -------------------------------------------------------------------------- */
function renderBenchmarkTable(bdata) {
  const descEl = document.getElementById('benchmarkModalDesc');
  const summaryEl = document.getElementById('benchmarkModalSummary');
  const meta = bdata.metadata || {};

  if (descEl && meta.eval_total_test_samples) {
    descEl.innerHTML = `
      Empirical evaluation on <strong>${meta.eval_total_test_samples.toLocaleString()} unseen real respondents</strong> from the
      <strong>${meta.dataset || 'OpenPsychometrics DASS-42'}</strong> dataset (${meta.perturbation_eval_samples?.toLocaleString() || '1,000'} samples tested under ${meta.noise_rate_pct || 15}% answer perturbation).
    `;
  }

  if (summaryEl && meta.pure_ann_mae !== undefined) {
    summaryEl.innerHTML = `
      <strong style="color:var(--primary-light);">Empirical Findings:</strong>
      Trained solely on 21 screening items to predict the full 42-item DASS clinical scores, the ANN reduces score estimation error from
      <strong>${meta.naive_2x_mae} pts</strong> (standard 2&times; multiplier) to <strong>${meta.pure_ann_mae} pts MAE</strong>
      and improves severity classification accuracy from <strong>${meta.naive_2x_acc_pct}%</strong> to <strong>${meta.pure_ann_acc_pct}%</strong>.
      Pairing the ANN with our smooth Mamdani Fuzzy Engine achieves <strong>${meta.hybrid_noise_stability_pct}% stability</strong> under ${meta.noise_rate_pct}% answer noise in <strong>${meta.hybrid_latency_ms} ms</strong> per assessment with full IF-THEN rule explainability.
    `;
  }

  const tbody = document.getElementById('benchmarkTbody');
  tbody.innerHTML = '';
  (bdata.metrics || []).forEach(m => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${m.dimension}</strong></td>
      <td style="color:var(--text-muted);">${m.pure_ann}</td>
      <td style="color:var(--text-muted);">${m.pure_fis}</td>
      <td style="color:var(--primary-light); font-weight:700;">${m.hybrid_neuro_fuzzy}</td>
      <td>
        <span style="background:var(--color-normal-bg); color:var(--color-normal); font-size:0.75rem; padding:3px 8px; border-radius:6px; font-weight:700;">
          ${m.winner}
        </span>
      </td>
    `;
    tbody.appendChild(tr);
  });
}
