(function (global) {
  const {
    MODEL_ARTIFACTS,
    FEATURE_META,
    PRESETS,
    predictStress,
    predictStressViaApi,
    whatIfViaApi,
    fetchModelInfo,
    getActionSteps,
    getTierSummary,
  } = global.PulseStudyInference;

let activePredictController = null;

const state = {
  values: { ...PRESETS.crunch.values },
  baselineValues: { ...PRESETS.crunch.values },
  baselineLabel: PRESETS.crunch.name,
  activePresetId: 'crunch',
};

function formatFeatureValue(meta, value) {
  if (meta.type === 'range') {
    return meta.format(value);
  }
  const opt = meta.options.find((o) => o.value === Number(value));
  return opt ? opt.label : String(value);
}

function renderFactorControls() {
  const containers = {
    Academic: document.querySelector('[data-category="Academic"]'),
    Physiological: document.querySelector('[data-category="Physiological"]'),
    Environment: document.querySelector('[data-category="Environment"]'),
  };

  Object.values(containers).forEach((el) => {
    if (el) el.innerHTML = '';
  });

  FEATURE_META.forEach((meta) => {
    const parent = containers[meta.category];
    if (!parent) return;

    const item = document.createElement('div');
    item.className = 'control-item';

    const top = document.createElement('div');
    top.className = 'control-top';

    const labelEl = document.createElement('label');
    labelEl.className = 'control-label';
    labelEl.id = `label-${meta.key}`;
    if (meta.type === 'range') {
      labelEl.htmlFor = `input-${meta.key}`;
    }
    labelEl.textContent = meta.label;

    const valueBadge = document.createElement('span');
    valueBadge.className = 'control-value tabular';
    valueBadge.id = `val-${meta.key}`;
    valueBadge.textContent = formatFeatureValue(meta, state.values[meta.key]);

    top.append(labelEl, valueBadge);
    item.appendChild(top);

    if (meta.type === 'range') {
      const wrap = document.createElement('div');
      wrap.className = 'slider-wrap';

      const input = document.createElement('input');
      input.type = 'range';
      input.className = 'calm-slider';
      input.id = `input-${meta.key}`;
      input.min = String(meta.min);
      input.max = String(meta.max);
      input.step = String(meta.step);
      input.value = String(state.values[meta.key]);
      input.setAttribute('aria-describedby', `helper-${meta.key}`);

      input.addEventListener('input', (e) => {
        updateSingleFeature(meta.key, Number(e.target.value));
      });

      const scale = document.createElement('div');
      scale.className = 'slider-scale tabular';
      scale.innerHTML = `<span>${meta.min}h</span><span>${((meta.min + meta.max) / 2).toFixed(1)}h</span><span>${meta.max}h</span>`;

      wrap.append(input, scale);
      item.appendChild(wrap);
    } else {
      const group = document.createElement('div');
      group.className = 'segmented-group';
      group.setAttribute('role', 'radiogroup');
      group.setAttribute('aria-labelledby', `label-${meta.key}`);
      group.setAttribute('aria-describedby', `helper-${meta.key}`);
      group.dataset.key = meta.key;

      meta.options.forEach((opt, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'seg-btn';
        btn.setAttribute('role', 'radio');
        const isSelected = Number(state.values[meta.key]) === opt.value;
        btn.setAttribute('aria-checked', String(isSelected));
        btn.tabIndex = isSelected ? 0 : -1;
        btn.dataset.value = String(opt.value);
        btn.textContent = opt.label;

        btn.addEventListener('click', () => {
          updateSingleFeature(meta.key, opt.value);
        });

        btn.addEventListener('keydown', (e) => {
          const btns = Array.from(group.querySelectorAll('.seg-btn'));
          let nextIdx = null;
          if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
            nextIdx = (idx + 1) % btns.length;
          } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
            nextIdx = (idx - 1 + btns.length) % btns.length;
          }
          if (nextIdx !== null) {
            e.preventDefault();
            const targetBtn = btns[nextIdx];
            updateSingleFeature(meta.key, Number(targetBtn.dataset.value));
            targetBtn.focus();
          }
        });

        group.appendChild(btn);
      });

      item.appendChild(group);
    }

    const helper = document.createElement('p');
    helper.className = 'control-helper';
    helper.id = `helper-${meta.key}`;
    helper.textContent = meta.helper;
    item.appendChild(helper);

    parent.appendChild(item);
  });
}

function syncControlsToState() {
  FEATURE_META.forEach((meta) => {
    const val = state.values[meta.key];
    const badge = document.getElementById(`val-${meta.key}`);
    if (badge) {
      badge.textContent = formatFeatureValue(meta, val);
    }

    if (meta.type === 'range') {
      const input = document.getElementById(`input-${meta.key}`);
      if (input) {
        input.value = String(val);
      }
    } else {
      const group = document.querySelector(`.segmented-group[data-key="${meta.key}"]`);
      if (group) {
        group.querySelectorAll('.seg-btn').forEach((btn) => {
          const selected = Number(btn.dataset.value) === Number(val);
          btn.setAttribute('aria-checked', String(selected));
          btn.tabIndex = selected ? 0 : -1;
        });
      }
    }
  });

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(btn.dataset.preset === state.activePresetId));
  });
}

function updateSingleFeature(key, value) {
  state.values[key] = value;
  state.activePresetId = 'custom';
  syncControlsToState();
  renderResults();
}

function applyPreset(presetId) {
  const preset = PRESETS[presetId];
  if (!preset) return;
  state.values = { ...preset.values };
  state.baselineValues = { ...preset.values };
  state.baselineLabel = preset.name;
  state.activePresetId = presetId;
  syncControlsToState();
  renderResults();
}

function hasDeltaFromBaseline() {
  return FEATURE_META.some(
    (meta) => Number(state.values[meta.key]) !== Number(state.baselineValues[meta.key])
  );
}

function paintResults(prediction, baselinePrediction) {
  const { tier, confidence, probabilities, impacts } = prediction;

  const resultCard = document.getElementById('result-card');
  const tierBadge = document.getElementById('tier-badge');
  const tierBadgeText = document.getElementById('tier-badge-text');
  const profileLabel = document.getElementById('active-profile-label');
  const titleEl = document.getElementById('prediction-title');
  const confEl = document.getElementById('confidence-value');
  const summaryEl = document.getElementById('prediction-summary');
  const sourceBadge = document.getElementById('inference-source-badge');

  if (sourceBadge) {
    sourceBadge.textContent =
      prediction.source === 'fastapi-sklearn' ? 'API: FastAPI · scikit-learn' : 'Local Fallback';
  }

  resultCard.dataset.tier = tier;
  tierBadge.dataset.tier = tier;
  tierBadgeText.textContent = `${tier} Stress`;
  titleEl.textContent = `${tier} Tier`;
  confEl.textContent = `${Math.round(confidence * 100)}%`;
  summaryEl.textContent = prediction.summary || getTierSummary(tier);

  if (state.activePresetId !== 'custom' && PRESETS[state.activePresetId]) {
    profileLabel.textContent = `Preset: ${PRESETS[state.activePresetId].name}`;
  } else {
    profileLabel.textContent = 'Custom Check-In';
  }

  // Class probabilities (round carefully so visual bars and percentages stay exact)
  const pctLow = Math.round(probabilities.Low * 100);
  const pctMod = Math.round(probabilities.Moderate * 100);
  const pctHigh = Math.max(0, 100 - pctLow - pctMod);

  document.getElementById('bar-low').style.width = `${(probabilities.Low * 100).toFixed(1)}%`;
  document.getElementById('bar-mod').style.width = `${(probabilities.Moderate * 100).toFixed(1)}%`;
  document.getElementById('bar-high').style.width = `${(probabilities.High * 100).toFixed(1)}%`;

  document.getElementById('pct-low').textContent = `${pctLow}%`;
  document.getElementById('pct-mod').textContent = `${pctMod}%`;
  document.getElementById('pct-high').textContent = `${pctHigh}%`;

  document.getElementById('prog-low').setAttribute('aria-valuenow', String(pctLow));
  document.getElementById('prog-mod').setAttribute('aria-valuenow', String(pctMod));
  document.getElementById('prog-high').setAttribute('aria-valuenow', String(pctHigh));

  // What-If Simulator delta vs baseline
  const deltaBox = document.getElementById('whatif-delta');
  const deltaLabel = document.getElementById('whatif-delta-label');
  const deltaValue = document.getElementById('whatif-delta-value');

  if (baselinePrediction) {
    const highDiff = Math.round((probabilities.High - baselinePrediction.probabilities.High) * 100);
    const lowDiff = Math.round((probabilities.Low - baselinePrediction.probabilities.Low) * 100);

    deltaBox.hidden = false;
    deltaLabel.textContent = `vs. ${state.baselineLabel}`;

    const parts = [];
    if (baselinePrediction.tier !== tier) {
      parts.push(`${baselinePrediction.tier} → ${tier}`);
    }
    if (highDiff !== 0) {
      parts.push(`${highDiff > 0 ? '+' : ''}${highDiff}% High prob`);
    } else if (lowDiff !== 0) {
      parts.push(`${lowDiff > 0 ? '+' : ''}${lowDiff}% Low prob`);
    } else {
      parts.push('Minor probability shift');
    }

    deltaValue.textContent = parts.join(' · ');
    const eased = highDiff < 0 || lowDiff > 0;
    const rose = highDiff > 0 || lowDiff < 0;
    deltaValue.className = `tabular ${eased ? 'delta-positive' : rose ? 'delta-negative' : ''}`;
  } else {
    deltaBox.hidden = true;
  }

  // Factor Contribution Breakdown (show top 6 most influential features for clarity)
  const impactList = document.getElementById('impact-list');
  impactList.innerHTML = '';
  impacts.slice(0, 6).forEach((item) => {
    const row = document.createElement('div');
    row.className = 'impact-row';

    const label = document.createElement('span');
    label.className = 'impact-label';
    label.title = item.fullLabel;
    label.textContent = item.label;

    const barContainer = document.createElement('div');
    barContainer.className = 'impact-bar-container';

    const centerLine = document.createElement('div');
    centerLine.className = 'impact-center-line';

    const bar = document.createElement('div');
    const halfWidth = (item.normalizedPct / 2).toFixed(1);
    if (item.direction === 'up') {
      bar.className = 'impact-bar up';
      bar.style.width = `${halfWidth}%`;
    } else if (item.direction === 'down') {
      bar.className = 'impact-bar down';
      bar.style.left = `${(50 - Number(halfWidth)).toFixed(1)}%`;
      bar.style.width = `${halfWidth}%`;
    } else {
      bar.className = 'impact-bar';
      bar.style.left = '49%';
      bar.style.width = '2%';
      bar.style.background = 'var(--border-strong)';
    }

    barContainer.append(centerLine, bar);

    const dir = document.createElement('span');
    dir.className = `impact-dir ${item.direction}`;
    dir.textContent =
      item.direction === 'up' ? 'Raises' : item.direction === 'down' ? 'Buffers' : 'Neutral';

    row.append(label, barContainer, dir);
    impactList.appendChild(row);
  });

  // Tailored Action Steps
  const actionsList = document.getElementById('actions-list');
  actionsList.innerHTML = '';
  const steps = prediction.actions || getActionSteps(prediction, impacts);
  steps.forEach((step) => {
    const li = document.createElement('li');
    li.className = 'action-step';
    li.innerHTML = `
      <div class="action-step-header">
        <span class="action-step-title">${step.title}</span>
        <span class="action-step-tag">${step.tag}</span>
      </div>
      <p class="action-step-desc">${step.desc}</p>
    `;
    actionsList.appendChild(li);
  });
}

async function renderResults() {
  const hasDelta = hasDeltaFromBaseline();

  // Instant local render first so sliders stay ultra-responsive even during rapid drags
  const localPred = predictStress(state.values);
  const localBase = hasDelta ? predictStress(state.baselineValues) : null;
  paintResults(localPred, localBase);

  if (activePredictController) {
    activePredictController.abort();
  }
  const controller = new AbortController();
  activePredictController = controller;

  try {
    if (hasDelta) {
      const apiWhatIf = await whatIfViaApi(state.baselineValues, state.values, controller.signal);
      if (apiWhatIf && activePredictController === controller) {
        paintResults(apiWhatIf.modified, apiWhatIf.baseline);
      }
    } else {
      const apiPred = await predictStressViaApi(state.values, controller.signal);
      if (apiPred && activePredictController === controller) {
        paintResults(apiPred, null);
      }
    }
  } catch (err) {
    if (err.name === 'AbortError') return;
    // Local fallback already rendered cleanly above
  }
}

function setupWhatIfControls() {
  document.querySelectorAll('.whatif-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      const action = btn.dataset.whatif;
      if (action === 'sleep') {
        state.values.sleep_hours = Math.min(10.0, Number(state.values.sleep_hours) + 1.5);
        state.activePresetId = 'custom';
      } else if (action === 'study') {
        state.values.study_hours = Math.max(1.0, Number(state.values.study_hours) - 2.0);
        state.activePresetId = 'custom';
      } else if (action === 'support') {
        state.values.social_support = Math.min(4, Number(state.values.social_support) + 1);
        state.activePresetId = 'custom';
      } else if (action === 'reset') {
        state.values = { ...state.baselineValues };
        const matchingPreset = Object.values(PRESETS).find((p) => p.name === state.baselineLabel);
        state.activePresetId = matchingPreset ? matchingPreset.id : 'custom';
      }
      syncControlsToState();
      renderResults();
    });
  });

  document.getElementById('pin-baseline-btn').addEventListener('click', () => {
    state.baselineValues = { ...state.values };
    state.baselineLabel = 'Pinned check-in';
    renderResults();
  });

  document.getElementById('reset-all-btn').addEventListener('click', () => {
    state.values = { ...state.baselineValues };
    const matchingPreset = Object.values(PRESETS).find((p) => p.name === state.baselineLabel);
    state.activePresetId = matchingPreset ? matchingPreset.id : 'custom';
    syncControlsToState();
    renderResults();
  });
}

function populateModelOverview() {
  document.getElementById('stat-samples').textContent = MODEL_ARTIFACTS.n_samples.toLocaleString();

  const tbody = document.getElementById('comparison-table-body');
  const notesMap = {
    'Logistic Regression': 'Exact standardized log-odds feature attributions & smooth calibrated probabilities',
    'Random Forest': 'Captures non-linear interactions; requires approximate post-hoc explanations',
    'Gradient Boosted Trees': 'Strong non-linear boundary fit; higher complexity with less transparent weights',
  };

  tbody.innerHTML = '';
  MODEL_ARTIFACTS.model_comparison.forEach((row) => {
    const isDeployed = row.name === 'Logistic Regression';
    const tr = document.createElement('tr');
    if (isDeployed) tr.className = 'deployed-row';

    tr.innerHTML = `
      <td>
        <strong>${row.name}</strong>
        ${isDeployed ? '<span class="badge-deployed">Active in browser</span>' : ''}
      </td>
      <td class="tabular">${(row.accuracy * 100).toFixed(1)}% &plusmn; ${(row.accuracy_std * 100).toFixed(1)}%</td>
      <td class="tabular">${row.macro_f1.toFixed(3)}</td>
      <td>${notesMap[row.name] || ''}</td>
    `;
    tbody.appendChild(tr);
  });

  const distList = document.getElementById('class-dist-list');
  distList.innerHTML = '';
  const total = MODEL_ARTIFACTS.n_samples;
  Object.entries(MODEL_ARTIFACTS.class_distribution).forEach(([tier, count]) => {
    const li = document.createElement('li');
    li.className = 'tabular';
    li.textContent = `${tier} tier: ${count.toLocaleString()} profiles (${Math.round((count / total) * 100)}%)`;
    distList.appendChild(li);
  });
}

function setupModelTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(tab) {
    tabs.forEach((t) => {
      const selected = t === tab;
      t.setAttribute('aria-selected', String(selected));
      t.tabIndex = selected ? 0 : -1;
    });
    panels.forEach((p) => {
      p.hidden = p.id !== tab.getAttribute('aria-controls');
    });
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener('click', () => activateTab(tab));
    tab.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        const next = tabs[(idx + 1) % tabs.length];
        activateTab(next);
        next.focus();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
        activateTab(prev);
        prev.focus();
      }
    });
  });
}

function setupThemeToggle() {
  const toggleBtn = document.getElementById('theme-toggle-btn');
  const toggleLabel = document.getElementById('theme-toggle-label');
  if (!toggleBtn || !toggleLabel) return;

  function applyTheme(theme, persist) {
    document.documentElement.dataset.theme = theme;
    const isDark = theme === 'dark';
    toggleBtn.setAttribute('aria-pressed', String(isDark));
    toggleBtn.setAttribute('aria-label', isDark ? 'Switch to light mode' : 'Switch to dark mode');
    toggleLabel.textContent = isDark ? 'Light' : 'Dark';
    if (persist) {
      try {
        localStorage.setItem('smartstudy-theme', theme);
      } catch (e) {
        // Ignore storage restrictions
      }
    }
  }

  const initialTheme = document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
  applyTheme(initialTheme, false);

  toggleBtn.addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(next, true);
  });

  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    mq.addEventListener('change', (e) => {
      try {
        if (!localStorage.getItem('smartstudy-theme')) {
          applyTheme(e.matches ? 'dark' : 'light', false);
        }
      } catch (err) {
        applyTheme(e.matches ? 'dark' : 'light', false);
      }
    });
  }
}

function init() {
  setupThemeToggle();
  renderFactorControls();
  setupWhatIfControls();
  populateModelOverview();
  setupModelTabs();

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });

  document.getElementById('cta-start-btn').addEventListener('click', () => {
    const section = document.getElementById('checkin');
    section.scrollIntoView({ behavior: 'smooth', block: 'start' });
    setTimeout(() => {
      const firstSlider = document.getElementById('input-study_hours');
      if (firstSlider) firstSlider.focus({ preventScroll: true });
    }, 350);
  });

  syncControlsToState();
  renderResults();
}

init();
})(window);
