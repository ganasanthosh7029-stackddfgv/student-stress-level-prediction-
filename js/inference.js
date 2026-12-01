(function (global) {
  const MODEL_ARTIFACTS = global.PULSE_STUDY_MODEL;

  const FEATURE_META = [
  {
    key: 'study_hours',
    label: 'Daily Study Hours',
    shortLabel: 'Study Hours',
    category: 'Academic',
    type: 'range',
    min: 1.0,
    max: 14.0,
    step: 0.5,
    unit: 'hrs/day',
    helper: 'Focused coursework, lectures, and exam prep per day.',
    format: (v) => `${Number(v).toFixed(1)} hrs/day`,
  },
  {
    key: 'exam_load',
    label: 'Exam & Assignment Load',
    shortLabel: 'Exam Load',
    category: 'Academic',
    type: 'segmented',
    options: [
      { value: 1, label: 'Light' },
      { value: 2, label: 'Steady' },
      { value: 3, label: 'Heavy' },
      { value: 4, label: 'Peak' },
    ],
    helper: 'Upcoming deadlines, midterms, labs, or overlapping deliverables.',
  },
  {
    key: 'career_pressure',
    label: 'Career & Future Pressure',
    shortLabel: 'Career Pressure',
    category: 'Academic',
    type: 'segmented',
    options: [
      { value: 1, label: 'Calm' },
      { value: 2, label: 'Mild' },
      { value: 3, label: 'High' },
      { value: 4, label: 'Intense' },
    ],
    helper: 'GPA expectations, internship search, or post-grad uncertainty.',
  },
  {
    key: 'sleep_hours',
    label: 'Sleep Duration',
    shortLabel: 'Sleep Hours',
    category: 'Physiological',
    type: 'range',
    min: 3.5,
    max: 10.0,
    step: 0.5,
    unit: 'hrs/night',
    helper: 'Average nightly sleep over the past 5–7 days.',
    format: (v) => `${Number(v).toFixed(1)} hrs/night`,
  },
  {
    key: 'sleep_quality',
    label: 'Sleep Quality',
    shortLabel: 'Sleep Quality',
    category: 'Physiological',
    type: 'segmented',
    options: [
      { value: 1, label: 'Restless' },
      { value: 2, label: 'Fair' },
      { value: 3, label: 'Good' },
      { value: 4, label: 'Restorative' },
    ],
    helper: 'How refreshed and uninterrupted your sleep feels on waking.',
  },
  {
    key: 'physical_symptoms',
    label: 'Headaches & Fatigue',
    shortLabel: 'Fatigue / Aches',
    category: 'Physiological',
    type: 'segmented',
    options: [
      { value: 0, label: 'None' },
      { value: 1, label: 'Occasional' },
      { value: 2, label: 'Frequent' },
      { value: 3, label: 'Daily' },
    ],
    helper: 'Tension headaches, eye strain, or afternoon physical exhaustion.',
  },
  {
    key: 'social_support',
    label: 'Peer & Family Support',
    shortLabel: 'Social Support',
    category: 'Environment',
    type: 'segmented',
    options: [
      { value: 1, label: 'Low' },
      { value: 2, label: 'Moderate' },
      { value: 3, label: 'Strong' },
      { value: 4, label: 'Very Strong' },
    ],
    helper: 'Feeling backed up by friends, classmates, mentors, or family.',
  },
  {
    key: 'living_noise',
    label: 'Noise & Living Conditions',
    shortLabel: 'Living Noise',
    category: 'Environment',
    type: 'segmented',
    options: [
      { value: 1, label: 'Quiet' },
      { value: 2, label: 'Moderate' },
      { value: 3, label: 'Disruptive' },
    ],
    helper: 'Background noise, housing comfort, and ability to focus or rest.',
  },
  {
    key: 'leisure_balance',
    label: 'Screen & Leisure Balance',
    shortLabel: 'Screen / Leisure',
    category: 'Environment',
    type: 'segmented',
    options: [
      { value: 1, label: 'Overloaded' },
      { value: 2, label: 'Tight' },
      { value: 3, label: 'Balanced' },
      { value: 4, label: 'Restorative' },
    ],
    helper: 'Ratio of intentional offline recovery vs. late-night screen fatigue.',
  },
];

  const PRESETS = {
  balanced: {
    id: 'balanced',
    name: 'Balanced Semester',
    tone: 'low',
    values: {
      study_hours: 5.0,
      exam_load: 2,
      career_pressure: 2,
      sleep_hours: 7.5,
      sleep_quality: 3,
      physical_symptoms: 0,
      social_support: 3,
      living_noise: 1,
      leisure_balance: 3,
    },
  },
  crunch: {
    id: 'crunch',
    name: 'Project Crunch',
    tone: 'mod',
    values: {
      study_hours: 7.5,
      exam_load: 3,
      career_pressure: 2,
      sleep_hours: 6.0,
      sleep_quality: 2,
      physical_symptoms: 1,
      social_support: 2,
      living_noise: 2,
      leisure_balance: 2,
    },
  },
  exam: {
    id: 'exam',
    name: 'Exam Week',
    tone: 'high',
    values: {
      study_hours: 9.5,
      exam_load: 4,
      career_pressure: 3,
      sleep_hours: 5.0,
      sleep_quality: 2,
      physical_symptoms: 2,
      social_support: 2,
      living_noise: 2,
      leisure_balance: 1,
    },
  },
};

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / sum);
}

/**
 * Run Multinomial Logistic Regression inference and compute exact
 * log-odds feature impacts relative to the training cohort baseline.
 */
function predictStress(inputValues) {
  const { features, classes, scaler_mean, scaler_scale, coef, intercept } = MODEL_ARTIFACTS;

  const z = features.map((key, idx) => {
    const raw = Number(inputValues[key]);
    return (raw - scaler_mean[idx]) / scaler_scale[idx];
  });

  const logits = classes.map((_, cIdx) => {
    let sum = intercept[cIdx];
    for (let j = 0; j < features.length; j += 1) {
      sum += coef[cIdx][j] * z[j];
    }
    return sum;
  });

  const probs = softmax(logits);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[bestIdx]) {
      bestIdx = i;
    }
  }

  // Exact directional log-odds impact (High vs Low class contrast)
  // Positive = pushes stress UP toward High; Negative = pulls stress DOWN toward Low
  const highIdx = classes.indexOf('High');
  const lowIdx = classes.indexOf('Low');

  const rawImpacts = features.map((key, j) => {
    const meta = FEATURE_META.find((f) => f.key === key);
    const deltaW = coef[highIdx][j] - coef[lowIdx][j];
    const impact = deltaW * z[j];
    return {
      key,
      label: meta.shortLabel,
      fullLabel: meta.label,
      category: meta.category,
      impact,
      absImpact: Math.abs(impact),
      direction: impact > 0.08 ? 'up' : impact < -0.08 ? 'down' : 'neutral',
    };
  });

  rawImpacts.sort((a, b) => b.absImpact - a.absImpact);
  const maxAbs = Math.max(1.0, ...rawImpacts.map((r) => r.absImpact));
  const impacts = rawImpacts.map((r) => ({
    ...r,
    normalizedPct: Math.min(100, Math.round((r.absImpact / maxAbs) * 100)),
  }));

    return {
      tier: classes[bestIdx],
      confidence: probs[bestIdx],
      probabilities: {
        Low: probs[0],
        Moderate: probs[1],
        High: probs[2],
      },
      impacts,
      summary: getTierSummary(classes[bestIdx]),
      actions: null,
      source: 'browser-fallback',
    };
  }

  function isHttpOrigin() {
    return typeof window !== 'undefined' && /^https?:$/i.test(window.location.protocol);
  }

  async function predictStressViaApi(inputValues, signal) {
    if (!isHttpOrigin()) return null;
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(inputValues),
      signal,
    });
    if (!response.ok) {
      throw new Error(`API error: ${response.status}`);
    }
    return response.json();
  }

  async function whatIfViaApi(baselineValues, modifiedValues, signal) {
    if (!isHttpOrigin()) return null;
    const response = await fetch('/api/whatif', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ baseline: baselineValues, modified: modifiedValues }),
      signal,
    });
    if (!response.ok) {
      throw new Error(`API error: ${response.status}`);
    }
    return response.json();
  }

  async function fetchModelInfo() {
    if (!isHttpOrigin()) return null;
    const response = await fetch('/api/model-info');
    if (!response.ok) return null;
    return response.json();
  }

const ACTION_LIBRARY = {
  sleep_hours: {
    tag: 'Sleep Recovery',
    title: 'Protect a +45–60 min sleep window tonight',
    desc: 'Set a consistent lights-out anchor and pause intense review 30 minutes before bed to consolidate memory.',
  },
  sleep_quality: {
    tag: 'Wind-Down',
    title: 'Add a 20-minute screen-free wind-down',
    desc: 'Dim overhead lights, silence academic notifications, and jot down tomorrow’s top 2 tasks so your mind can offload.',
  },
  study_hours: {
    tag: 'Pacing',
    title: 'Switch to 90/20 focused study blocks',
    desc: 'Cap marathon cramming with structured 20-minute movement or hydration breaks; diminishing returns climb past 8 hours.',
  },
  exam_load: {
    tag: 'Workload Triage',
    title: 'Chunk upcoming deadlines into 3 tiers',
    desc: 'Separate "due in 48h" from "nice-to-polish" deliverables and tackle one concrete sub-task at a time.',
  },
  career_pressure: {
    tag: 'Perspective',
    title: 'Time-box career planning to one weekly block',
    desc: 'Confine applications or GPA worries to a scheduled 45-minute slot so future anxiety stays out of daily study.',
  },
  physical_symptoms: {
    tag: 'Physical Reset',
    title: 'Use the 20-20-20 eye & posture reset',
    desc: 'Every 20 minutes look 20 feet away for 20 seconds, hydrate, and drop shoulder tension to ease fatigue headaches.',
  },
  social_support: {
    tag: 'Connection',
    title: 'Schedule one low-pressure peer check-in',
    desc: 'Study alongside a friend, visit office hours, or drop by campus peer wellness / counseling hours for steady support.',
  },
  living_noise: {
    tag: 'Environment',
    title: 'Shift high-focus blocks to a quiet campus zone',
    desc: 'Reserve a library carrel or use brown noise / earplugs during peak dorm hours to cut cognitive friction.',
  },
  leisure_balance: {
    tag: 'Recovery',
    title: 'Trade 20 minutes of scrolling for offline movement',
    desc: 'A brisk walk outdoors without your phone restores attention faster than passive screen breaks.',
  },
};

function getActionSteps(prediction, impacts) {
  const riskDrivers = impacts.filter((item) => item.impact > 0.12);
  const chosen = [];

  for (const driver of riskDrivers) {
    if (ACTION_LIBRARY[driver.key] && chosen.length < 3) {
      chosen.push(ACTION_LIBRARY[driver.key]);
    }
  }

  // Fallback gentle maintenance habits for Low-stress or balanced profiles
  if (chosen.length === 0) {
    return [
      {
        tag: 'Maintain Rhythm',
        title: 'Keep your current sleep & study anchors steady',
        desc: 'Your balance looks sustainable. Protecting your regular sleep schedule is the best buffer before midterms.',
      },
      {
        tag: 'Buffer Ahead',
        title: 'Pre-plan next week’s heaviest deadline early',
        desc: 'Starting high-effort assignments in 30-minute drafts prevents sudden project crunch later.',
      },
      {
        tag: 'Check-In Habit',
        title: 'Revisit this check-in during peak weeks',
        desc: 'Tracking small shifts in sleep or physical fatigue helps catch overload before it compounds.',
      },
    ];
  }

  if (prediction.tier === 'High' && chosen.length < 3) {
    chosen.push(ACTION_LIBRARY.social_support);
  }

  while (chosen.length < 3) {
    const extras = ['sleep_hours', 'leisure_balance', 'study_hours'];
    const nextKey = extras.find((k) => !chosen.some((c) => c.title === ACTION_LIBRARY[k].title));
    if (!nextKey) break;
    chosen.push(ACTION_LIBRARY[nextKey]);
  }

  return chosen.slice(0, 3);
}

  function getTierSummary(tier) {
    if (tier === 'Low') {
      return 'Your reported academic load, recovery, and support signals align with a manageable, well-buffered stress pattern.';
    }
    if (tier === 'Moderate') {
      return 'Elevated workload or recovery friction is building pressure. Small adjustments to sleep or pacing can meaningfully ease load.';
    }
    return 'Multiple academic and physiological strain signals are compounding. Prioritizing sleep recovery, workload triage, and support can help stabilize load.';
  }

  global.PulseStudyInference = {
    MODEL_ARTIFACTS,
    FEATURE_META,
    PRESETS,
    predictStress,
    predictStressViaApi,
    whatIfViaApi,
    fetchModelInfo,
    getActionSteps,
    getTierSummary,
  };
})(window);
