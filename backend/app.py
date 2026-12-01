"""FastAPI backend for Smart Study student stress prediction and explainability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
ML_DIR = ROOT_DIR / "ml"
MODEL_PATH = ML_DIR / "stress_model.joblib"
ARTIFACTS_PATH = ML_DIR / "model_artifacts.json"

FEATURE_LABELS: Dict[str, Dict[str, str]] = {
    "study_hours": {"short": "Study Hours", "full": "Daily Study Hours", "category": "Academic"},
    "exam_load": {"short": "Exam Load", "full": "Exam & Assignment Load", "category": "Academic"},
    "career_pressure": {"short": "Career Pressure", "full": "Career & Future Pressure", "category": "Academic"},
    "sleep_hours": {"short": "Sleep Hours", "full": "Sleep Duration", "category": "Physiological"},
    "sleep_quality": {"short": "Sleep Quality", "full": "Sleep Quality", "category": "Physiological"},
    "physical_symptoms": {"short": "Fatigue / Aches", "full": "Headaches & Fatigue", "category": "Physiological"},
    "social_support": {"short": "Social Support", "full": "Peer & Family Support", "category": "Environment"},
    "living_noise": {"short": "Living Noise", "full": "Noise & Living Conditions", "category": "Environment"},
    "leisure_balance": {"short": "Screen / Leisure", "full": "Screen & Leisure Balance", "category": "Environment"},
}

ACTION_LIBRARY: Dict[str, Dict[str, str]] = {
    "sleep_hours": {
        "tag": "Sleep Recovery",
        "title": "Protect a +45–60 min sleep window tonight",
        "desc": "Set a consistent lights-out anchor and pause intense review 30 minutes before bed to consolidate memory.",
    },
    "sleep_quality": {
        "tag": "Wind-Down",
        "title": "Add a 20-minute screen-free wind-down",
        "desc": "Dim overhead lights, silence academic notifications, and jot down tomorrow’s top 2 tasks so your mind can offload.",
    },
    "study_hours": {
        "tag": "Pacing",
        "title": "Switch to 90/20 focused study blocks",
        "desc": "Cap marathon cramming with structured 20-minute movement or hydration breaks; diminishing returns climb past 8 hours.",
    },
    "exam_load": {
        "tag": "Workload Triage",
        "title": "Chunk upcoming deadlines into 3 tiers",
        "desc": 'Separate "due in 48h" from "nice-to-polish" deliverables and tackle one concrete sub-task at a time.',
    },
    "career_pressure": {
        "tag": "Perspective",
        "title": "Time-box career planning to one weekly block",
        "desc": "Confine applications or GPA worries to a scheduled 45-minute slot so future anxiety stays out of daily study.",
    },
    "physical_symptoms": {
        "tag": "Physical Reset",
        "title": "Use the 20-20-20 eye & posture reset",
        "desc": "Every 20 minutes look 20 feet away for 20 seconds, hydrate, and drop shoulder tension to ease fatigue headaches.",
    },
    "social_support": {
        "tag": "Connection",
        "title": "Schedule one low-pressure peer check-in",
        "desc": "Study alongside a friend, visit office hours, or drop by campus peer wellness / counseling hours for steady support.",
    },
    "living_noise": {
        "tag": "Environment",
        "title": "Shift high-focus blocks to a quiet campus zone",
        "desc": "Reserve a library carrel or use brown noise / earplugs during peak dorm hours to cut cognitive friction.",
    },
    "leisure_balance": {
        "tag": "Recovery",
        "title": "Trade 20 minutes of scrolling for offline movement",
        "desc": "A brisk walk outdoors without your phone restores attention faster than passive screen breaks.",
    },
}

LOW_MAINTENANCE_STEPS: List[Dict[str, str]] = [
    {
        "tag": "Maintain Rhythm",
        "title": "Keep your current sleep & study anchors steady",
        "desc": "Your balance looks sustainable. Protecting your regular sleep schedule is the best buffer before midterms.",
    },
    {
        "tag": "Buffer Ahead",
        "title": "Pre-plan next week’s heaviest deadline early",
        "desc": "Starting high-effort assignments in 30-minute drafts prevents sudden project crunch later.",
    },
    {
        "tag": "Check-In Habit",
        "title": "Revisit this check-in during peak weeks",
        "desc": "Tracking small shifts in sleep or physical fatigue helps catch overload before it compounds.",
    },
]

TIER_SUMMARIES: Dict[str, str] = {
    "Low": "Your reported academic load, recovery, and support signals align with a manageable, well-buffered stress pattern.",
    "Moderate": "Elevated workload or recovery friction is building pressure. Small adjustments to sleep or pacing can meaningfully ease load.",
    "High": "Multiple academic and physiological strain signals are compounding. Prioritizing sleep recovery, workload triage, and support can help stabilize load.",
}


class StressInput(BaseModel):
    study_hours: float = Field(..., ge=1.0, le=14.0)
    exam_load: int = Field(..., ge=1, le=4)
    career_pressure: int = Field(..., ge=1, le=4)
    sleep_hours: float = Field(..., ge=3.5, le=10.0)
    sleep_quality: int = Field(..., ge=1, le=4)
    physical_symptoms: int = Field(..., ge=0, le=3)
    social_support: int = Field(..., ge=1, le=4)
    living_noise: int = Field(..., ge=1, le=3)
    leisure_balance: int = Field(..., ge=1, le=4)


class FactorImpact(BaseModel):
    key: str
    label: str
    fullLabel: str
    category: str
    impact: float
    absImpact: float
    direction: Literal["up", "down", "neutral"]
    normalizedPct: int


class ActionStep(BaseModel):
    tag: str
    title: str
    desc: str


class PredictionResponse(BaseModel):
    tier: Literal["Low", "Moderate", "High"]
    confidence: float
    probabilities: Dict[str, float]
    summary: str
    impacts: List[FactorImpact]
    actions: List[ActionStep]
    source: str = "fastapi-sklearn"


class WhatIfRequest(BaseModel):
    baseline: StressInput
    modified: StressInput


class WhatIfResponse(BaseModel):
    baseline: PredictionResponse
    modified: PredictionResponse
    tier_changed: bool
    high_prob_delta: float
    low_prob_delta: float


def _ensure_model_loaded():
    if not MODEL_PATH.exists() or not ARTIFACTS_PATH.exists():
        from ml.train_model import main as train_main
        train_main()
    pipeline = joblib.load(MODEL_PATH)
    artifacts = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))
    return pipeline, artifacts


PIPELINE, ARTIFACTS = _ensure_model_loaded()


def run_prediction(payload: StressInput) -> PredictionResponse:
    features: List[str] = ARTIFACTS["features"]
    classes: List[str] = ARTIFACTS["classes"]

    row = pd.DataFrame(
        [[getattr(payload, f) for f in features]],
        columns=features,
    )
    probs = PIPELINE.predict_proba(row)[0]
    best_idx = int(probs.argmax())
    tier = classes[best_idx]

    scaler = PIPELINE.named_steps["scaler"]
    clf = PIPELINE.named_steps["clf"]
    z = scaler.transform(row)[0]

    high_idx = classes.index("High")
    low_idx = classes.index("Low")

    raw_impacts = []
    for idx, key in enumerate(features):
        delta_w = float(clf.coef_[high_idx][idx] - clf.coef_[low_idx][idx])
        impact = delta_w * float(z[idx])
        meta = FEATURE_LABELS[key]
        direction: Literal["up", "down", "neutral"] = (
            "up" if impact > 0.08 else "down" if impact < -0.08 else "neutral"
        )
        raw_impacts.append({
            "key": key,
            "label": meta["short"],
            "fullLabel": meta["full"],
            "category": meta["category"],
            "impact": round(impact, 5),
            "absImpact": round(abs(impact), 5),
            "direction": direction,
        })

    raw_impacts.sort(key=lambda item: item["absImpact"], reverse=True)
    max_abs = max([1.0] + [item["absImpact"] for item in raw_impacts])
    impacts = [
        FactorImpact(
            **item,
            normalizedPct=min(100, round((item["absImpact"] / max_abs) * 100)),
        )
        for item in raw_impacts
    ]

    actions = _select_actions(tier, impacts)

    return PredictionResponse(
        tier=tier,  # type: ignore[arg-type]
        confidence=round(float(probs[best_idx]), 6),
        probabilities={
            classes[i]: round(float(probs[i]), 6) for i in range(len(classes))
        },
        summary=TIER_SUMMARIES[tier],
        impacts=impacts,
        actions=actions,
    )


def _select_actions(tier: str, impacts: List[FactorImpact]) -> List[ActionStep]:
    chosen: List[ActionStep] = []
    for driver in impacts:
        if driver.impact > 0.12 and driver.key in ACTION_LIBRARY and len(chosen) < 3:
            chosen.append(ActionStep(**ACTION_LIBRARY[driver.key]))

    if not chosen:
        return [ActionStep(**step) for step in LOW_MAINTENANCE_STEPS]

    if tier == "High" and len(chosen) < 3:
        support_step = ACTION_LIBRARY["social_support"]
        if not any(c.title == support_step["title"] for c in chosen):
            chosen.append(ActionStep(**support_step))

    for fallback_key in ("sleep_hours", "leisure_balance", "study_hours"):
        if len(chosen) >= 3:
            break
        candidate = ACTION_LIBRARY[fallback_key]
        if not any(c.title == candidate["title"] for c in chosen):
            chosen.append(ActionStep(**candidate))

    return chosen[:3]


app = FastAPI(
    title="Smart Study API",
    description="Stateless local ML inference and explainability backend for Smart Study.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "model": "LogisticRegression",
        "features": ARTIFACTS["features"],
        "classes": ARTIFACTS["classes"],
        "n_samples": ARTIFACTS["n_samples"],
        "stateless": True,
    }


@app.get("/api/model-info")
def model_info() -> Dict[str, object]:
    return {
        "n_samples": ARTIFACTS["n_samples"],
        "cv_folds": ARTIFACTS["cv_folds"],
        "features": ARTIFACTS["features"],
        "classes": ARTIFACTS["classes"],
        "model_comparison": ARTIFACTS["model_comparison"],
        "class_distribution": ARTIFACTS["class_distribution"],
    }


@app.post("/api/predict", response_model=PredictionResponse)
def predict(payload: StressInput) -> PredictionResponse:
    return run_prediction(payload)


@app.post("/api/whatif", response_model=WhatIfResponse)
def whatif(payload: WhatIfRequest) -> WhatIfResponse:
    base_res = run_prediction(payload.baseline)
    mod_res = run_prediction(payload.modified)
    return WhatIfResponse(
        baseline=base_res,
        modified=mod_res,
        tier_changed=base_res.tier != mod_res.tier,
        high_prob_delta=round(mod_res.probabilities["High"] - base_res.probabilities["High"], 6),
        low_prob_delta=round(mod_res.probabilities["Low"] - base_res.probabilities["Low"], 6),
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


# Serve static frontend assets cleanly at root after API routes
app.mount("/", StaticFiles(directory=str(ROOT_DIR), html=True), name="static")
