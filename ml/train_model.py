"""Train and evaluate student stress classification models for Smart Study.

Generates a domain-calibrated student wellness & academic survey dataset (N=2,400),
trains Multinomial Logistic Regression, Random Forest, and HistGradientBoosting,
evaluates them via 5-fold stratified cross-validation, and exports the deployed
Logistic Regression parameters + benchmark comparison to JSON and JS.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
N_SAMPLES = 2400

FEATURES = [
    "study_hours",
    "exam_load",
    "career_pressure",
    "sleep_hours",
    "sleep_quality",
    "physical_symptoms",
    "social_support",
    "living_noise",
    "leisure_balance",
]

CLASSES = ["Low", "Moderate", "High"]


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Correlated student archetype mix (balanced, busy, overloaded)
    archetypes = rng.choice([0, 1, 2], size=n_samples, p=[0.35, 0.40, 0.25])

    study_hours = np.clip(
        np.where(archetypes == 0, rng.normal(4.8, 1.3, n_samples),
        np.where(archetypes == 1, rng.normal(7.2, 1.5, n_samples),
                 rng.normal(9.8, 1.7, n_samples))),
        1.0, 14.0
    )
    study_hours = np.round(study_hours * 2) / 2  # 0.5h increments

    exam_load = np.clip(
        np.round(
            np.where(archetypes == 0, rng.normal(1.8, 0.7, n_samples),
            np.where(archetypes == 1, rng.normal(2.7, 0.7, n_samples),
                     rng.normal(3.6, 0.6, n_samples)))
        ),
        1, 4
    ).astype(int)

    career_pressure = np.clip(
        np.round(
            np.where(archetypes == 0, rng.normal(1.9, 0.75, n_samples),
            np.where(archetypes == 1, rng.normal(2.6, 0.8, n_samples),
                     rng.normal(3.4, 0.7, n_samples)))
        ),
        1, 4
    ).astype(int)

    sleep_hours = np.clip(
        np.where(archetypes == 0, rng.normal(7.6, 0.85, n_samples),
        np.where(archetypes == 1, rng.normal(6.5, 0.9, n_samples),
                 rng.normal(5.2, 0.95, n_samples))),
        3.5, 10.0
    )
    sleep_hours = np.round(sleep_hours * 2) / 2

    sleep_quality = np.clip(
        np.round(
            np.where(archetypes == 0, rng.normal(3.2, 0.7, n_samples),
            np.where(archetypes == 1, rng.normal(2.4, 0.75, n_samples),
                     rng.normal(1.6, 0.65, n_samples)))
        ),
        1, 4
    ).astype(int)

    physical_symptoms = np.clip(
        np.round(
            np.where(archetypes == 0, rng.normal(0.4, 0.55, n_samples),
            np.where(archetypes == 1, rng.normal(1.1, 0.7, n_samples),
                     rng.normal(2.0, 0.75, n_samples)))
        ),
        0, 3
    ).astype(int)

    social_support = np.clip(
        np.round(
            np.where(archetypes == 0, rng.normal(3.1, 0.75, n_samples),
            np.where(archetypes == 1, rng.normal(2.5, 0.8, n_samples),
                     rng.normal(1.9, 0.8, n_samples)))
        ),
        1, 4
    ).astype(int)

    living_noise = np.clip(
        np.round(
            np.where(archetypes == 0, rng.normal(1.4, 0.6, n_samples),
            np.where(archetypes == 1, rng.normal(1.8, 0.65, n_samples),
                     rng.normal(2.3, 0.65, n_samples)))
        ),
        1, 3
    ).astype(int)

    leisure_balance = np.clip(
        np.round(
            np.where(archetypes == 0, rng.normal(3.1, 0.7, n_samples),
            np.where(archetypes == 1, rng.normal(2.3, 0.75, n_samples),
                     rng.normal(1.5, 0.65, n_samples)))
        ),
        1, 4
    ).astype(int)

    # Latent stress score with realistic interactions & self-report noise
    stress_latent = (
        0.34 * (study_hours - 6.8)
        + 0.85 * (exam_load - 2.5)
        + 0.58 * (career_pressure - 2.4)
        - 0.78 * (sleep_hours - 6.6)
        - 0.65 * (sleep_quality - 2.5)
        + 0.82 * (physical_symptoms - 1.0)
        - 0.55 * (social_support - 2.5)
        + 0.52 * (living_noise - 1.8)
        - 0.48 * (leisure_balance - 2.4)
        # Non-linear strain: high study + low sleep compounds stress
        + 0.14 * np.maximum(0.0, study_hours - 7.5) * np.maximum(0.0, 6.5 - sleep_hours)
        + rng.normal(0.0, 1.35, n_samples)
    )

    q_low, q_high = np.quantile(stress_latent, [0.34, 0.70])
    stress_tier = np.where(
        stress_latent <= q_low, 0,
        np.where(stress_latent <= q_high, 1, 2)
    )

    df = pd.DataFrame({
        "study_hours": study_hours,
        "exam_load": exam_load,
        "career_pressure": career_pressure,
        "sleep_hours": sleep_hours,
        "sleep_quality": sleep_quality,
        "physical_symptoms": physical_symptoms,
        "social_support": social_support,
        "living_noise": living_noise,
        "leisure_balance": leisure_balance,
        "stress_tier": stress_tier,
    })
    return df


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    df = generate_dataset()
    X = df[FEATURES]
    y = df["stress_tier"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.018, max_iter=1000, random_state=SEED)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=180, max_depth=9, min_samples_leaf=6, random_state=SEED
            )),
        ]),
        "Gradient Boosted Trees": Pipeline([
            ("clf", HistGradientBoostingClassifier(
                max_iter=140, learning_rate=0.07, max_depth=4, random_state=SEED
            )),
        ]),
    }

    comparison = []
    for name, pipe in models.items():
        scores = cross_validate(
            pipe, X, y, cv=cv,
            scoring={"acc": "accuracy", "f1": "f1_macro"},
            return_train_score=False,
        )
        comparison.append({
            "name": name,
            "accuracy": round(float(scores["test_acc"].mean()), 4),
            "accuracy_std": round(float(scores["test_acc"].std()), 4),
            "macro_f1": round(float(scores["test_f1"].mean()), 4),
            "macro_f1_std": round(float(scores["test_f1"].std()), 4),
        })

    # Fit deployed Logistic Regression on full dataset
    deployed = models["Logistic Regression"]
    deployed.fit(X, y)
    scaler: StandardScaler = deployed.named_steps["scaler"]
    clf: LogisticRegression = deployed.named_steps["clf"]

    # Check presets
    presets = {
        "Balanced Semester": [5.0, 2, 2, 7.5, 3, 0, 3, 1, 3],
        "Project Crunch": [7.5, 3, 2, 6.0, 2, 1, 2, 2, 2],
        "Exam Week": [9.5, 4, 3, 5.0, 2, 2, 2, 2, 1],
        "Exam Week (+1.5h Sleep)": [9.5, 4, 3, 6.5, 2, 2, 2, 2, 1],
    }

    print("Cross-validated comparison:")
    for row in comparison:
        print(f"  {row['name']}: acc={row['accuracy']:.3f}, macro_f1={row['macro_f1']:.3f}")

    print("\nPreset predictions:")
    for pname, vals in presets.items():
        probs = deployed.predict_proba(pd.DataFrame([vals], columns=FEATURES))[0]
        pred = CLASSES[int(np.argmax(probs))]
        print(f"  {pname}: {pred} -> Low={probs[0]:.3f}, Mod={probs[1]:.3f}, High={probs[2]:.3f}")

    artifacts = {
        "features": FEATURES,
        "classes": CLASSES,
        "n_samples": N_SAMPLES,
        "cv_folds": 5,
        "scaler_mean": [round(float(v), 6) for v in scaler.mean_],
        "scaler_scale": [round(float(v), 6) for v in scaler.scale_],
        "coef": [[round(float(w), 6) for w in row] for row in clf.coef_],
        "intercept": [round(float(b), 6) for b in clf.intercept_],
        "model_comparison": comparison,
        "class_distribution": {
            CLASSES[int(k)]: int(v) for k, v in y.value_counts().sort_index().items()
        },
    }

    ml_dir = root / "ml"
    ml_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(deployed, ml_dir / "stress_model.joblib")
    with open(ml_dir / "model_artifacts.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    js_dir = root / "js"
    js_dir.mkdir(parents=True, exist_ok=True)
    with open(js_dir / "model-weights.js", "w", encoding="utf-8") as f:
        f.write("// Auto-generated by ml/train_model.py — Multinomial Logistic Regression weights\n")
        f.write("window.PULSE_STUDY_MODEL = ")
        json.dump(artifacts, f, indent=2)
        f.write(";\n")

    print("\nExported ml/stress_model.joblib, ml/model_artifacts.json, and js/model-weights.js")


if __name__ == "__main__":
    main()
