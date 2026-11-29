# AI Flight Decision System

A Streamlit prototype that explores a design question: **when should an AI system make a recommendation, and when should it defer to a human?** It pairs a calibrated safety classifier with an uncertainty band and LLM-generated explanations, and recommends a flight only when its confidence clears a threshold the user controls.

![Route selection](screenshot-routes.png)

*Choose countries and a month to generate airport-to-airport routes.*

![Safety prediction and recommendation](screenshot-decision.png)

*Example run for a small plane in 45 knots of wind and 5 miles of visibility with a 0.80 confidence threshold: the model gives a 0.20 safety probability, the dashed lines show the uncertainty range, and the system recommends caution. (The AI explanation is unavailable here because no access token was set.)*

Final project for an undergraduate Artificial Intelligence course, completed as a group project with Tamara Jaber and Franklin Udensi. I wrote the code for the application and the model (see [My role](#my-role)).

## What it does

1. **Route selection.** Pick an origin country, a destination country, and a month of travel. The app generates the possible airport-to-airport routes.
2. **Flight briefing.** For each route, an LLM (called through a course-provided proxy) returns a structured JSON briefing: approximate distance, transfers, a qualitative safety label, and typical weather for that month. Malformed responses are caught and replaced with safe fallback values.
3. **Safety prediction.** Adjust wind speed, visibility, and aircraft type. A trained classifier estimates the probability that conditions are safe.
4. **Decision layer.** A confidence-threshold slider turns that probability into a recommendation: `SAFE`, `CAUTION`, or `RISKY`. In AI mode, the system also computes an uncertainty band and returns `UNCERTAIN – DEFER TO HUMAN` when the threshold falls inside that band.
5. **Explanation.** The LLM writes a short explanation of whether the system should recommend the flight or defer, taking uncertainty into account.

## How the model works

`train_model.py` generates a synthetic dataset of 1,000 samples (wind, visibility, aircraft type, precipitation, storm indicator), trains three models (logistic regression, random forest, gradient boosting), and compares them on accuracy and ROC-AUC on a held-out test set. The best model by ROC-AUC is wrapped in sigmoid probability calibration and saved to `flight_model.pkl`, so the probabilities the app reports can be read as confidences rather than raw scores.

## Limitations

This is a prototype for exploring human-in-the-loop decision design, not a real safety tool, and it should not be used for any real flight decision.

- **Synthetic data.** The training labels come from a hand-written rule (for example, wind under 45 knots and visibility over 4 miles), so the high accuracy scores mostly show that the models can relearn that rule, not that they predict real-world safety.
- **Simulated uncertainty.** The uncertainty band is a random margin of 5 to 15 percent around the prediction, used to demonstrate the deferral logic. It is not estimated from the model.
- **LLM-generated briefings.** Distances, safety labels, incident rates, and weather in the flight briefing are LLM estimates and are not verified against real data.

## Design reflections

The project was framed around three questions from the course. On **responsibility**, the deferral mechanism is meant to keep accountability with human operators instead of the AI alone, since even a well-designed system only shifts the context in which a person decides. On **codability**, safety had to be reduced to a few measurable variables (wind, visibility, aircraft type), while factors like pilot judgment, maintenance quality, and rare emergencies can't be captured, which creates blind spots. On **replacement**, the system is designed to support pilots and controllers rather than replace the nuanced judgment they exercise under uncertainty.

A practical lesson was that generative AI can't be treated as a deterministic component: LLM output for weather and incident data was sometimes malformed or inconsistent, so it needed parsing, validation, and fallback logic before the rest of the code could rely on it.

## Tech stack

Python, Streamlit, scikit-learn, NumPy, Matplotlib, Requests, python-dotenv

## Getting started

Requires Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

The AI briefing and explanation features call a course-provided proxy and need an access token. Copy `.env.example` to `.env` and fill in the token:

```
CLASS_GROUP_TOKEN=your_token_here
```

Without a token, the app still runs, but the AI features fall back to placeholder text.

To retrain the model (optional, a trained model is included):

```bash
python train_model.py
```

To run the app:

```bash
streamlit run app.py
```

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface |
| `train_model.py` | Synthetic data generation, model training, comparison, and calibration |
| `utils.py` | Prediction and deferral logic, LLM proxy calls, flight briefing parsing |
| `airports_by_country.py` | Airport dataset used to build routes |
| `flight_model.pkl` | Trained, calibrated model |

## My role

This was a three-person group project, and I wrote the code for the application and model: the Streamlit interface, the synthetic data generation and model training and calibration, the threshold and deferral logic, and the LLM prompts with their JSON parsing and fallbacks.

## Possible next steps

- Train on real weather and incident data from live weather APIs and official aviation datasets instead of a synthetic rule.
- Estimate uncertainty from the model itself, for example with Bayesian methods, an ensemble, or conformal prediction, rather than simulating it.
- Validate LLM output automatically and cache responses so adjusting a slider doesn't trigger a new API call.
- Add a map-based visualization of routes and dynamic scenario simulation (weather changes, delays, reroutes).
- Add tests for the threshold and deferral logic.
