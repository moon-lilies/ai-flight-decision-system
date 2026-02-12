import os
import requests
import numpy as np
import json
from dotenv import load_dotenv

load_dotenv()
GROUP_TOKEN = os.getenv("CLASS_GROUP_TOKEN")
PROXY_URL = "https://AI-AnthroTinkering.pythonanywhere.com/api/respond"

def call_ai_proxy(prompt: str):
    if not GROUP_TOKEN:
        return "AI token not set. Using fallback explanation."
    
    headers = {
        "Authorization": f"Bearer {GROUP_TOKEN}",
        "Content-Type": "application/json"
    }
    
    payload = {"input": prompt}

    try:
        response = requests.post(PROXY_URL, json=payload, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()
        return data.get("text", "AI did not return any text.")
    except requests.exceptions.RequestException as e:
        return f"Could not reach AI server: {e} | Using fallback explanation"


def get_route_explanation(wind, visibility, aircraft_type):
    explanations = []

    # wind factor
    if wind > 60:
        explanations.append("High wind may make the flight risky")
    elif wind > 30:
        explanations.append("Moderate wind may affect flight stability")
    else:
        explanations.append("Wind conditions are favorable")

    # visibility factor
    if visibility < 2:
        explanations.append("Very low visibility increases risk")
    elif visibility < 5:
        explanations.append("Reduced visibility may require caution")
    else:
        explanations.append("Visibility is good for flying")

    # aircraft factor
    if aircraft_type == "Small Plane":
        explanations.append("Small aircraft are more affected by weather")
    elif aircraft_type == "Helicopter":
        explanations.append("Helicopters can handle some conditions but still need caution")
    else:
        explanations.append("Jet performance is suitable for most conditions")

    # combine into a single explanation
    return " | ".join(explanations)

def calculate_safety_probability(route, wind, visibility, aircraft_type, model, threshold, use_ai=False):
    
    aircraft_index = ["Small Plane", "Jet", "Helicopter"].index(aircraft_type)

    storm = 1 if wind > 60 else 0
    precipitation = 0  # or add a slider later

    features = np.array([[wind, visibility, aircraft_index, precipitation, storm]])

    prob_safe = model.predict_proba(features)[0][1]

    # baseline mode
    if not use_ai:
        if prob_safe >= threshold:
            recommendation = "SAFE"
        elif prob_safe <= (1 - threshold):
            recommendation = "RISKY – DEFER TO HUMAN"
        else:
            recommendation = "CAUTION – Check Conditions"

        return {
            "prob_safe": prob_safe,
            "lower_bound": None,
            "upper_bound": None,
            "recommendation": recommendation,
            "explanation": "Rule-based ML prediction without uncertainty modeling."
        }

    # AI mode (with uncertainty)
    # simulated uncertainty band (±5–15%)
    uncertainty_margin = np.random.uniform(0.05, 0.15)
    lower_bound = max(0, prob_safe - uncertainty_margin)
    upper_bound = min(1, prob_safe + uncertainty_margin)

    # defer logic: if threshold lies inside uncertainty band
    if lower_bound < threshold < upper_bound:
        recommendation = "UNCERTAIN – DEFER TO HUMAN"
    elif prob_safe >= threshold:
        recommendation = "SAFE"
    elif prob_safe <= (1 - threshold):
        recommendation = "RISKY"
    else:
        recommendation = "CAUTION"

    # AI explanation prompt
    prompt = f"""
    A flight safety model predicts probability of safe flight: {prob_safe:.2f}
    Uncertainty range: {lower_bound:.2f} to {upper_bound:.2f}
    Wind: {wind} knots
    Visibility: {visibility} miles
    Aircraft: {aircraft_type}

    Explain whether the AI system should recommend the flight or defer to a human,
    considering uncertainty and safety responsibility.
    Keep it concise.
    """

    explanation = call_ai_proxy(prompt)

    return {
        "prob_safe": prob_safe,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "recommendation": recommendation,
        "explanation": explanation
    }


def get_nearest_airports(city_name, airports_dict, top_n=1):
    """
    Returns the top_n nearest airports for a given city.
    For now, this is a simple match using city name in airport data.
    """
    city_name_lower = city_name.strip().lower()
    matches = [code for code, data in airports_dict.items() if city_name_lower in data['city'].lower()]

    if not matches:
        return []  # no matching airport found
    return matches[:top_n]

def get_flight_ai_details(origin_airport, destination_airport, month):
    """
    Uses the AI proxy to generate realistic flight details:
    - Distance
    - Transfers & transfer locations
    - Historical safety (qualitative + crash stats)
    - Typical weather for the month
    """

    # compose the prompt for the AI
    prompt = f"""
    You are an aviation safety AI. I need a detailed report for a flight from {origin_airport} to {destination_airport} in {month}.
    
    Please include:
    1. Approximate distance in miles.
    2. Whether the flight is direct or requires transfers, and specify the transfer airports if applicable.
    3. Historical safety of the route, using both a qualitative descriptor (Safe, Variable, Risky) and estimated crash incidents per 1000 flights.
    4. Typical weather conditions for this route during {month} (wind in knots, visibility in miles) and a short qualitative summary.

    Format your response as JSON with keys: distance, transfers, transfer_airports, safety_label, incidents_per_1000, weather_label, avg_wind, avg_visibility.
    """

    response = call_ai_proxy(prompt)

    # try to extract JSON from the response safely
    try:
        # if AI wrapped JSON in text, extract substring between first { and last }
        start = response.find("{")
        end = response.rfind("}") + 1

        if start != -1 and end != -1:
            json_str = response[start:end]
            flight_data = json.loads(json_str)
        else:
            raise ValueError("No JSON object found in response")

    except Exception:
        flight_data = {
            "distance": "Unavailable",
            "transfers": "Unavailable",
            "transfer_airports": [],
            "safety_label": "Unavailable",
            "incidents_per_1000": None,
            "weather_label": "Unavailable",
            "avg_wind": None,
            "avg_visibility": None
        }

    return flight_data

