import streamlit as st
import pickle
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from airports_by_country import airports_by_country
from utils import calculate_safety_probability, get_flight_ai_details

load_dotenv()

st.title("AI Flight Safety Decision System")

# load model once
with open("flight_model.pkl", "rb") as f:
    model = pickle.load(f)

# country selection
st.subheader("Select origin and destination countries")
country_options = ["Select Country"] + sorted(airports_by_country.keys())
origin_country = st.selectbox("Origin country", country_options, index=0)
destination_country = st.selectbox("Destination country", country_options, index=0)

# month selection
months = ["Select Month"] + [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

if origin_country != "Select Country" and destination_country != "Select Country":
    selected_month = st.selectbox("Select month of travel", months, index=0)
else:
    selected_month = "Select Month"

# block forward progress if month not selected
if selected_month == "Select Month":
    st.info("Please select a month to continue.")
    possible_routes = []
else:
    # generate possible airport-to-airport routes
    origin_airports = airports_by_country.get(origin_country, [])
    destination_airports = airports_by_country.get(destination_country, [])

    if origin_country == destination_country and len(origin_airports) == 1:
        st.warning("Only one airport registered for this location. Consider ground travel.")
        possible_routes = []
    else:
        possible_routes = [
            f"{o}-{d}" for o in origin_airports for d in destination_airports if o != d
        ]

    if not possible_routes:
        st.warning("No suitable airport combinations found.")
    else:
        st.success("Flight(s) found!")

        # collapsible flight details (with sliders and bar chart)
        st.subheader("Available Flights")
        for route in possible_routes:
            with st.expander(f"Flight: {route}", expanded=False):
                origin, dest = route.split("-")
                flight_info = get_flight_ai_details(origin, dest, selected_month)

                # basic flight info
                st.write(f"**Origin Airport:** {origin}")
                st.write(f"**Destination Airport:** {dest}")
                st.write(f"**Distance:** {flight_info['distance']} miles")
                st.write(f"**Transfers:** {flight_info['transfers']}")
                if flight_info['transfer_airports']:
                    st.write(f"Transfer Airports: {', '.join(flight_info['transfer_airports'])}")
                st.write(f"**Historical Safety:** {flight_info['safety_label']} ({flight_info['incidents_per_1000']} incidents per 1000 flights)")
                st.write(f"**Typical Weather:** {flight_info['weather_label']}")
                if isinstance(flight_info['avg_wind'], dict):
                    for airport, wind in flight_info['avg_wind'].items():
                        st.write(f"Average Wind at {airport}: {wind}")
                if isinstance(flight_info['avg_visibility'], dict):
                    for airport, vis in flight_info['avg_visibility'].items():
                        st.write(f"Average Visibility at {airport}: {vis}")

                # flight-specific sliders
                st.write("---")
                st.write("### Adjust Flight Conditions")

                wind_speed = st.slider(f"Wind Speed (knots) for {route}", 0, 80, key=f"wind_{route}")
                visibility = st.slider(f"Visibility (miles) for {route}", 0, 10, key=f"vis_{route}")
                aircraft_type = st.selectbox(f"Aircraft Type for {route}", ["Small Plane", "Jet", "Helicopter"], key=f"aircraft_{route}")

                threshold = st.slider(
                    f"Confidence threshold for SAFE ({route})",
                    0.0, 1.0, 0.8, 0.05,
                    key=f"threshold_{route}"
                )

                use_ai = st.toggle(f"Enable AI explanation for {route}", key=f"ai_toggle_{route}")

                # calculate and display safety probability
                result = calculate_safety_probability(
                    route=route,
                    wind=wind_speed,
                    visibility=visibility,
                    aircraft_type=aircraft_type,
                    model=model,
                    threshold=threshold,
                    #use_ai=False
                    use_ai=use_ai
                )

                st.write(f"**Predicted Safety Probability:** {round(result['prob_safe'], 2)}")
                if use_ai and result["lower_bound"] is not None:
                    st.write(f"Uncertainty Range: {round(result['lower_bound'], 2)} – {round(result['upper_bound'], 2)}")
                st.write(f"Recommendation: **{result['recommendation']}**")
                if use_ai:
                    st.write(result["explanation"])

                # bar chart
                fig, ax = plt.subplots()
                ax.bar(["Safe", "Risky"], [result["prob_safe"], 1 - result["prob_safe"]], color=["green", "red"])
                if use_ai and result["lower_bound"] is not None:
                    ax.axhline(result["lower_bound"], linestyle="--", color="blue")
                    ax.axhline(result["upper_bound"], linestyle="--", color="blue")
                ax.set_ylim(0, 1)
                ax.set_ylabel("Probability")
                ax.set_title(f"Safety Probabilities for {route}")
                st.pyplot(fig)
