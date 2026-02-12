# ai-flight-decision-system

# files
app.py                    # Streamlit application
train_model.py            # Model training and evaluation script
utils.py                  # Prediction logic and AI integration
airports_by_country.py    # Airport dataset
flight_model.pkl          # Trained calibrated model
requirements.txt          # Project dependencies

# installation

pip install -r requirements.txt

# re-train model

python train_model.py

# run streamlit app (include .env file with group token key)

streamlit run app.py