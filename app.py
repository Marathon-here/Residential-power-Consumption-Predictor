import streamlit as st
import pandas as pd
import numpy as np
import datetime
import joblib

#  Add custom background and font styling
# Background & Styling
st.markdown("""
<style>
.stApp {
    background-image: url("https://images.unsplash.com/photo-1647863076675-e4f19e8e8feb?q=80&w=1332&auto=format&fit=crop&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    min-height: 100vh;
}

/* Sidebar background image */
[data-testid="stSidebar"] {
    background-image: url("https://images.unsplash.com/photo-1647863076675-e4f19e8e8feb?q=80&w=1332&auto=format&fit=crop&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    color: white;
}

/* Optional: make sidebar text readable */
[data-testid="stSidebar"] .css-1v3fvcr, 
[data-testid="stSidebar"] .css-1cpxqw2, 
[data-testid="stSidebar"] .css-1d391kg {
    color: white !important;
}




</style>
""", unsafe_allow_html=True)



# Load model
model = joblib.load('Random_forest_model.pkl')

# Sidebar Navigation
st.sidebar.title("🌟 Navigate")
selected_page = st.sidebar.selectbox("Select a Page", [" Home", " Prediction", "📊 Dashboard"])

# ────────────── HOME ────────────── #
if selected_page == " Home":
    st.title("Residential Energy Consumption Predictor")
    st.markdown("""
    Welcome to the Residential Energy Scanner App!  
    This tool predicts household electricity usage based on lifestyle, weather, and housing factors.

    🔍 Navigate to the Prediction page to get started, or visit the Dashboard for metrics and insights.
    """)

# ────────────── 🔎PREDICTION ────────────── #
elif selected_page == " Prediction":
    st.title("Predict Monthly Energy Consumption")

    # Inputs
    num_occupants = st.number_input(" Number of occupants", min_value=1)
    house_size_sqft = st.number_input(" House size in sqft", min_value=1000, value=5000)
    monthly_income = st.number_input(" Monthly income", min_value=1000, value=5000)
    outside_temp = st.number_input(" Outside temperature (°C)", min_value=-30, max_value=50)
    year = st.number_input("📅 Year", min_value=2000, value=2023)
    month = st.number_input("🗓️ Month", min_value=1, value=12)
    day = st.number_input("🗓️ Day", min_value=1, max_value=31)

    date_obj = datetime.date(year, month, day)
    day_of_week = date_obj.weekday()

    if month in [12, 1, 2]: season_label = 'Winter'
    elif month in [3, 4, 5]: season_label = 'Summer'
    elif month in [6, 7, 8]: season_label = 'Rainy'
    elif month in [9, 10, 11]: season_label = 'Spring'

    heating_type = st.selectbox(" Heating Type", ['Electric', 'Gas', 'None'])
    cooling_type = st.selectbox(" Cooling Type", ['AC', 'Fan', 'None'])
    manual_override = st.selectbox("Manual Override", ['Yes', 'No'])
    energy_star_home = st.checkbox("Energy Star Certified")
    
    model_choice = st.selectbox("📦 Choose Model", ["Random Forest", "Linear Regression"])
    if model_choice == "Random Forest":
        model = joblib.load("Random_forest_model.pkl")
    else:
        model = joblib.load("Linear-model.pkl")


    # Derived features
    is_weekend = int(day_of_week >= 5)
    temp_above_avg = int(outside_temp > 20)
    income_per_person = monthly_income / num_occupants
    sqft_per_person = house_size_sqft / num_occupants
    high_income_flag = int(monthly_income > 5000)
    low_temp_flag = int(outside_temp < 20)

    input_data = {
        'num_occupants': num_occupants,
        'house_size_sqft': house_size_sqft,
        'monthly_income': monthly_income,
        'outside_temp_celsius': outside_temp,
        'year': year, 'month': month, 'day': day,
        'season': {'Winter':1,'Summer':2,'Rainy':3,'Spring':4}[season_label],
        'heating_type_Electric': int(heating_type == "Electric"),
        'heating_type_Gas': int(heating_type == "Gas"),
        'heating_type_None': int(heating_type == "None"),
        'cooling_type_AC': int(cooling_type == "AC"),
        'cooling_type_Fan': int(cooling_type == "Fan"),
        'cooling_type_None': int(cooling_type == "None"),
        'manual_override_Y': int(manual_override == "Yes"),
        'manual_override_N': int(manual_override == "No"),
        'is_weekend': is_weekend,
        'temp_above_avg': temp_above_avg,
        'income_per_person': income_per_person,
        'square_feet_per_person': sqft_per_person,
        'high_income_flag': high_income_flag,
        'low_temp_flag': low_temp_flag,
        'season_spring': int(season_label == 'Spring'),
        'season_summer': int(season_label == 'Summer'),
        'season_fall': int(season_label == 'Rainy'),
        'season_winter': int(season_label == 'Winter'),
        'day_of_week_0': int(day_of_week == 0),
        'day_of_week_6': int(day_of_week == 6),
        'energy_star_home': int(energy_star_home)
    }

    model_columns = [
        'num_occupants','house_size_sqft','monthly_income','outside_temp_celsius',
        'year','month','day','season','heating_type_Electric','heating_type_Gas',
        'heating_type_None','cooling_type_AC','cooling_type_Fan','cooling_type_None',
        'manual_override_Y','manual_override_N','is_weekend','temp_above_avg',
        'income_per_person','square_feet_per_person','high_income_flag','low_temp_flag',
        'season_spring','season_summer','season_fall','season_winter',
        'day_of_week_0','day_of_week_6','energy_star_home'
    ]

    input_df = pd.DataFrame([input_data])
    input_df = input_df[model_columns]

    if st.button(" Predict Now"):
        prediction = model.predict(input_df)[0]
        st.success(f"⚡ Estimated Energy Consumption: {prediction:.2f} kWh")

        st.markdown("###  Why this consumption?")
        st.markdown(f"""
        • **House size** of {house_size_sqft} sqft and **{num_occupants} residents** suggest baseline usage.  
        • **{season_label} season** with {outside_temp}°C affects heating/cooling needs.  
        • Heating: `{heating_type}` | Cooling: `{cooling_type}`  
        • Income/person: ${income_per_person:.2f}  
        • Weekend flag: `{bool(is_weekend)}`, Manual Override: `{manual_override}`
        """)

# ────────────── 📊 DASHBOARD ────────────── #
elif selected_page == "📊 Dashboard":
    st.title("📊 Energy Metrics Dashboard")

    st.metric("⚡ Typical Usage (Monthly)", "540.7 kWh", "-2.3% from average")
    st.metric("🌡️ Avg Temp Impact", "22.3°C", "+1.1°C")
    st.metric("💰 Avg Household Income", "$5100", "-$100")
    st.metric("🏠 Avg House Size", "4200 sqft", "+150 sqft")

    st.markdown("---")
    st.markdown("### 🔍 Seasonal Energy Trend")
    season_df = pd.DataFrame({
        "Season": ["Winter", "Spring", "Summer", "Rainy"],
        "Avg kWh": [580, 520, 510, 560]
    })
    st.bar_chart(season_df.set_index("Season"))

    st.markdown("### 🧩 Tip")
    st.info("💡 Consider scheduling temperature-based overrides during weekends or cold spells to reduce unnecessary spikes.")

