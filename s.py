#creating UI interface with streamlit framework
import streamlit as st
import pandas as pd
import numpy as np
import datetime
import joblib

# Load the pre-trained model
model = joblib.load('Random_forest_model.pkl')

# Set the title of the app 
st.title('Residential Enery Consumption Prediction')


model_columns = [
    'num_occupants',
    'house_size_sqft',
    'monthly_income',
    'outside_temp_celsius',
    'year',
    'month',
    'day',
    'season',
    'heating_type_Electric',
    'heating_type_Gas',
    'heating_type_None',
    'cooling_type_AC',
    'cooling_type_Fan',
    'cooling_type_None',
    'manual_override_Y',
    'manual_override_N',
    'is_weekend',
    'temp_above_avg',
    'income_per_person',
    'square_feet_per_person',
    'high_income_flag',
    'low_temp_flag',
    'season_spring',
    'season_summer',
    'season_fall',
    'season_winter',
    'day_of_week_0',
    'day_of_week_6',
    'energy_star_home'
]




# Create input fields for user data
Number_of_occupants =  st.number_input("enter the Number of occupants",min_value=1) 
House_size_sqft = st.number_input("enter the House size in sqft",min_value=1000,value=5000)
Monthly_income = st.number_input("enter the Monthly income",min_value=1000,value=5000)
Outside_temp_celsius = st.number_input("enter the Outside temperature in celsius",min_value=-30,max_value=50)
Year = st.number_input("enter the Year",min_value=2000,value=2023)
Month = st.number_input("enter the Month",min_value=1,value=12) 
Day = st.number_input("enter the Day",min_value=1,max_value=31)

obj = datetime.date(Year, Month, Day)
day_of_week = obj.weekday()  # 0=Monday, 6=Sunday

if Month in [12, 1, 2]:
    Season_label = 'Winter'
elif Month in [3, 4, 5]:
    season_label = 'Summer'
elif Month in [6, 7, 8]:
    Season_label = 'Rainy'
elif Month in [9, 10, 11]:
    Season_label = 'Spring'

Heating_type = st.selectbox("Select the Heating Type", options=['Electric', 'Gas', 'None'])
Cooling_type = st.selectbox("Select the Cooling Type", options=['AC', 'Fan',    'None'])
Manual_override = st.selectbox("Select Manual Override", options=['Yes', 'No'])   
Energy_star_home = st.checkbox("Is it an Energy Star(Cerficate) home?", value=False)

#Derive additional features
#giving knowledge to the model about the data
is_weekend = int(day_of_week >=5)  # 0=Monday, 6=Sunday

Temp_above_avg = int(Outside_temp_celsius > 20)  # Assuming 20 degrees Celsius as average temperature

Income_per_person = Monthly_income / Number_of_occupants   

Square_feet_per_person = House_size_sqft / Number_of_occupants   

High_income_flag = int(Monthly_income > 5000)

Low_temp_flag = int(Outside_temp_celsius < 20)




#inputs to model
input_data = {

    'num_occupants':Number_of_occupants,
    'house_size_sqft':House_size_sqft,
    'monthly_income':Monthly_income,
    'outside_temp_celsius':Outside_temp_celsius,
    'year':Year,
    'month':Month,
    'day':Day,
    'season':{'Winter':1,'Summer':2,'Rainy':3,'Spring':4}[Season_label],
    'heating_type_Electric':int(Heating_type == "Electric"),
    'heating_type_Gas':int(Heating_type == "Gas"),
    'heating_type_None':int(Heating_type == "None"),
    'cooling_type_AC':int(Cooling_type == "AC"),
    'cooling_type_Fan':int(Cooling_type == "Fan"),
    'cooling_type_None':int(Cooling_type == "None"),
    'manual_override_Y':int(Manual_override == "Yes"),
    'manual_override_N':int(Manual_override == "No"),
    'is_weekend':is_weekend,
    'temp_above_avg':Temp_above_avg,
    'income_per_person':Income_per_person,
    'square_feet_per_person':Square_feet_per_person,
    'high_income_flag':High_income_flag,
    'low_temp_flag':Low_temp_flag,
    'season_spring':int(Season_label == 'Spring'),
    'season_summer':int(Season_label == 'Summer'),
    'season_fall':int(Season_label == 'Rainy'),
    'season_winter':int(Season_label == 'Winter'),
    'day_of_week_0':int(day_of_week == 0),
    'day_of_week_6':int(day_of_week ==6),
    'energy_star_home':Energy_star_home


}

input_data_df = pd.DataFrame([input_data])
input_data_df = input_data_df[model_columns]

if st.button(label = "predict"):
    prediction=model.predict(input_data_df)[0]    #- [0]:This accesses the first prediction in the returned array. If you fed multiple samples, predict() returns an array of predictions—this grabs the result for the first one.

    st.success(f"Predicted Enery Consumption: {prediction:.2f} kwh") #displays the output with 2 decimal places






