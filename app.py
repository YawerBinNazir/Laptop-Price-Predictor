import streamlit as st
import pickle
import numpy as np
import pandas as pd

# 1. Load the saved objects
# Make sure these files are in the same folder as app.py
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
all_columns = pickle.load(open('columns.pkl', 'rb'))

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻")

st.title("💻 Laptop Price Predictor")
st.write("Enter the specifications to get the estimated market price.")

st.divider()

# 2. User Inputs
col1, col2 = st.columns(2)

with col1:
    company = st.selectbox('Brand', ['HP', 'Dell', 'Lenovo', 'Apple', 'Asus', 'Acer', 'MSI', 'Toshiba', 'Other'])
    typename = st.selectbox('Type', ['Notebook', 'Gaming', 'Ultrabook', '2 in 1 Convertible', 'Workstation', 'Netbook'])
    cpu = st.selectbox('CPU Brand', ['Intel Core i7', 'Intel Core i5', 'Intel Core i3', 'AMD Processor', 'Other Intel Processor'])

with col2:
    ram = st.selectbox('RAM (GB)', [2, 4, 6, 8, 12, 16, 24, 32, 64])
    gpu = st.selectbox('GPU Brand', ['Intel', 'Nvidia', 'AMD'])
    touchscreen = st.selectbox('Touchscreen', ['No', 'Yes'])
    ips = st.selectbox('IPS Panel', ['No', 'Yes'])

col3, col4, col5 = st.columns(3)
with col3:
    ssd = st.selectbox('SSD (GB)', [0, 128, 256, 512, 1024])
with col4:
    hhd = st.selectbox('HDD (GB)', [0, 128, 256, 512, 1024, 2048])
with col5:
    ppi = st.number_input('PPI (Pixels Per Inch)', value=141.0)

st.divider()

# 3. Prediction Logic
if st.button('Predict Price'):
    # A. Convert 'Yes/No' to 1/0
    ts = 1 if touchscreen == 'Yes' else 0
    ips_panel = 1 if ips == 'Yes' else 0

    # B. Create a Dictionary for the input
    # Numerical columns first
    input_data = {
        'ppi': ppi,
        'Ram_GB': ram,
        'SSD': ssd,
        'HHD': hhd,
        'TouchScreen': ts,
        'Ips': ips_panel,
        'Company': company,
        'TypeName': typename,
        'Cpu': cpu,
        'Gpu_brand': gpu
    }

    # C. Handle One-Hot Encoding (The Professional Way)
    # Create a DataFrame with 1 row of user data
    input_df = pd.DataFrame([input_data])
    
    # Convert to dummies (This will create Company_HP, etc.)
    input_encoded = pd.get_dummies(input_df)

    # D. Align with Training Columns
    # Create a zero-filled dataframe with all the columns the model expects
    final_df = pd.DataFrame(0, index=[0], columns=all_columns)
    
    # Update the final_df with values from our encoded input
    for col in input_encoded.columns:
        if col in final_df.columns:
            final_df[col] = input_encoded[col][0]

    # E. Scaling (Only for numerical columns as per your training)
    num_cols = ['ppi', 'Ram_GB', 'SSD', 'HHD']
    final_df[num_cols] = scaler.transform(final_df[num_cols])

    # F. Predict & Inverse Log
    prediction_log = model.predict(final_df)
    final_price = np.exp(prediction_log)[0]

    st.success(f"### The predicted price for this laptop is: ₹{int(final_price):,}")