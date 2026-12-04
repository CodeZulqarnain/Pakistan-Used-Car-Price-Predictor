import streamlit as st, pandas as pd, joblib

model = joblib.load("car_price_model.joblib")
cols = joblib.load("columns.joblib")
REF_YEAR = 2020  # in the dataset, Age = 2020 - Year

st.title("Used Car Price Estimator (Pakistan)")
st.caption("Lab 06 · Multiple Linear Regression · trained on cleaned OLX ads")

car = st.selectbox("Car model", ["Alto", "Mehran VXR", "Cultus VXR", "City IVTEC", "Civic", "Corolla GLI"])
year = st.slider("Model year", 2005, 2018, 2015)
km = st.number_input("KMs driven", min_value=1000, max_value=300000, value=60000, step=1000)
fuel = st.radio("Fuel", ["Petrol", "CNG"], horizontal=True)

if st.button("Estimate price"):
    row = pd.DataFrame({"Age": [REF_YEAR - year], "KM_k": [km / 1000],
                        "CNG": [int(fuel == "CNG")], "Model": [car]})
    row = pd.get_dummies(row, columns=["Model"], dtype=int).reindex(columns=cols, fill_value=0)
    price = max(model.predict(row)[0], 0)
    st.success(f"Estimated price: {price:.1f} lakh")
    st.write("Typical error of this model: about ±1.2 lakh (test MAE 1.24).")

st.info("Valid only for these six models, years 2005–2018, petrol or CNG. "
        "It does not know condition, city or trim, and prices reflect the dataset period.")
