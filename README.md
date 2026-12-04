# 🚗 Pakistan Used Car Price Predictor

A machine learning web app that estimates the price (in **lakh PKR**) of a used car in Pakistan from its model, year, mileage and fuel type.

Built as part of **CS-3105 Machine Learning Lab · Lab 06: Multiple Linear Regression**.

**🔗 Live demo:** _add your Streamlit link here after deploying_

---

## 📌 About the model

- **Algorithm:** Multiple Linear Regression, fitted by Ordinary Least Squares (OLS), with one-hot encoded categorical features (scikit-learn `LinearRegression`)
- **Target:** `Price_lakh` (price in lakh PKR)
- **Features:** `Age`, `KM_k` (km driven in thousands), `CNG` (1 = CNG, 0 = petrol) and the car `Model` (one-hot encoded, Alto is the baseline)
- **Data:** cleaned OLX Pakistan used-car ads, 3,828 ads after filtering
- **Cars covered:** Alto, Mehran VXR, Cultus VXR, City IVTEC, Civic, Corolla GLI
- **Filters:** cash ads, years 2005–2018, petrol or CNG, price 1–40 lakh, 1,000–300,000 km

The normal equation `b = (XᵀX)⁻¹ Xᵀy` was also coded by hand in NumPy and matches scikit-learn exactly.

## 📊 Results

Evaluated on the same held-out test set (766 ads, 80/20 split, `random_state=42`):

| Model | Features | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Simple (Age only) | 1 | 3.08 lakh | 3.88 | 0.54 |
| **Multiple (all features)** | 8 | **1.24 lakh** | **1.83** | **0.90** |

In plain words: a typical estimate is off by about **±1.2 lakh**, and the model removes about 90 % of the error you would make by always guessing the average price.

Selected coefficients (all compared with an Alto, with the other features held fixed):

| Feature | Effect on predicted price |
|---|---|
| Age | −0.68 lakh per year |
| KM_k | −0.0118 lakh per 1,000 km (about 1.2 lakh per 100,000 km) |
| CNG | −0.10 lakh vs petrol |
| Civic | +8.93 lakh |
| Corolla GLI | +6.83 lakh |
| City IVTEC | +5.21 lakh |
| Cultus VXR | +0.26 lakh |
| Mehran VXR | −2.98 lakh |

## 🗂️ Repository structure

```
Pakistan-Used-Car-Price-Predictor/
├── app.py                    # Streamlit web app
├── car_price_model.joblib    # trained model
├── columns.joblib            # training column order (needed for prediction)
├── requirements.txt          # Python dependencies
├── Lab06.ipynb               # full notebook: analysis, normal equation, evaluation
└── README.md
```

## ▶️ Run it locally

```bash
# 1. clone the repo
git clone https://github.com/CodeZulqarnain/Pakistan-Used-Car-Price-Predictor.git
cd Pakistan-Used-Car-Price-Predictor

# 2. install dependencies
pip install -r requirements.txt

# 3. start the app
streamlit run app.py
```

Then open the link shown in the terminal (usually http://localhost:8501).

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, choose this repository, and set the main file to `app.py`.
4. Click **Deploy**.

> Note: `requirements.txt` pins the scikit-learn version the model was saved with. Do not change it, or the model may fail to load.

## ⚠️ Limitations

- Valid only for the six car models above, years 2005–2018, petrol or CNG.
- One age and mileage slope is assumed for every car model (the model name only shifts the price up or down); in reality expensive cars lose more lakh per year.
- Errors are larger for expensive cars.
- It does not know condition, city, trim or accident history.
- In the dataset, `Age = 2020 − Year`, so estimates reflect prices in the dataset period, not today's market.
- Some ads in the data contain obvious mistakes (for example a 2015 Civic listed at 2 lakh), which cause the largest errors.

## 🛠️ Built with

Python · pandas · NumPy · scikit-learn · matplotlib · Streamlit · joblib

## 🙋 Author

**Zulqarnain Mohi Ud Din** ([@CodeZulqarnain](https://github.com/CodeZulqarnain))
CS-3105 Machine Learning Lab · Lab Instructor: Engr. Muhammad Awais

## 📄 License

Educational project. Add a license of your choice (for example MIT) if you want others to reuse it.
