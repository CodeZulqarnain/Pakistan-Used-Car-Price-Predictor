<div align="center">

<img src="assets/banner.svg" alt="Pakistan Used Car Price Predictor" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear%20Regression-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)
![R2](https://img.shields.io/badge/Test%20R%C2%B2-0.90-success?style=for-the-badge)
![MAE](https://img.shields.io/badge/Test%20MAE-1.24%20lakh-blue?style=for-the-badge)

### 🚗 Estimate the price of a used car in Pakistan in seconds

**[🔗 Live Demo](#-live-demo)** · **[📊 Results](#-results)** · **[⚙️ How it works](#️-how-it-works)** · **[▶️ Run locally](#️-run-locally)** · **[⚠️ Limitations](#️-limitations)**

</div>

---

## 📖 About

**Pakistan Used Car Price Predictor** is a machine learning web app that estimates the price (in **lakh PKR**) of a used car from its **model, year, mileage and fuel type**.

It was built for **CS-3105 Machine Learning Lab · Lab 06 (Multiple Linear Regression)** and then turned into a deployable **Streamlit** app. The model is trained on cleaned **OLX Pakistan** used-car ads.

| | |
|---|---|
| 🧠 **Algorithm** | Multiple Linear Regression, fitted by Ordinary Least Squares (OLS) |
| 🔤 **Text features** | One-hot encoding (`drop_first=True`, Alto is the baseline) |
| 🎯 **Target** | `Price_lakh` (price in lakh PKR) |
| 🚘 **Cars covered** | Alto · Mehran VXR · Cultus VXR · City IVTEC · Civic · Corolla GLI |
| 🗃️ **Training data** | 3,828 cash ads · 2005–2018 · petrol or CNG · 1–40 lakh · 1,000–300,000 km |

---

## 🌐 Live Demo

> 👉 **[Open the app](https://pakistan-used-car-price-predictor-hpjttj36vrxxkxw5bsbgvj
.streamlit.app)** 

---

## 📊 Results

<div align="center">
<img src="assets/results.svg" alt="Simple vs multiple model results" width="85%"/>
</div>

Both models were tested on the **same 766 held-out ads** (80/20 split, `random_state=42`).

| Model | Features | Test MAE | Test RMSE | Test R² |
|---|:---:|:---:|:---:|:---:|
| Simple (Age only) | 1 | 3.08 lakh | 3.88 | 0.54 |
| **Multiple (all features)** | **8** | **1.24 lakh** | **1.83** | **0.90** |

> 💡 **In plain words:** a typical estimate is off by about **±1.2 lakh**, and the model removes about **90 %** of the error you would make by always guessing the average price.

<details>
<summary><b>📐 Model coefficients (click to expand)</b></summary>

<br/>

Every coefficient is read **holding the other features fixed**. Car-model effects are compared with an **Alto** (the baseline).

| Feature | Effect on predicted price |
|---|---|
| Age | −0.68 lakh per year |
| KM_k | −0.0118 lakh per 1,000 km (≈ 1.2 lakh per 100,000 km) |
| CNG | −0.10 lakh vs petrol |
| Civic | +8.93 lakh |
| Corolla GLI | +6.83 lakh |
| City IVTEC | +5.21 lakh |
| Cultus VXR | +0.26 lakh |
| Mehran VXR | −2.98 lakh |

**Example:** a 2016 Civic, 60,000 km, petrol is predicted at **≈ 20.0 lakh**.

</details>

<details>
<summary><b>🔍 Normal equation, coded by hand (Corolla GLI, 2 features)</b></summary>

<br/>

The lab also solves the regression without a library, using

```
b = (XᵀX)⁻¹ Xᵀy
```

in NumPy (column of 1s → `XᵀX` → `Xᵀy` → `np.linalg.inv` → multiply). The result `b = [23.68, −0.990, −0.0115]` matches scikit-learn exactly (`np.allclose` is `True`).

Age and mileage are correlated (r = 0.695), so adding km to age improved test MAE only from 1.054 to 1.033 lakh. Most of what km says is already in age.

</details>

---

## ⚙️ How it works

```mermaid
flowchart LR
    A[🗃️ OLX Pakistan ads<br/>20,484 rows] --> B[🧹 Filter<br/>6 cars · cash · 2005-2018]
    B --> C[🔧 Features<br/>Age · KM_k · CNG · Model]
    C --> D[🔤 One-hot encode<br/>drop_first=True]
    D --> E[✂️ Split 80/20<br/>random_state=42]
    E --> F[🧠 LinearRegression<br/>OLS]
    F --> G[📏 Test MAE · RMSE · R²]
    F --> H[💾 joblib model]
    H --> I[🌐 Streamlit app]
    style F fill:#34d399,stroke:#065f46,color:#000
    style I fill:#60a5fa,stroke:#1e3a8a,color:#000
```

**Prediction in the app:** the user's inputs become a one-row table (`Age = 2020 − year`, `KM_k`, `CNG`, `Model`), which is one-hot encoded, aligned to the training columns with `.reindex(columns=..., fill_value=0)`, and passed to `model.predict(...)`.

---

## 🗂️ Repository structure

```text
Pakistan-Used-Car-Price-Predictor/
├── 📁 assets/
│   ├── banner.svg              # animated header
│   └── results.svg             # animated results chart
├── 📁 .streamlit/
│   └── config.toml             # dark theme settings
├── 🐍 app.py                    # Streamlit web app
├── 💾 car_price_model.joblib    # trained model
├── 💾 columns.joblib            # training column order (needed for prediction)
├── 📄 requirements.txt          # dependencies (scikit-learn version pinned)
├── 📓 Lab06.ipynb               # full notebook: analysis, normal equation, evaluation
└── 📘 README.md
```

---

## ▶️ Run locally

```bash
# 1. Clone
git clone https://github.com/CodeZulqarnain/Pakistan-Used-Car-Price-Predictor.git
cd Pakistan-Used-Car-Price-Predictor

# 2. (optional) virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **Create app** → choose this repository → main file: `app.py`.
4. Click **Deploy** and copy your public link into the [Live Demo](#-live-demo) section.

> ⚠️ `requirements.txt` pins the scikit-learn version the model was saved with. Do not change it, or the model may fail to load.

---

## ⚠️ Limitations

- 🚗 Valid only for the **six car models** above, **years 2005–2018**, **petrol or CNG**.
- 📈 One age and mileage slope is used for every car model, so the model name only shifts the price up or down. In reality expensive cars lose more lakh per year, and errors are larger for expensive cars.
- 🔧 It does **not** know condition, city, trim or accident history.
- 📅 In the dataset `Age = 2020 − Year`, so estimates reflect prices from the **dataset period**, not today's market.
- 🧾 Some ads contain obvious mistakes (for example a 2015 Civic listed at 2 lakh). These cause the largest errors.

## 🔭 Future improvements

- [ ] Add `Registered City` as a feature
- [ ] Separate depreciation per car model (Age × Model interaction)
- [ ] Log-price model for expensive cars
- [ ] Compare with Ridge and Random Forest
- [ ] FastAPI + Docker version for API use

---

## 🛠️ Built with

`Python` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib` · `Streamlit` · `joblib`

## 👤 Author

**ZULQARNAIN MOHI UD DIN | CodeZulqarnain** · [GitHub](https://github.com/CodeZulqarnain)
CS-3105 Machine Learning Lab · Lab Instructor: Engr. Muhammad Awais

<div align="center">

⭐ **If you found this useful, give the repo a star!** ⭐

</div>
