# India Air Quality Index (AQI) Prediction System

### *Work-based Professional Project in Computer Science (I)*

---

## Institutional Information

* **University:** Delta University for Science and Technology
* **Faculty:** Faculty of Artificial Intelligence
* **Academic Year:** 2025 – 2026
* **Supervisor:** Prof. Dr. Riham El-Sheikh

---

## Project Team Members

| Name                              |        ID        | Role                  |
| :-------------------------------- | :---------------: | :-------------------- |
| **Youssef Mohamed Elsayed** | **4241151** | **Team Leader** |
| Mahmoud Safwat Samy               |      4241067      | Team Member           |
| Amr Mohamed Elsayed               |      4241068      | Team Member           |

---

## Project Abstract

Air pollution is a critical global challenge affecting human health. This project develops a **Machine Learning-based system** to predict Air Quality Index (AQI) values using historical data from India (2023–2025). The system analyzes pollution patterns (PM2.5, PM10, CO, etc.) to provide accurate forecasts, supporting environmental monitoring through an interactive web application.

---

## Current Problems & Proposed Solutions

### **Current Problems:**

* Most existing AQI systems only display current levels without forecasting.
* Lack of accessible, data-driven predictive tools for the public.
* Complex nonlinear relationships between different pollutants and locations.

### **Proposed Solutions:**

* Using **Ensemble Learning** (Random Forest) for high-accuracy predictions.
* Developing an **Interactive Web Dashboard** using Streamlit.
* Providing automated classification for Air Quality Status (Good, Moderate, etc.).

---

## Dataset & Features

* **Source:** [India AQI Dataset (2023-2025) - Kaggle](https://www.kaggle.com/datasets/saikiranudayana/india-air-quality-index-aqi-dataset-20232025)
* **Total Records:** 235,785 entries.
* **Coverage:** 32 States and 291 Cities.
* **Key Features:** `state`, `area`, `monitoring_stations`, `prominent_pollutants`, `year`, `month`, `day`.

---

## Model Performance & Selection

We evaluated multiple regression models to find the best fit for the data:

| Model                             | Mean Absolute Error (MAE) |   R² Score   |
| :-------------------------------- | :-----------------------: | :------------: |
| Linear Regression                 |           28.5           |      0.71      |
| Decision Tree Regressor           |           18.2           |      0.85      |
| **Random Forest Regressor** |      **12.40**      | **0.94** |

> **Result:** The **Random Forest Regressor** (80 Estimators) was selected as the final model, explaining **94%** of the AQI variability.

---

## Project Structure

```text
AQI_Prediction_App/
├── data/                  # Contains aqi.csv (Dataset)
├── models/                # Saved pkl files (Model & Encoders)
│   ├── aqi_random_forest_model.pkl
│   └── encoders.pkl
├── notebooks/             # Research & Training (AQI_Prediction_Model.ipynb)
├── web_app/               # Streamlit Deployment Code
│   ├── venv/              # Local environment (Ignored in Git)
│   └── app.py             # Web App Script
├── .gitignore             # Git ignore rules
├── requirements.txt       # Dependencies (Pandas, Scikit-learn, etc.)
└── README.md              # Project Documentation
```

---



## How to Install and Run

### 1. Clone the Repository

**Bash**

```
git clone https://github.com/YOUSSEF01234587/AQI-Prediction-AI.git
cd AQI-Prediction-AI
```

### 2. Install Dependencies

**Bash**

```
pip install -r requirements.txt
```

### 3. Launch the Web Application

**Bash**

```
streamlit run web_app/app.py
```

---



## Tech Stack Used

* **Backend:** Python (Pandas, NumPy, Scikit-learn)
* **Frontend:** Streamlit Framework
* **Visualization:** Matplotlib, Seaborn
* **Model Management:** Joblib

---

## Future Work

* Integration with live IoT sensors for real-time data.
* Implementing Deep Learning (LSTM) for time-series forecasting.
* Global expansion of the dataset beyond India
