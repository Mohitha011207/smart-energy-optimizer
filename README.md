# ⚡ Smart Home Energy Optimizer

> AI-powered energy forecasting, peak/off-peak analysis, and smart savings recommendations for Indian households.

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=flat-square&logo=streamlit)
![Prophet](https://img.shields.io/badge/Prophet-ML-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📌 Overview

Smart Home Energy Optimizer is a machine learning web application that forecasts household energy consumption using Facebook's **Prophet** time series model. It provides personalized cost estimates, dynamic appliance usage breakdowns, and peak/off-peak tariff analysis — all with a fully customizable UI theme.

Built as a final year project for a college project expo.

---

## 🚀 Features

| Feature | Description |
|---|---|
| 📈 **Energy Forecasting** | Prophet model predicts daily kWh for up to 60 days |
| 🌡️ **Real Regressors** | Temperature, season, household size, weekend flag all feed into the model |
| 🔌 **Dynamic Appliance Graph** | Bar chart updates based on temperature, days, and household size |
| ⏰ **Peak/Off-Peak Analysis** | User sets their own tariff windows — cost split + appliance schedule generated |
| 💰 **Cost & Savings** | Daily and monthly cost estimates with optimization potential |
| 🤖 **AI Energy Advisor** | Context-aware tips based on city, temperature, and usage |
| 💬 **Energy Chatbot** | Data-aware assistant that answers questions about bills, appliances, peak hours |
| 🎨 **Theme Customizer** | 5 built-in presets + fully custom color picker |
| 📄 **Downloadable Report** | CSV export with all metrics including peak/off-peak breakdown |

---

## 🗂️ Project Structure

```
smart-energy-optimizer/
│
├── data/
│   └── smart_home_energy_consumption_large.csv   # Dataset (see below)
│
├── models/
│   ├── prophet_model.pkl       # Trained Prophet model (generated after training)
│   └── daily_stats.pkl         # Baseline stats (generated after training)
│
├── app/
│   ├── app.py                  # Streamlit frontend
│   └── predict.py              # Prediction logic, peak analysis, chatbot
│
├── model_training.ipynb        # Jupyter notebook for training the model
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/smart-energy-optimizer.git
cd smart-energy-optimizer
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the dataset
Download the dataset and place it at:
```
data/smart_home_energy_consumption_large.csv
```
> 📎 Dataset link: *(add your Google Drive or Kaggle link here)*

### 5. Train the model
Open and run all cells in:
```
model_training.ipynb
```
This generates `models/prophet_model.pkl` and `models/daily_stats.pkl`.

### 6. Run the app
```bash
streamlit run app/app.py
```

---

## 🧠 How the Model Works

The app uses **Facebook Prophet** — a time series forecasting model — trained on real household energy data.

Unlike a basic Prophet setup, this model uses **additional regressors** that actually affect predictions:

| Regressor | Effect |
|---|---|
| `temperature` | Higher temps increase AC/cooling load |
| `temp_squared` | Non-linear effect — extreme heat/cold spikes usage more |
| `household_size` | More people = more appliance usage |
| `season_encoded` | Winter/Summer/Spring/Fall affect heating and cooling |
| `is_weekend` | Weekends have different usage patterns |
| `month` | Captures annual seasonality |
| `avg_hour` | Peak usage time of day |

This means when you change the temperature slider from 20°C to 40°C, the **forecast actually changes** — it's not just a display update.

---

## ⏰ Peak / Off-Peak Analysis

Users set their own tariff windows using sliders:
- **Peak hours** (e.g. 6pm–10pm) → 50% more expensive per unit
- **Off-peak hours** (e.g. 12am–6am) → 30% cheaper per unit

The app then:
1. Splits daily cost across all three windows
2. Shows a donut chart of the cost breakdown
3. Generates a per-appliance schedule recommending **when to use each appliance**
4. Calculates how much you save by shifting flexible appliances (washing machine, dishwasher, oven, computer) to off-peak

---

## 🔌 Dynamic Appliance Breakdown

The appliance bar chart is **not static** — it recalculates every time you change:
- **Temperature** → AC usage rises sharply above 28°C; Heater rises below 18°C
- **Days** → Longer forecast affects cumulative usage slightly
- **Household size** → Larger households use more across all appliances

Bars are color-coded:
- 🔴 High (>2.5 kWh)
- 🟡 Medium (1–2.5 kWh)
- 🟢 Low (<1 kWh)

---

## 📦 Requirements

```
streamlit
prophet
pandas
numpy
matplotlib
plotly
scikit-learn
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 🖼️ Screenshots

> *(Add screenshots of your app here after running it)*
> Drag images into this section on GitHub

---

## 🏙️ Supported Cities

| City | Season Mapping |
|---|---|
| Hyderabad | Summer |
| Bangalore | Spring/Monsoon |
| Delhi | Winter |
| Mumbai | Summer |

---

## 📊 Dataset

The dataset contains smart home energy readings with the following columns:

| Column | Description |
|---|---|
| `Home ID` | Unique household identifier |
| `Appliance Type` | Type of appliance (AC, Heater, Fridge, etc.) |
| `Energy Consumption (kWh)` | Energy used per reading |
| `Date` + `Time` | Timestamp of reading |
| `Outdoor Temperature (°C)` | Temperature at time of reading |
| `Season` | Season label |
| `Household Size` | Number of people in home |

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 📄 License

MIT License — feel free to use and modify for your own projects.

---

## 👨‍💻 Author

Made with ☕ and a lot of debugging.  
**Uthukota Mohitha** 

> *"The best energy is the energy you don't waste."*