# Smart Home Energy Optimizer

An AI-driven application for forecasting household energy consumption, analyzing appliance usage, and optimizing electricity costs.

---

## Overview

The Smart Home Energy Optimizer is a machine learning-based web application designed to predict future energy consumption and provide actionable insights for efficient energy usage.

The system utilizes the Prophet time-series forecasting model to analyze historical consumption patterns and generate accurate predictions. In addition to forecasting, the application offers appliance-level analysis, cost estimation, and peak/off-peak tariff optimization.

The application is built with an interactive user interface using Streamlit, enabling users to explore predictions, adjust parameters, and receive intelligent recommendations.

---

## Key Features

- Energy consumption forecasting using Prophet (time-series model)
- Appliance-wise energy usage analysis
- Cost estimation with savings calculation
- Peak and off-peak tariff analysis
- Context-based recommendations (temperature, household size, city)
- Interactive dashboard with visualizations (Plotly)
- Downloadable reports in CSV format
- Basic chatbot for user queries

---

## Project Structure


smart-energy-optimizer/
│
├── app/
│ ├── app.py
│ └── predict.py
│
├── data/
│ └── smart_home_energy_consumption_large.csv
│
├── models/
│ ├── prophet_model.pkl
│ └── daily_stats.pkl
│
├── model_training.ipynb
├── requirements.txt
└── README.md


---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/smart-energy-optimizer.git
cd smart-energy-optimizer

Create a virtual environment:

python -m venv venv
venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt
Dataset

Download the dataset and place it in the following directory:

data/smart_home_energy_consumption_large.csv

Dataset source: (Add your Kaggle or Google Drive link here)

Model Training

Run the Jupyter Notebook:

model_training.ipynb

This will generate:

models/prophet_model.pkl
models/daily_stats.pkl
Running the Application
streamlit run app/app.py
Model Description

The application uses the Prophet model for time-series forecasting. The model is enhanced with additional regressors to improve prediction accuracy:

Temperature
Household size
Seasonal factors
Weekend indicators
Monthly trends

These features allow the model to adapt predictions based on real-world conditions rather than relying solely on historical trends.

Peak and Off-Peak Analysis

The application allows users to define custom tariff windows:

Peak hours (higher cost)
Off-peak hours (reduced cost)

Based on these inputs, the system:

Calculates cost distribution
Suggests optimal appliance usage schedules
Estimates potential savings
Technologies Used
Python
Pandas, NumPy
Prophet (Machine Learning)
Streamlit (Frontend)
Plotly (Visualization)
Scikit-learn (Evaluation)
Pickle (Model storage)
Future Enhancements

Uthukota Mohitha

1st year,2nd sem

License

This project is intended for academic and educational purposes.


---

# ✅ What makes this better

✔ Formal tone (no unnecessary emojis)  
✔ Clean sections  
✔ Proper headings  
✔ Industry-style explanation  
✔ Clear commands (copy-paste ready)  

---

# 🔧 What YOU need to edit

Replace:

- `YOUR_USERNAME`
- `[Your Name]`
- Dataset link  

---

# 🚀 Final Step

```bash
git add README.md
git commit -m "Professional README update"
git push