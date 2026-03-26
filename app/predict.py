import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import os

# -------------------------------
# Paths
# -------------------------------
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "prophet_model.pkl")
STATS_PATH = os.path.join(BASE_DIR, "models", "daily_stats.pkl")
DATA_PATH  = os.path.join(BASE_DIR, "data", "smart_home_energy_consumption_large.csv")

CITY_SEASON_MAP = {
    "Hyderabad": 2,
    "Bangalore": 1,
    "Delhi":     0,
    "Mumbai":    2,
}

SEASON_NAMES = {
    0: "Winter",
    1: "Spring/Monsoon",
    2: "Summer",
    3: "Fall"
}

COST_PER_UNIT      = 8.0   # ₹ per kWh normal
PEAK_COST_MULTIPLIER    = 1.5  # 50% more expensive during peak
OFFPEAK_COST_MULTIPLIER = 0.7  # 30% cheaper during off-peak

# Appliance base consumption (kWh per use) — used for scaling
APPLIANCE_BASE = {
    "Air Conditioning": 3.5,
    "Heater":           3.2,
    "Washing Machine":  1.2,
    "Dishwasher":       1.0,
    "Oven":             1.1,
    "TV":               0.9,
    "Computer":         0.8,
    "Microwave":        0.7,
    "Lights":           0.6,
    "Fridge":           0.3,
}

# Which appliances are flexible (can be shifted to off-peak)
SHIFTABLE_APPLIANCES = [
    "Washing Machine", "Dishwasher", "Oven", "Computer"
]

# Which appliances are non-negotiable (always on)
ESSENTIAL_APPLIANCES = ["Fridge", "Lights"]

# Which appliances depend heavily on temperature
TEMP_SENSITIVE = ["Air Conditioning", "Heater"]

# -------------------------------
# Load helpers
# -------------------------------
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run training first.")
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def load_stats():
    if os.path.exists(STATS_PATH):
        with open(STATS_PATH, "rb") as f:
            return pickle.load(f)
    return {"avg_hour": 14.0}

def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    return df

# -------------------------------
# Core forecast
# -------------------------------
def run_forecast(city: str, temperature: float, hh_size: int, days: int = 30):
    model  = load_model()
    stats  = load_stats()

    season_encoded = CITY_SEASON_MAP.get(city, 2)
    temp_squared   = temperature ** 2
    is_weekend     = 1 if datetime.now().weekday() in [5, 6] else 0

    future = model.make_future_dataframe(periods=days)
    future["temperature"]    = temperature
    future["temp_squared"]   = temp_squared
    future["household_size"] = hh_size
    future["season_encoded"] = season_encoded
    future["is_weekend"]     = future["ds"].dt.dayofweek.isin([5, 6]).astype(int)
    future["month"]          = future["ds"].dt.month
    future["avg_hour"]       = stats.get("avg_hour", 14.0)

    forecast        = model.predict(future)
    future_forecast = forecast.tail(days).copy()
    future_forecast = future_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    future_forecast["yhat"]       = future_forecast["yhat"].clip(lower=0)
    future_forecast["yhat_lower"] = future_forecast["yhat_lower"].clip(lower=0)
    future_forecast["yhat_upper"] = future_forecast["yhat_upper"].clip(lower=0)

    avg_usage  = future_forecast["yhat"].mean()
    peak_usage = future_forecast["yhat"].max()
    next_day   = future_forecast["yhat"].iloc[0]

    summary = {
        "avg_usage_kwh":  round(avg_usage, 2),
        "peak_usage_kwh": round(peak_usage, 2),
        "next_day_kwh":   round(next_day, 2),
        "season":         SEASON_NAMES[season_encoded],
        "city":           city,
        "temperature":    temperature,
        "household_size": hh_size,
        "days":           days,
    }

    efficiency_factor = _get_efficiency_factor(temperature, hh_size)
    current_cost      = avg_usage * COST_PER_UNIT
    optimized_cost    = current_cost * efficiency_factor
    savings           = current_cost - optimized_cost

    cost = {
        "daily_current":     round(current_cost, 2),
        "daily_optimized":   round(optimized_cost, 2),
        "daily_savings":     round(savings, 2),
        "monthly_current":   round(current_cost * 30, 2),
        "monthly_optimized": round(optimized_cost * 30, 2),
        "monthly_savings":   round(savings * 30, 2),
        "efficiency_factor": efficiency_factor,
        "savings_percent":   round((1 - efficiency_factor) * 100, 1),
    }

    return {
        "forecast_df": future_forecast,
        "summary":     summary,
        "cost":        cost,
        "season":      SEASON_NAMES[season_encoded],
    }

# -------------------------------
# Dynamic appliance breakdown
# — changes based on temperature & days
# -------------------------------
def get_appliance_breakdown(temperature: float, days: int, hh_size: int):
    """
    Returns appliance energy breakdown scaled dynamically by:
    - temperature  → affects AC and Heater usage
    - days         → longer forecast = more total usage variation
    - hh_size      → bigger household = more usage on most appliances
    """
    df = load_data()

    # Base average from real data
    base = (
        df.groupby("Appliance Type")["Energy Consumption (kWh)"]
        .mean()
        .reset_index()
    )

    # Scale factor from days (longer period = usage compounds slightly)
    days_factor = 1 + (days - 30) / 300  # small effect: ±10% over range

    # Household size factor
    hh_factor = 0.8 + (hh_size / 10) * 0.6  # 0.88 for 1 person → 1.4 for 10

    scaled = []
    for _, row in base.iterrows():
        appliance = row["Appliance Type"]
        kwh       = row["Energy Consumption (kWh)"]

        # Temperature scaling
        if appliance == "Air Conditioning":
            # AC usage rises sharply above 28°C
            temp_factor = max(0.2, (temperature - 15) / 20)
        elif appliance == "Heater":
            # Heater rises sharply below 18°C
            temp_factor = max(0.1, (25 - temperature) / 20)
        elif appliance == "Fridge":
            # Fridge works harder when hot
            temp_factor = 0.8 + (temperature / 100)
        else:
            # Other appliances: mild temperature effect
            temp_factor = 0.9 + (temperature / 200)

        adjusted = kwh * temp_factor * days_factor * hh_factor
        scaled.append({
            "Appliance Type":           appliance,
            "Energy Consumption (kWh)": round(adjusted, 3),
            "Category": (
                "🔴 High"   if adjusted > 2.5 else
                "🟡 Medium" if adjusted > 1.0 else
                "🟢 Low"
            )
        })

    result = (
        pd.DataFrame(scaled)
        .sort_values("Energy Consumption (kWh)", ascending=False)
        .reset_index(drop=True)
    )
    return result

# -------------------------------
# Peak / Off-peak analysis
# -------------------------------
def get_peak_offpeak_analysis(
    peak_start: int, peak_end: int,
    offpeak_start: int, offpeak_end: int,
    avg_usage_kwh: float, temperature: float
):
    """
    Given user-defined peak and off-peak hours,
    returns cost breakdown and appliance schedule advice.

    peak_start / peak_end     : hour integers (0-23)
    offpeak_start / offpeak_end : hour integers (0-23)
    avg_usage_kwh             : average daily kWh from forecast
    temperature               : current temperature
    """

    # Hours in each window
    peak_hours    = _count_hours(peak_start, peak_end)
    offpeak_hours = _count_hours(offpeak_start, offpeak_end)
    normal_hours  = 24 - peak_hours - offpeak_hours

    # Rough split of daily usage across windows
    # Peak hours tend to have higher usage (cooking, AC, evening lights)
    peak_share    = (peak_hours / 24) * 1.4    # 40% more usage in peak
    offpeak_share = (offpeak_hours / 24) * 0.6  # 40% less usage off-peak
    normal_share  = 1 - peak_share - offpeak_share

    peak_kwh    = round(avg_usage_kwh * peak_share, 2)
    offpeak_kwh = round(avg_usage_kwh * offpeak_share, 2)
    normal_kwh  = round(avg_usage_kwh * normal_share, 2)

    # Cost per window
    peak_cost    = round(peak_kwh    * COST_PER_UNIT * PEAK_COST_MULTIPLIER, 2)
    offpeak_cost = round(offpeak_kwh * COST_PER_UNIT * OFFPEAK_COST_MULTIPLIER, 2)
    normal_cost  = round(normal_kwh  * COST_PER_UNIT, 2)
    total_cost   = round(peak_cost + offpeak_cost + normal_cost, 2)

    # What if user shifts shiftable appliances to off-peak?
    shift_savings = round(
        sum(APPLIANCE_BASE[a] for a in SHIFTABLE_APPLIANCES)
        * COST_PER_UNIT
        * (PEAK_COST_MULTIPLIER - OFFPEAK_COST_MULTIPLIER)
        * 0.5,  # assume ~50% of shiftable usage was in peak
        2
    )

    # Build appliance schedule
    schedule = _build_schedule(peak_start, peak_end, offpeak_start, offpeak_end, temperature)

    return {
        "peak_hours":    peak_hours,
        "offpeak_hours": offpeak_hours,
        "normal_hours":  normal_hours,
        "peak_kwh":      peak_kwh,
        "offpeak_kwh":   offpeak_kwh,
        "normal_kwh":    normal_kwh,
        "peak_cost":     peak_cost,
        "offpeak_cost":  offpeak_cost,
        "normal_cost":   normal_cost,
        "total_cost":    total_cost,
        "shift_savings": shift_savings,
        "schedule":      schedule,
        "peak_window":   f"{peak_start:02d}:00 – {peak_end:02d}:00",
        "offpeak_window": f"{offpeak_start:02d}:00 – {offpeak_end:02d}:00",
    }

def _build_schedule(peak_start, peak_end, offpeak_start, offpeak_end, temperature):
    """Build a recommended appliance usage schedule."""
    schedule = []

    for appliance in APPLIANCE_BASE:
        if appliance in ESSENTIAL_APPLIANCES:
            recommended_time = "Any time (essential)"
            window           = "anytime"
            reason           = "Cannot be shifted — always needed"

        elif appliance in TEMP_SENSITIVE:
            if appliance == "Air Conditioning" and temperature > 28:
                # Use AC during off-peak if possible, else early morning
                recommended_time = f"{offpeak_start:02d}:00–{offpeak_end:02d}:00 (off-peak)"
                window           = "offpeak"
                reason           = f"High temp ({temperature}°C) — use during off-peak to save cost"
            elif appliance == "Heater" and temperature < 18:
                recommended_time = f"{offpeak_start:02d}:00–{offpeak_end:02d}:00 (off-peak)"
                window           = "offpeak"
                reason           = f"Cold weather ({temperature}°C) — pre-heat during off-peak"
            else:
                recommended_time = "Minimal use recommended"
                window           = "avoid"
                reason           = "Temperature doesn't require this appliance heavily"

        elif appliance in SHIFTABLE_APPLIANCES:
            recommended_time = f"{offpeak_start:02d}:00–{offpeak_end:02d}:00 (off-peak)"
            window           = "offpeak"
            reason           = "Flexible — shift to off-peak for maximum savings"

        else:
            # TV, Microwave etc — avoid peak if possible
            recommended_time = f"Before {peak_start:02d}:00 or after {peak_end:02d}:00"
            window           = "normal"
            reason           = "Moderate usage — avoid peak hours when possible"

        schedule.append({
            "Appliance":        appliance,
            "Recommended Time": recommended_time,
            "Window":           window,
            "Reason":           reason,
            "Base kWh":         APPLIANCE_BASE[appliance],
        })

    return pd.DataFrame(schedule)

def _count_hours(start: int, end: int) -> int:
    if end > start:
        return end - start
    return (24 - start) + end  # wraps midnight

# -------------------------------
# Smart tips
# -------------------------------
def get_smart_tips(temperature: float, hh_size: int, avg_usage: float, city: str):
    tips  = []
    month = datetime.now().month
    is_weekend = datetime.now().weekday() in [5, 6]

    if temperature > 35:
        tips.append("🌡️ Very high temp — set AC to 24°C and use fans to circulate air")
    elif temperature > 28:
        tips.append("☀️ Warm weather — limit AC to peak hours only (12pm–4pm)")
    else:
        tips.append("❄️ Cool weather — natural ventilation can replace AC entirely")

    if hh_size > 5:
        tips.append("👨‍👩‍👧‍👦 Large household — stagger appliance use to avoid simultaneous peak loads")
    elif hh_size <= 2:
        tips.append("🏠 Small household — smart plugs eliminate standby power waste")

    if avg_usage > 20:
        tips.append("⚡ High daily usage — check if Heater or AC is running unnecessarily")
    elif avg_usage < 5:
        tips.append("✅ Low usage — your household is already energy efficient!")

    if month in [4, 5, 6]:
        tips.append("🌞 Summer ahead — pre-cool rooms before 10am to reduce AC load")

    if is_weekend:
        tips.append("📅 Weekend — run washing machine & dishwasher after 10pm (off-peak)")

    if city == "Delhi" and month in [11, 12, 1, 2]:
        tips.append("🧥 Delhi winters — use geyser on timer, not standby")

    if city == "Mumbai":
        tips.append("💧 Mumbai humidity — dehumidifiers + AC together spike usage; use fans first")

    if not tips:
        tips.append("✅ Usage looks optimal for current conditions!")

    return tips

# -------------------------------
# Chatbot — data-aware responses
# -------------------------------
def get_chat_response(user_input: str, cost: dict, city: str,
                      temperature: float, appliance_df: pd.DataFrame,
                      peak_data: dict = None):
    uq = user_input.lower().strip()

    if any(w in uq for w in ["reduce", "save", "cut", "lower"]):
        tip = ""
        if peak_data:
            tip = f" Shifting shiftable appliances to off-peak saves an extra ₹{peak_data['shift_savings']}/day."
        return (
            f"💡 At {temperature}°C in {city}, biggest saving is AC optimization. "
            f"Raising AC by 1°C saves ~6% — that's ₹{cost['daily_savings']*0.4:.0f}/day.{tip}"
        )

    elif any(w in uq for w in ["bill", "cost", "price", "pay"]):
        base = f"📊 Daily bill: ₹{cost['daily_current']}. Monthly: ₹{cost['monthly_current']}. Optimized: ₹{cost['monthly_optimized']}/month (saving {cost['savings_percent']}%)."
        if peak_data:
            base += f" Peak hours cost ₹{peak_data['peak_cost']}/day vs ₹{peak_data['offpeak_cost']}/day off-peak."
        return base

    elif any(w in uq for w in ["peak", "off peak", "offpeak", "hours", "time", "when", "schedule"]):
        if peak_data:
            return (
                f"⏰ Your peak window is {peak_data['peak_window']} — costs ₹{peak_data['peak_cost']}/day. "
                f"Off-peak is {peak_data['offpeak_window']} — costs ₹{peak_data['offpeak_cost']}/day. "
                f"Shifting flexible appliances saves ₹{peak_data['shift_savings']}/day."
            )
        return "⏰ Set your peak and off-peak hours in the sidebar to get personalized time-of-use advice!"

    elif any(w in uq for w in ["appliance", "uses most", "highest", "which"]):
        top = appliance_df.iloc[0]
        second = appliance_df.iloc[1]
        return (
            f"🔌 **{top['Appliance Type']}** consumes most ({top['Energy Consumption (kWh)']:.2f} kWh). "
            f"Followed by **{second['Appliance Type']}** ({second['Energy Consumption (kWh)']:.2f} kWh). "
            f"These change based on your temperature and household size inputs."
        )

    elif any(w in uq for w in ["season", "weather", "temperature", "temp"]):
        season = SEASON_NAMES[CITY_SEASON_MAP.get(city, 2)]
        return (
            f"🌤️ {city} mapped as **{season}** with {temperature}°C. "
            f"{'High cooling demand — AC is your biggest cost driver.' if temperature > 28 else 'Moderate — heating may be a factor.'}"
        )

    elif any(w in uq for w in ["solar", "renewable", "panel"]):
        return (
            f"☀️ With ₹{cost['monthly_current']}/month usage, a 2kW solar panel could offset 60–80% of your bill. "
            f"Payback period is typically 4–6 years in {city}."
        )

    elif any(w in uq for w in ["shift", "move", "flexible"]):
        return (
            f"🔄 Flexible appliances you can shift to off-peak: "
            f"{', '.join(SHIFTABLE_APPLIANCES)}. "
            f"These alone can save ₹{peak_data['shift_savings'] if peak_data else '~15'}/day."
        )

    else:
        return (
            "📋 Try asking: 'How to reduce bill', 'Which appliance uses most', "
            "'What are peak hours', 'Which appliances to shift', or 'Solar panels'."
        )

# -------------------------------
# Helpers
# -------------------------------
def _get_efficiency_factor(temperature: float, hh_size: int) -> float:
    if temperature > 35:
        factor = 0.80
    elif temperature > 28:
        factor = 0.85
    else:
        factor = 0.90
    if hh_size > 5:
        factor -= 0.03
    return round(factor, 2)


# -------------------------------
# Quick test
# -------------------------------
if __name__ == "__main__":
    print("=== Forecast ===")
    result = run_forecast("Hyderabad", 35, 4, 7)
    print(result["summary"])
    print(result["cost"])

    print("\n=== Appliance Breakdown (35°C, 30 days, 4 people) ===")
    print(get_appliance_breakdown(35, 30, 4))

    print("\n=== Appliance Breakdown (15°C, 7 days, 2 people) ===")
    print(get_appliance_breakdown(15, 7, 2))

    print("\n=== Peak/Off-peak Analysis ===")
    peak = get_peak_offpeak_analysis(18, 22, 0, 6, result["summary"]["avg_usage_kwh"], 35)
    print({k: v for k, v in peak.items() if k != "schedule"})
    print("\nSchedule:")
    print(peak["schedule"])