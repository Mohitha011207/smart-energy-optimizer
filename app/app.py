import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from predict import (
    run_forecast, get_appliance_breakdown,
    get_smart_tips, get_chat_response,
    get_peak_offpeak_analysis
)

# -------------------------------
# Page config
# -------------------------------
st.set_page_config(
    page_title="⚡ Smart Energy Optimizer",
    page_icon="⚡",
    layout="wide"
)

# -------------------------------
# Sidebar
# -------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    days        = st.slider("Prediction Days", 7, 60, 30)
    city        = st.selectbox("City", ["Hyderabad", "Bangalore", "Delhi", "Mumbai"])
    temperature = st.slider("Temperature (°C)", 10, 45, 30)
    hh_size     = st.number_input("Household Size", 1, 10, 4)
    show_tips   = st.checkbox("Show Smart Tips", value=True)

    st.markdown("---")
    st.markdown("## ⏰ Peak & Off-Peak Hours")
    st.caption("Set your electricity tariff windows. These change your cost breakdown and appliance advice.")

    peak_start    = st.slider("Peak Start Hour",     0, 23, 18, format="%d:00")
    peak_end      = st.slider("Peak End Hour",       0, 23, 22, format="%d:00")
    offpeak_start = st.slider("Off-Peak Start Hour", 0, 23, 0,  format="%d:00")
    offpeak_end   = st.slider("Off-Peak End Hour",   0, 23, 6,  format="%d:00")

    st.markdown("---")
    st.markdown("## 🎨 Theme Customizer")
    preset = st.selectbox("Quick Preset", [
        "Custom", "Ocean Blue (Default)", "Solar Orange",
        "Forest Green", "Purple Neon", "Midnight Dark",
    ])

    presets = {
        "Ocean Blue (Default)": ("#00b4d8", "#0d1117", "#161b22", "#ffffff"),
        "Solar Orange":         ("#ff6b35", "#1a0a00", "#2a1500", "#fff5ee"),
        "Forest Green":         ("#2ecc71", "#0a1a0d", "#0f2714", "#e8f8ee"),
        "Purple Neon":          ("#bf5fff", "#0e0014", "#180020", "#f5e6ff"),
        "Midnight Dark":        ("#e2e8f0", "#000000", "#111111", "#ffffff"),
        "Custom":               ("#00b4d8", "#0d1117", "#161b22", "#ffffff"),
    }
    default_colors = presets.get(preset, presets["Ocean Blue (Default)"])

    if preset == "Custom":
        primary_color = st.color_picker("Primary Color", default_colors[0])
        bg_color      = st.color_picker("Background",    default_colors[1])
        card_color    = st.color_picker("Card Color",    default_colors[2])
        text_color    = st.color_picker("Text Color",    default_colors[3])
    else:
        primary_color, bg_color, card_color, text_color = default_colors
        st.markdown(f"""
        <div style='display:flex;gap:8px;margin-top:8px;'>
            <div style='width:26px;height:26px;border-radius:50%;background:{primary_color};border:2px solid #fff'></div>
            <div style='width:26px;height:26px;border-radius:50%;background:{bg_color};border:2px solid #fff'></div>
            <div style='width:26px;height:26px;border-radius:50%;background:{card_color};border:2px solid #fff'></div>
            <div style='width:26px;height:26px;border-radius:50%;background:{text_color};border:2px solid #555'></div>
        </div>""", unsafe_allow_html=True)

# -------------------------------
# Helpers
# -------------------------------
def hex_to_rgba(hex_color, alpha=0.2):
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    return f"rgba({r},{g},{b},{alpha})"

def styled_layout(fig, title=""):
    fig.update_layout(
        title=dict(text=title, font=dict(color=primary_color, family="Orbitron", size=15)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=card_color,
        font=dict(color=text_color, family="Rajdhani"),
        xaxis=dict(gridcolor=hex_to_rgba(primary_color, 0.15), color=text_color),
        yaxis=dict(gridcolor=hex_to_rgba(primary_color, 0.15), color=text_color),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=text_color)),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig

# -------------------------------
# CSS Theme injection
# -------------------------------
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;600&display=swap');

    .stApp {{ background-color:{bg_color} !important; color:{text_color} !important; font-family:'Rajdhani',sans-serif; }}
    .main .block-container {{ background-color:{bg_color}; padding-top:2rem; }}
    [data-testid="stSidebar"] {{ background-color:{card_color} !important; border-right:1px solid {primary_color} !important; }}
    [data-testid="stSidebar"] * {{ color:{text_color} !important; }}
    h1,h2,h3,h4 {{ font-family:'Orbitron',monospace !important; color:{primary_color} !important; letter-spacing:1px; }}
    p,label,span {{ color:{text_color} !important; }}

    [data-testid="metric-container"] {{
        background-color:{card_color} !important; border:1px solid {primary_color} !important;
        border-radius:12px !important; padding:16px !important;
        box-shadow:0 0 12px {hex_to_rgba(primary_color,0.25)}; transition:box-shadow 0.3s;
    }}
    [data-testid="metric-container"]:hover {{ box-shadow:0 0 24px {hex_to_rgba(primary_color,0.5)}; }}
    [data-testid="stMetricValue"] {{ color:{primary_color} !important; font-family:'Orbitron',monospace !important; font-size:1.5rem !important; }}
    [data-testid="stMetricLabel"] {{ color:{text_color} !important; opacity:0.7; }}
    [data-testid="stMetricDelta"] {{ color:{primary_color} !important; }}

    .stButton>button {{
        background:linear-gradient(135deg,{primary_color},{hex_to_rgba(primary_color,0.7)});
        color:{bg_color} !important; border:none !important; border-radius:8px !important;
        font-family:'Orbitron',monospace !important; font-weight:700; letter-spacing:1px;
        padding:0.6rem 2rem !important; transition:all 0.3s !important;
        box-shadow:0 4px 15px {hex_to_rgba(primary_color,0.3)};
    }}
    .stButton>button:hover {{ transform:translateY(-2px) !important; box-shadow:0 8px 25px {hex_to_rgba(primary_color,0.5)} !important; }}

    .stSelectbox>div>div, .stNumberInput>div>div>input, .stTextInput>div>div>input {{
        background-color:{card_color} !important; color:{text_color} !important;
        border:1px solid {primary_color} !important; border-radius:8px !important;
    }}
    .stSuccess,.stInfo,.stWarning {{
        background-color:{card_color} !important; border-left:4px solid {primary_color} !important;
        border-radius:8px !important; color:{text_color} !important;
    }}
    .stDownloadButton>button {{
        background:transparent !important; border:2px solid {primary_color} !important;
        color:{primary_color} !important; border-radius:8px !important;
        font-family:'Orbitron',monospace !important; transition:all 0.3s;
    }}
    .stDownloadButton>button:hover {{ background:{primary_color} !important; color:{bg_color} !important; }}

    /* Peak/off-peak table styling */
    .peak-card {{
        background:{card_color}; border:1px solid {primary_color};
        border-radius:10px; padding:14px; margin:6px 0;
    }}
    .schedule-row-peak    {{ border-left:4px solid #ff4444; padding:8px 12px; margin:4px 0; background:{card_color}; border-radius:6px; }}
    .schedule-row-offpeak {{ border-left:4px solid #44ff88; padding:8px 12px; margin:4px 0; background:{card_color}; border-radius:6px; }}
    .schedule-row-normal  {{ border-left:4px solid #ffaa00; padding:8px 12px; margin:4px 0; background:{card_color}; border-radius:6px; }}
    .schedule-row-anytime {{ border-left:4px solid #aaaaaa; padding:8px 12px; margin:4px 0; background:{card_color}; border-radius:6px; }}
    .schedule-row-avoid   {{ border-left:4px solid #888888; padding:8px 12px; margin:4px 0; background:{card_color}; border-radius:6px; }}

    hr {{ border-color:{primary_color} !important; opacity:0.3; }}
    .js-plotly-plot {{ border-radius:12px; overflow:hidden; border:1px solid {hex_to_rgba(primary_color,0.3)}; }}
    ::-webkit-scrollbar {{ width:6px; }}
    ::-webkit-scrollbar-track {{ background:{bg_color}; }}
    ::-webkit-scrollbar-thumb {{ background:{primary_color}; border-radius:3px; }}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# Header
# -------------------------------
st.markdown(f"""
<div style='text-align:center;padding:1.5rem 0 1rem 0;'>
    <h1 style='font-size:2.4rem;margin-bottom:0.2rem;'>⚡ Smart Home Energy Optimizer</h1>
    <p style='opacity:0.6;font-size:1.1rem;font-family:Rajdhani,sans-serif;color:{text_color};'>
        AI-powered prediction, insights & savings 💡
    </p>
    <div style='width:80px;height:3px;background:{primary_color};margin:0.8rem auto 0;
                border-radius:2px;box-shadow:0 0 10px {primary_color};'></div>
</div>
""", unsafe_allow_html=True)

# -------------------------------
# Generate Forecast
# -------------------------------
if st.button("🚀 Generate Smart Forecast"):
    with st.spinner("Running AI model..."):
        result       = run_forecast(city, float(temperature), int(hh_size), days)
        # ✅ Appliance breakdown is now DYNAMIC — changes with temp, days, hh_size
        appliance_df = get_appliance_breakdown(float(temperature), days, int(hh_size))
        peak_data    = get_peak_offpeak_analysis(
            peak_start, peak_end, offpeak_start, offpeak_end,
            result["summary"]["avg_usage_kwh"], float(temperature)
        )

    st.success("✅ Forecast Ready!")

    future_forecast = result["forecast_df"]
    summary         = result["summary"]
    cost            = result["cost"]

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Next Day",    f"{summary['next_day_kwh']} kWh")
    col2.metric("Peak",        f"{summary['peak_usage_kwh']} kWh")
    col3.metric("Average",     f"{summary['avg_usage_kwh']} kWh/day")
    col4.metric("Temperature", f"{temperature}°C")

    st.markdown("---")

    # ── Forecast chart ──────────────────────────────────────
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=future_forecast['ds'], y=future_forecast['yhat_upper'],
        fill=None, mode='lines',
        line=dict(color=primary_color, width=0), showlegend=False
    ))
    fig1.add_trace(go.Scatter(
        x=future_forecast['ds'], y=future_forecast['yhat_lower'],
        fill='tonexty', mode='lines',
        line=dict(color=primary_color, width=0),
        fillcolor=hex_to_rgba(primary_color, 0.2), name="Confidence Band"
    ))
    fig1.add_trace(go.Scatter(
        x=future_forecast['ds'], y=future_forecast['yhat'],
        mode='lines', name='Predicted',
        line=dict(color=primary_color, width=2.5)
    ))
    fig1 = styled_layout(fig1, f"📈 Energy Forecast — {city} ({days} days)")
    st.plotly_chart(fig1, use_container_width=True)

    # ── Appliance breakdown (DYNAMIC) ───────────────────────
    st.subheader("🔌 Appliance Usage Breakdown")
    st.caption(f"Adjusted for {temperature}°C · {days} days · {hh_size} people — changes as you update inputs")

    # Color each bar by category
    color_map = {"🔴 High": "#ff4444", "🟡 Medium": "#ffaa00", "🟢 Low": "#44ff88"}
    bar_colors = [color_map[c] for c in appliance_df["Category"]]

    fig2 = go.Figure(go.Bar(
        x=appliance_df["Appliance Type"],
        y=appliance_df["Energy Consumption (kWh)"],
        marker=dict(color=bar_colors, line=dict(color=primary_color, width=1)),
        text=appliance_df["Category"],
        textposition="outside",
    ))
    fig2 = styled_layout(fig2, "Average Energy per Appliance (kWh) — Dynamic")
    fig2.update_layout(showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

    # ── Cost & Savings ───────────────────────────────────────
    st.subheader("💰 Cost & Savings")
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg Daily Cost",    f"₹{cost['daily_current']}")
    c2.metric("Optimized Cost",    f"₹{cost['daily_optimized']}")
    c3.metric("Potential Savings", f"₹{cost['daily_savings']}", delta=f"-{cost['savings_percent']}%")
    st.info(f"📅 Monthly: ₹{cost['monthly_current']} → ₹{cost['monthly_optimized']} (save ₹{cost['monthly_savings']}/month)")

    # ── Peak / Off-Peak Section ──────────────────────────────
    st.markdown("---")
    st.subheader("⏰ Peak & Off-Peak Analysis")
    st.caption(f"Peak: {peak_data['peak_window']}  |  Off-Peak: {peak_data['offpeak_window']}")

    # Cost breakdown donut chart
    fig3 = go.Figure(go.Pie(
        labels=["Peak Hours", "Off-Peak Hours", "Normal Hours"],
        values=[peak_data['peak_cost'], peak_data['offpeak_cost'], peak_data['normal_cost']],
        hole=0.55,
        marker=dict(colors=["#ff4444", "#44ff88", "#ffaa00"],
                    line=dict(color=bg_color, width=2)),
        textfont=dict(color=text_color),
    ))
    fig3.update_layout(
        title=dict(text="Daily Cost Split by Tariff Window", font=dict(color=primary_color, family="Orbitron")),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text_color, family="Rajdhani"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=text_color)),
        annotations=[dict(
            text=f"₹{peak_data['total_cost']}<br>total",
            x=0.5, y=0.5, font_size=16, showarrow=False,
            font=dict(color=primary_color, family="Orbitron")
        )],
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Cost comparison cards
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Peak Cost/Day",     f"₹{peak_data['peak_cost']}",    delta="⚠️ Expensive")
    p2.metric("Off-Peak Cost/Day", f"₹{peak_data['offpeak_cost']}", delta="✅ Cheapest")
    p3.metric("Normal Cost/Day",   f"₹{peak_data['normal_cost']}")
    p4.metric("Shift & Save",      f"₹{peak_data['shift_savings']}/day", delta="If you shift flexibles")

    # Appliance Schedule
    st.markdown("### 📋 Appliance Usage Schedule")
    st.caption("Based on your peak/off-peak windows — updated when you change the sliders")

    schedule = peak_data["schedule"]

    window_labels = {
        "offpeak": ("✅ Off-Peak", "schedule-row-offpeak"),
        "peak":    ("⚠️ Avoid Peak", "schedule-row-peak"),
        "normal":  ("🟡 Normal Hours", "schedule-row-normal"),
        "anytime": ("⚪ Any Time", "schedule-row-anytime"),
        "avoid":   ("⬜ Minimal Use", "schedule-row-avoid"),
    }

    for _, row in schedule.iterrows():
        label, css_class = window_labels.get(row["Window"], ("", "schedule-row-normal"))
        st.markdown(f"""
        <div class="{css_class}">
            <strong style='color:{text_color};'>{row['Appliance']}</strong>
            <span style='float:right;color:{primary_color};font-weight:600;'>{label}</span><br>
            <small style='opacity:0.75;color:{text_color};'>🕐 {row['Recommended Time']}</small><br>
            <small style='opacity:0.6;color:{text_color};'>{row['Reason']}</small>
        </div>
        """, unsafe_allow_html=True)

    st.info(f"💡 Shifting **{', '.join(['Washing Machine', 'Dishwasher', 'Oven', 'Computer'])}** to off-peak saves ₹{peak_data['shift_savings']}/day = ₹{round(peak_data['shift_savings']*30,1)}/month")

    # ── Location Insight ─────────────────────────────────────
    st.markdown("---")
    st.subheader("🌍 Location Insight")
    st.write(f"In **{city}** with **{temperature}°C**, season is **{result['season']}** — factored into forecast.")

    # ── Smart Tips ───────────────────────────────────────────
    if show_tips:
        st.subheader("🤖 AI Energy Advisor")
        tips = get_smart_tips(float(temperature), int(hh_size), summary['avg_usage_kwh'], city)
        for t in tips:
            st.success(t)

    # ── Chatbot ──────────────────────────────────────────────
    st.subheader("💬 Ask Energy Assistant")
    st.caption("Try: 'How to reduce bill?' · 'Which appliance uses most?' · 'What are my peak hours?' · 'Which appliances to shift?'")
    user_q = st.text_input("Your question:")
    if user_q:
        response = get_chat_response(
            user_q, cost, city, float(temperature), appliance_df, peak_data
        )
        st.info(response)

    # ── Download Report ──────────────────────────────────────
    st.subheader("📄 Download Report")
    report_df = pd.DataFrame({
        "Metric": [
            "City", "Temperature (°C)", "Household Size", "Theme",
            "Avg Daily Usage (kWh)", "Daily Cost (₹)", "Optimized Cost (₹)",
            "Daily Savings (₹)", "Monthly Savings (₹)",
            "Peak Window", "Off-Peak Window",
            "Peak Cost/Day (₹)", "Off-Peak Cost/Day (₹)", "Shift Savings/Day (₹)"
        ],
        "Value": [
            city, temperature, hh_size, preset,
            summary['avg_usage_kwh'], cost['daily_current'],
            cost['daily_optimized'], cost['daily_savings'], cost['monthly_savings'],
            peak_data['peak_window'], peak_data['offpeak_window'],
            peak_data['peak_cost'], peak_data['offpeak_cost'], peak_data['shift_savings']
        ]
    })
    csv = report_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Full Report",
        data=csv,
        file_name=f"energy_report_{city}_{datetime.now().date()}.csv",
        mime='text/csv'
    )

# Footer
st.markdown("---")
st.markdown(f"""
<p style='text-align:center;opacity:0.4;font-size:0.85rem;font-family:Rajdhani,sans-serif;color:{text_color};'>
    Smart Energy Optimizer · Prophet + Real Regressors · Peak/Off-Peak Analysis · Theme: {preset} 🚀
</p>
""", unsafe_allow_html=True)