import streamlit as st

PRECAUTIONS = {
    'ph': {
        'high': "pH above 8.5 indicates alkaline water. Boiling does not help. Use a reverse osmosis filter or add lemon juice for temporary use.",
        'low':  "pH below 6.5 indicates acidic water which can corrode pipes and dissolve heavy metals. Contact your water authority immediately."
    },
    'Chloramines': {
        'high': "Chloramine levels above 4 ppm. Use activated carbon filters. Do not use for infant formula or dialysis without additional treatment."
    },
    'Turbidity': {
        'high': "High turbidity indicates suspended particles. Boil water before use or use a ceramic filter. Do not consume without treatment."
    },
    'Organic_carbon': {
        'high': "Elevated organic carbon may indicate microbial contamination. Boiling for 1 minute is effective. Consider UV purification for regular use."
    },
    'Trihalomethanes': {
        'high': "Trihalomethanes above 80 μg/L are potentially carcinogenic with long-term exposure. Use activated carbon block filters. Do not use for cooking without treatment."
    },
    'Sulfate': {
        'high': "Sulfate above 250 mg/L can cause a laxative effect. Use ion exchange or reverse osmosis. Safe for bathing but avoid drinking."
    },
    'Solids': {
        'high': "Very high TDS (Total Dissolved Solids) indicates heavy mineral contamination. Use RO purification. Not safe for drinking or cooking."
    },
    'Conductivity': {
        'high': "High conductivity indicates high dissolved salt content. Use reverse osmosis or distillation."
    },
    'Hardness': {
        'high': "Very hard water (above 300 mg/L) is not a direct health risk but damages appliances. Use a water softener for household use."
    }
}

GENERAL_UNSAFE_PRECAUTIONS = [
    "🚱 Do NOT drink this water without treatment",
    "🔥 Boiling eliminates biological contaminants (not chemical ones)",
    "💧 Use a certified multi-stage water purifier",
    "🏥 If recently consumed, consult a doctor if experiencing symptoms",
    "📞 Report to your local water authority if this is tap water"
]

def generate_alerts(input_dict: dict, wqi_result: dict, prediction_label: str) -> dict:
    from src.wqi import WHO_STANDARDS
    
    exceeded_parameters = []
    specific_precautions = []
    
    for param, val in input_dict.items():
        if param in WHO_STANDARDS:
            if val > WHO_STANDARDS[param]['max']:
                exceeded_parameters.append(param)
                if param in PRECAUTIONS and 'high' in PRECAUTIONS[param]:
                    specific_precautions.append(PRECAUTIONS[param]['high'])
            elif param == 'ph' and val < 6.5:
                # Handled explicit low validation requested dynamically
                if param not in exceeded_parameters:
                    exceeded_parameters.append(param)
                specific_precautions.append(PRECAUTIONS['ph']['low'])

    wqi = wqi_result["wqi"]
    if prediction_label == "Safe" and wqi <= 25:
        alert_level = "none"
        alert_title = "✅ Water Quality: EXCELLENT — Safe for all uses"
        alert_color = "#00c853"
    elif prediction_label == "Safe" and wqi <= 50:
        alert_level = "caution"
        alert_title = "ℹ️ Water Quality: ACCEPTABLE — Minor concerns detected"
        alert_color = "#ffeb3b"
    elif prediction_label == "Safe" and wqi > 50:
        alert_level = "warning"
        alert_title = "⚠️ Water Quality Warning — Treatment recommended"
        alert_color = "#ff6f00"
    else:
        alert_level = "danger"
        alert_title = "🚨 UNSAFE WATER DETECTED — Do NOT consume"
        alert_color = "#d50000"

    return {
        "alert_level": alert_level,
        "alert_title": alert_title,
        "alert_color": alert_color,
        "exceeded_parameters": exceeded_parameters,
        "specific_precautions": specific_precautions,
        "general_precautions": GENERAL_UNSAFE_PRECAUTIONS,
        "show_general": (prediction_label == "Unsafe"),
        "input_dict": input_dict
    }

def render_alert_banner(alerts: dict) -> None:
    from src.wqi import WHO_STANDARDS
    
    level = alerts["alert_level"]
    st.markdown(f'<div class="alert-{level}">{alerts["alert_title"]}</div>', unsafe_allow_html=True)
    
    if alerts["exceeded_parameters"]:
        with st.expander("🔍 Parameter Violations & Precautions"):
            for param in alerts["exceeded_parameters"]:
                val = alerts["input_dict"].get(param, "N/A")
                vmax = WHO_STANDARDS.get(param, {}).get("max", "N/A")
                st.markdown(f"**{param}**: {val} (WHO Max: {vmax})")
                
            for prec in alerts["specific_precautions"]:
                st.markdown(f'<div class="precaution-item precaution-{level}">{prec}</div>', unsafe_allow_html=True)

    if alerts["show_general"]:
        with st.expander("🚨 General Safety Precautions"):
            for item in alerts["general_precautions"]:
                st.markdown(f"- {item}")
