import plotly.graph_objects as go
from plotly.subplots import make_subplots

WHO_STANDARDS = {
    'ph':              {'ideal': 7.0,  'max': 8.5,  'weight': 0.118},
    'Hardness':        {'ideal': 0.0,  'max': 300.0, 'weight': 0.099},
    'Solids':          {'ideal': 0.0,  'max': 500.0, 'weight': 0.101},
    'Chloramines':     {'ideal': 0.0,  'max': 4.0,   'weight': 0.122},
    'Sulfate':         {'ideal': 0.0,  'max': 250.0, 'weight': 0.105},
    'Conductivity':    {'ideal': 0.0,  'max': 400.0, 'weight': 0.108},
    'Organic_carbon':  {'ideal': 0.0,  'max': 2.0,   'weight': 0.116},
    'Trihalomethanes': {'ideal': 0.0,  'max': 80.0,  'weight': 0.114},
    'Turbidity':       {'ideal': 0.0,  'max': 4.0,   'weight': 0.117}
}

def compute_wqi(input_dict: dict) -> dict:
    wqi_raw = 0.0
    parameter_ratings = {}
    parameter_contributions = {}
    
    for param, standards in WHO_STANDARDS.items():
        if param not in input_dict:
            continue
            
        vi = float(input_dict[param])
        v_ideal = standards['ideal']
        v_max = standards['max']
        weight = standards['weight']
        
        if param.lower() == 'ph':
            qi = (abs(vi - 7.0) / (8.5 - 7.0)) * 100.0
        else:
            if v_max == v_ideal:
                qi = 0.0
            else:
                qi = ((vi - v_ideal) / (v_max - v_ideal)) * 100.0
                
        qi = max(0.0, min(100.0, qi))
        si = weight * qi
        
        parameter_ratings[param] = round(qi, 2)
        parameter_contributions[param] = round(si, 2)
        wqi_raw += si
        
    wqi = min(wqi_raw, 100.0)
    effect_score = 100.0 - wqi
    
    wqi = round(wqi, 2)
    effect_score = round(effect_score, 2)
    
    if wqi <= 25:
        risk_level = "Low Risk"
        quality_category = "Excellent"
    elif wqi <= 50:
        risk_level = "Moderate Risk"
        quality_category = "Good"
    elif wqi <= 75:
        risk_level = "High Risk"
        quality_category = "Poor"
    else:
        risk_level = "Very High Risk"
        quality_category = "Very Poor"
        
    sorted_params = sorted(parameter_contributions.items(), key=lambda x: x[1], reverse=True)
    worst_parameters = [x[0] for x in sorted_params[:3]]
    
    return {
        "wqi": wqi,
        "effect_score": effect_score,
        "risk_level": risk_level,
        "quality_category": quality_category,
        "parameter_ratings": parameter_ratings,
        "parameter_contributions": parameter_contributions,
        "worst_parameters": worst_parameters,
        "inputs": input_dict 
    }

def plot_wqi_gauge(wqi_result: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, specs=[[{'type': 'indicator'}, {'type': 'indicator'}]])

    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=wqi_result["wqi"],
        title={'text': "Water Quality Index<br><span style='font-size:0.8em;color:gray'>/ 100</span>"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "rgba(0,0,0,0)"},
            'steps': [
                {'range': [0, 25], 'color': "#00c853"},
                {'range': [25, 50], 'color': "#ffeb3b"},
                {'range': [50, 75], 'color': "#ff6f00"},
                {'range': [75, 100], 'color': "#d50000"}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ), row=1, col=1)

    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=wqi_result["effect_score"],
        title={'text': "Safety Score<br><span style='font-size:0.8em;color:gray'>/ 100</span>"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "rgba(0,0,0,0)"},
            'steps': [
                {'range': [0, 25], 'color': "#d50000"},
                {'range': [25, 50], 'color': "#ff6f00"},
                {'range': [50, 75], 'color': "#ffeb3b"},
                {'range': [75, 100], 'color': "#00c853"}
            ]
        }
    ), row=1, col=2)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0a1628",
        plot_bgcolor="#0a1628",
        font={'color': "white"},
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def plot_parameter_contribution(wqi_result: dict) -> go.Figure:
    sorted_items = sorted(wqi_result["parameter_contributions"].items(), key=lambda x: x[1])
    params = [x[0] for x in sorted_items]
    contributions = [x[1] for x in sorted_items]

    colors = []
    for val in contributions:
        if val > 15:
            colors.append("#d50000")
        elif 8 <= val <= 15:
            colors.append("#ff6f00")
        else:
            colors.append("#00c853")

    q_ratings = [wqi_result['parameter_ratings'][p] for p in params]
    
    fig = go.Figure(go.Bar(
        x=contributions,
        y=params,
        orientation='h',
        marker_color=colors,
        text=[f"Qi: {rating}" for rating in q_ratings],
        textposition='outside'
    ))

    fig.update_layout(
        title="Parameter Contributions to WQI",
        xaxis_title="Contribution (SIi)",
        yaxis_title="Parameters",
        template="plotly_dark",
        paper_bgcolor="#0a1628",
        plot_bgcolor="#0a1628",
        font={'color': "white"}
    )
    return fig

def get_wqi_explanation(wqi_result: dict) -> str:
    table_rows = ""
    for param in WHO_STANDARDS.keys():
        if param in wqi_result["parameter_ratings"]:
            val = wqi_result["inputs"].get(param, "N/A")
            vmax = WHO_STANDARDS[param]["max"]
            qi = wqi_result["parameter_ratings"][param]
            contrib = wqi_result["parameter_contributions"][param]
            table_rows += f"| {param} | {val} | {vmax} | {qi} | {contrib} |\n"

    worst_params_str = ", ".join(wqi_result["worst_parameters"])
    wqi = wqi_result["wqi"]
    qual_cat = wqi_result["quality_category"]
    risk_level = wqi_result["risk_level"]

    explanation = f"""### 📐 How Your WQI Was Calculated
  
The Water Quality Index (WQI) is computed using WHO standard reference values for each parameter. Each parameter is rated on a 0–100 scale (Qi) based on how far it deviates from the ideal value, then weighted by its health significance.

**Your scores:**

| Parameter | Your Value | WHO Max | Quality Rating (Qi) | Contribution |
|-----------|-----------|---------|---------------------|--------------|
{table_rows}

**Total WQI:** {wqi} / 100  
**Interpretation:** {qual_cat} — {risk_level}  
**Worst Parameters:** {worst_params_str}  

A WQI below 25 indicates excellent drinking water. Above 75 indicates water that poses health risks.
"""
    return explanation
