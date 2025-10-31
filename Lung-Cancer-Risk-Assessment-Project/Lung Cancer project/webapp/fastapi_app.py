"""
FastAPI web application for Lung Cancer Detection
"""
import sys
import os

# Add the parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
import numpy as np
from src.predict import LungCancerPredictor

app = FastAPI()

# Load the predictor with correct relative paths
predictor = LungCancerPredictor(
    model_path='../models/lung_cancer_model.pkl',
    feature_names_path='../models/feature_names.pkl',
    scaler_path='../models/scaler.pkl'
)

# Serve static files
app.mount("/static", StaticFiles(directory="../webapp/static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("templates/index.html") as f:
        return f.read()

@app.get("/results", response_class=HTMLResponse)
async def read_results():
    with open("templates/results.html") as f:
        return f.read()

@app.post("/predict")
async def predict(data: dict):
    print(f"Received data: {data}")  # Log the received data
    result = predictor.predict_single(data)  # Process the prediction
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    
    # Add health recommendations and key factors
    enhanced_result = add_health_recommendations(result, data)
    
    # Return the enhanced result as JSON
    return enhanced_result

@app.get("/new", response_class=HTMLResponse)
async def read_new_page():
    with open("templates/new_page.html") as f:
        return f.read()

@app.get("/features")
async def get_features():
    features = predictor.get_feature_names()
    return {"features": features}

def add_health_recommendations(result, input_data):
    """
    Add health recommendations and key factors based on prediction results
    """
    # Extract prediction information
    is_high_risk = result['prediction'] == 1
    high_risk_prob = result['probability_high_risk']
    
    # Initialize recommendations and key factors
    recommendations = []
    key_factors = []
    
    # High risk recommendations
    if is_high_risk:
        recommendations.extend([
            "Consult a pulmonologist or oncologist immediately for comprehensive evaluation",
            "Consider getting a low-dose CT scan for early detection",
            "Quit smoking immediately if you currently smoke",
            "Avoid exposure to secondhand smoke and environmental pollutants",
            "Maintain regular follow-ups with your healthcare provider"
        ])
    else:
        recommendations.extend([
            "Continue with regular health check-ups",
            "Maintain a healthy lifestyle with balanced diet and exercise",
            "Avoid smoking and limit alcohol consumption",
            "Be aware of any respiratory symptoms and seek medical advice if they persist"
        ])
    
    # Key factors analysis based on input data
    if input_data.get('SMOKING') == 2:
        key_factors.append("Smoking is a major risk factor for lung cancer")
        recommendations.append("Smoking cessation programs can significantly reduce your risk")
    
    if input_data.get('AGE', 0) > 50:
        key_factors.append("Age is a significant factor (risk increases with age)")
    
    if input_data.get('YELLOW_FINGERS') == 2:
        key_factors.append("Yellow fingers may indicate nicotine staining or other health issues")
    
    if input_data.get('CHRONIC_DISEASE') == 2:
        key_factors.append("Chronic diseases can increase susceptibility to lung conditions")
        recommendations.append("Manage chronic conditions effectively with your doctor")
    
    if input_data.get('WHEEZING') == 2 or input_data.get('COUGHING') == 2:
        key_factors.append("Respiratory symptoms like wheezing and coughing are significant indicators")
        recommendations.append("Consider pulmonary function tests if respiratory symptoms persist")
    
    if input_data.get('SHORTNESS_OF_BREATH') == 2:
        key_factors.append("Shortness of breath is a concerning symptom that requires evaluation")
    
    if input_data.get('CHEST_PAIN') == 2:
        key_factors.append("Chest pain should always be evaluated by a healthcare professional")
    
    # Add general recommendations based on probability
    if high_risk_prob > 0.7:
        recommendations.append("Given the high probability, urgent medical consultation is recommended")
    elif high_risk_prob > 0.4:
        recommendations.append("Moderate risk level suggests the need for preventive measures and monitoring")
    
    # Add to result
    result['health_recommendations'] = recommendations
    result['key_factors'] = key_factors
    result['risk_level'] = 'HIGH' if is_high_risk else 'LOW'
    result['risk_score'] = high_risk_prob
    
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
