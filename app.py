from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

# Load the trained model and encoders
model = joblib.load('localization_risk_model.pkl')
le_dict = joblib.load('label_encoders.pkl')

app = FastAPI(title="Localization Risk Predictor", version="1.0")

# Define what the API expects as input
class ProjectInput(BaseModel):
    word_count: int
    language_pair: str
    vendor: str
    project_type: str
    urgency: str
    actual_days: int

@app.get("/")
def home():
    return {
        "message": "Localization Risk Predictor API",
        "endpoints": {
            "/predict": "POST - Predict if a project will be on time",
            "/health": "GET - Check API status"
        }
    }

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict")
def predict(project: ProjectInput):
    try:
        # Encode the categorical inputs using saved encoders
        encoded_input = {
            'word_count': project.word_count,
            'actual_days': project.actual_days,
            'language_pair_encoded': le_dict['language_pair'].transform([project.language_pair])[0],
            'vendor_encoded': le_dict['vendor'].transform([project.vendor])[0],
            'project_type_encoded': le_dict['project_type'].transform([project.project_type])[0],
            'urgency_encoded': le_dict['urgency'].transform([project.urgency])[0]
        }
        
        # Convert to DataFrame with correct column order
        feature_order = ['word_count', 'actual_days', 'language_pair_encoded', 
                         'vendor_encoded', 'project_type_encoded', 'urgency_encoded']
        input_df = pd.DataFrame([encoded_input])[feature_order]
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        
        # Build response
        risk_level = "HIGH" if prediction == 0 else "LOW"
        confidence = probability[1] if prediction == 1 else probability[0]
        
        return {
            "project_details": project.dict(),
            "prediction": {
                "on_time": bool(prediction),
                "risk_level": risk_level,
                "confidence": f"{confidence:.1%}",
                "recommendation": "Proceed as planned" if prediction == 1 else "Review vendor capacity or adjust timeline"
            }
        }
    
    except ValueError as e:
        return {
            "error": "Invalid input value",
            "detail": str(e),
            "valid_language_pairs": list(le_dict['language_pair'].classes_),
            "valid_vendors": list(le_dict['vendor'].classes_),
            "valid_project_types": list(le_dict['project_type'].classes_),
            "valid_urgency_levels": list(le_dict['urgency'].classes_)
        }

# Run with: uvicorn app:app --reload