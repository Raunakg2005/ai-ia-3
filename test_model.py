import pandas as pd
import joblib
import warnings
import os

# Suppress minor scikit-learn/xgboost feature warnings when predicting single rows
warnings.filterwarnings('ignore')

def main():
    model_filename = 'xgboost_risk_model.pkl'
    
    # 1. Check if the model exists
    if not os.path.exists(model_filename):
        print(f"Error: Could not find the model file '{model_filename}'.")
        print("Make sure you run 'python risk_scoring_model.py' first to train and save the model.")
        return
        
    print(f"Loading '{model_filename}'...")
    model = joblib.load(model_filename)
    print("Model loaded successfully!\n")
    
    # 2. Create custom sample patient data
    # These profiles map to the 13 input features the model expects.
    # Features required: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
    
    custom_patients = pd.DataFrame([
        {
            'patient_id': 'Patient_A (Healthy Profile)',
            'age': 40, 'sex': 0, 'cp': 1, 'trestbps': 110, 'chol': 180, 
            'fbs': 0, 'restecg': 0, 'thalach': 150, 'exang': 0, 
            'oldpeak': 0.0, 'slope': 1, 'ca': 0.0, 'thal': 3.0
        },
        {
            'patient_id': 'Patient_B (High Risk Profile)',
            'age': 65, 'sex': 1, 'cp': 4, 'trestbps': 160, 'chol': 280, 
            'fbs': 1, 'restecg': 2, 'thalach': 108, 'exang': 1, 
            'oldpeak': 2.5, 'slope': 2, 'ca': 2.0, 'thal': 7.0
        }
    ])

    # 3. Separate Identifier from Features
    X_test = custom_patients.drop('patient_id', axis=1)
    
    # 4. Generate the continuous risk score
    # model.predict_proba returns probability for [Class 0 (Healthy), Class 1 (Disease)]
    # We want the probability of Class 1 (position 1)
    print("Running Inference on Custom Patients...\n")
    risk_scores = model.predict_proba(X_test)[:, 1]
    
    # 5. Output the results
    print("-" * 50)
    for i, profile in enumerate(custom_patients['patient_id']):
        score_percent = risk_scores[i] * 100
        print(f"{profile}")
        print(f"Calculated Heart Disease Risk: {score_percent:.2f}%")
        
        if score_percent < 30:
            print("Recommendation: Low Risk. Routine checkups advised.")
        elif score_percent < 70:
            print("Recommendation: Moderate Risk. Follow up with a cardiologist.")
        else:
            print("Recommendation: HIGH RISK. Immediate medical evaluation recommended.")
        print("-" * 50)
        
if __name__ == "__main__":
    main()
