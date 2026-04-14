import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib
import warnings
import os

warnings.filterwarnings('ignore') # Suppress GPU DMatrix fallback warnings for cleaner output

# 1. Dataset Loading and Preprocessing
def load_data(filepaths):
    """
    Load the processed heart disease datasets from multiple locations.
    Columns: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, num (target)
    """
    columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
               'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    
    dfs = []
    for fp in filepaths:
        if os.path.exists(fp):
            # The 'reprocessed' file uses spaces, others use commas. Some use -9 or ? for missing values.
            sep = r'\s+' if 'reprocessed' in fp else ','
            na_vals = ['?', '-9', '-9.0']
            df = pd.read_csv(fp, names=columns, sep=sep, na_values=na_vals, engine='python')
            dfs.append(df)
        else:
            print(f"Warning: Dataset {fp} not found. Skipping...")
            
    # Combine all valid datasets
    combined_df = pd.concat(dfs, ignore_index=True)
    
    # Drop rows with missing values for simplicity and robustness
    combined_df.dropna(inplace=True)
    
    # The target field refers to the presence of heart disease in the patient.
    # It is integer valued from 0 (no presence) to 4. We will convert it to a binary classification problem (0 vs >0)
    # to predict probability (continuous risk score).
    combined_df['target_binary'] = combined_df['target'].apply(lambda x: 1 if x > 0 else 0)
    
    return combined_df

def preprocess_data(df):
    """
    Split the dataset into features and target.
    """
    X = df.drop(['target', 'target_binary'], axis=1)
    y = df['target_binary']
    return X, y

# 2. Model Training
def train_model(X_train, y_train):
    """
    Train a Calibrated Random Forest model to generate more reliable predictive probabilities.
    Random Forests are often more stable and easier to perfectly calibrate on smaller medical datasets.
    """
    # Using RandomForest instead of XGBoost per clinical protocol for n < 300
    rf_model = RandomForestClassifier(
        n_estimators=200, 
        max_depth=5, 
        random_state=42, 
        class_weight='balanced'  # Automatically applies penalty based on class distribution
    )
    
    # Adding Calibration: CV=5 for tighter probability curves on small data
    calibrated_model = CalibratedClassifierCV(rf_model, method='sigmoid', cv=5)
    calibrated_model.fit(X_train, y_train)
    
    return calibrated_model

# 3. Generating Continuous Risk Scores
def generate_risk_scores(model, X_test):
    """
    Generate continuous risk scores mapped to patients.
    The probability of the positive class serves as the risk score.
    """
    # probability estimates of the positive class (Heart Disease presence)
    risk_scores = model.predict_proba(X_test)[:, 1]
    return risk_scores

# 4. Evaluation and Analysis
def evaluate_model(model, X_test, y_test, risk_scores, threshold=0.30):
    """
    Evaluate the model using a medically sensitive classification threshold 
    (prioritizes Recall to avoid False Negatives but balanced for precision).
    """
    # Use custom 30% threshold as a "triage" sweet spot between the 35% and 25% extremes.
    y_pred = (risk_scores >= threshold).astype(int)
    print(f"Classification Report (Threshold = {threshold * 100}%):\n", classification_report(y_test, y_pred))
    
    # Identify False Negatives for Clinical Review (Actual Disease=1, Predicted=0)
    false_negatives = X_test[(y_test == 1) & (y_pred == 0)].copy()
    if not false_negatives.empty:
        false_negatives['Assigned_Risk'] = risk_scores[(y_test == 1) & (y_pred == 0)]
        false_negatives.to_csv('clinical_review_false_negatives.csv')
        print(f"⚠️ {len(false_negatives)} False Negative cases exported to 'clinical_review_false_negatives.csv' for analysis.")
    else:
        print("✅ Excellent! 0 False Negative cases generated with this threshold.")
        
    # Generate and plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Predicted Healthy (0)', 'Predicted Disease (1)'], 
                yticklabels=['Actual Healthy (0)', 'Actual Disease (1)'])
    plt.title(f'Confusion Matrix (Threshold = {threshold * 100}%)')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("Confusion matrix plotted and saved as 'confusion_matrix.png'")
    
    # Generate visualization mapping patients to continuous risk scores
    sorted_indices = np.argsort(risk_scores)
    sorted_risk = risk_scores[sorted_indices] * 100
    sorted_actual = np.array(y_test)[sorted_indices]
    
    plt.figure(figsize=(12, 6))
    
    # Plot the continuous risk curve across patients
    plt.plot(range(len(sorted_risk)), sorted_risk, color='black', alpha=0.3, label='Continuous Risk Progression Curve')
    
    # Scatter the patients on top of the curve
    plt.scatter(np.where(sorted_actual == 0)[0], sorted_risk[sorted_actual == 0], 
                color='blue', label='Actual: Healthy (0)', s=50, alpha=0.7, edgecolors='k')
    plt.scatter(np.where(sorted_actual == 1)[0], sorted_risk[sorted_actual == 1], 
                color='red', label='Actual: Disease (1)', marker='X', s=70, linewidths=2)
    
    # Add threshold line
    plt.axhline(y=threshold * 100, color='orange', linestyle='--', linewidth=2, label=f'Clinical Triage Threshold ({int(threshold*100)}%)')
    
    plt.title('Patient-Mapped Continuous Risk Scores (Predicting Disease Progression)')
    plt.xlabel('Individual Patients (Ordered by Increasing Risk Score)')
    plt.ylabel('Predicted Continuous Risk Score (%)')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('patient_risk_mapping.png')
    plt.close()
    print("Patient risk mapping chart plotted and saved as 'patient_risk_mapping.png'")
        
    print("-" * 50)

def plot_feature_importance(X, y):
    """
    Train a base model to calculate and visualize which clinical features 
    drive the risk scores the most. This helps identify the 'leakage' risk 
    of tests like thal and ca.
    """
    rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42, class_weight='balanced')
    rf.fit(X, y)
    
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
    
    plt.figure(figsize=(10, 6))
    importances.plot(kind='barh', color='teal', edgecolor='black')
    plt.title('Clinical Feature Importance (Drivers of Risk Score)')
    plt.xlabel('Relative Importance (Tree Splits)')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()
    print("Feature importance analysis chart saved as 'feature_importance.png'")


def main():
    print("Initializing Predictive AI: Risk Scoring for Heart Disease...")
    filepaths = [
        'dataset/processed.cleveland.data',
        'dataset/processed.hungarian.data',
        'dataset/reprocessed.hungarian.data',  # Including the reprocessed file!
        'dataset/processed.switzerland.data',
        'dataset/processed.va.data'
    ]
    
    # Load and preprocess
    df = load_data(filepaths)
    
    if df.empty:
        print("Error: No datasets were loaded successfully.")
        return
    print("\n[Leakage Check] Checking target correlation with features...")
    correlations = df.corr()['target_binary'].drop(['target', 'target_binary'])
    print(correlations.sort_values(ascending=False))
    
    if (correlations.abs() > 0.9).any():
        print("Warning: High correlation detected. Potential Data Leakage!")
    
    X, y = preprocess_data(df)
    
    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Gradient Boosting Model with Cross-Validation
    print("Running 5-Fold Cross Validation for Stability Check...")
    
    base_rf = RandomForestClassifier(
        n_estimators=200, max_depth=5, random_state=42, class_weight='balanced'
    )
    cv_scores = cross_val_score(base_rf, X, y, cv=5, scoring='recall')
    
    print(f"[CV Result] Average Recall (Disease Detection Rate): {cv_scores.mean()*100:.1f}% (+/- {cv_scores.std()*100:.1f}%)\n")
    
    print("Training final Calibrated Random Forest Model...")
    model = train_model(X_train, y_train)
    
    # Generate continuous target (risk scores mapped to patients)
    print("Generating Continuous Risk Scores...")
    risk_scores = generate_risk_scores(model, X_test)
    
    # Plot risk score distribution (healthy vs. diseased)
    plt.figure(figsize=(10, 6))
    sns.histplot(risk_scores[y_test == 0], color='blue', label='No Heart Disease', kde=True, stat='density', alpha=0.5)
    sns.histplot(risk_scores[y_test == 1], color='red', label='Heart Disease Present', kde=True, stat='density', alpha=0.5)
    plt.title('Distribution of Continuous Risk Scores')
    plt.xlabel('Predicted Risk Score (Probability)')
    plt.ylabel('Density')
    plt.legend()
    plt.savefig('risk_scores_distribution.png')
    plt.close()
    print("Risk score distribution analysis plot saved as 'risk_scores_distribution.png'")
    
    # Print a sample of patients mapped to their continuous risk score
    results_df = X_test.copy()
    results_df['Actual_Condition'] = y_test
    results_df['Risk_Score (%)'] = np.round(risk_scores * 100, 2)
    
    print("\nSample Patient Risk Scores:")
    print(results_df[['Actual_Condition', 'Risk_Score (%)']].head(10))
    
    # Evaluate model
    print("\nEvaluating Model...")
    evaluate_model(model, X_test, y_test, risk_scores)
    
    # Save mapping for visualization
    results_df.to_csv('patient_risk_scores.csv', index=False)
    print("Mapped continuous patient risk scores saved to 'patient_risk_scores.csv'")
    
    # 5. Extract Feature Importance to address limitations
    plot_feature_importance(X, y)
    
    # 6. Exporting the trained model
    model_filename = 'xgboost_risk_model.pkl'
    joblib.dump(model, model_filename)
    print(f"\nThe model has been saved as '{model_filename}' for later testing/inference.")

if __name__ == "__main__":
    main()
