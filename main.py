import pandas as pd
import numpy as np
import pickle
import os
from model import RSVD

def load_assets():
    if not os.path.exists("models/rsvd_model.pkl"):
        print("Error: Trained model not found. Please run 'python train.py' first.")
        return None, None, None
        
    with open("models/rsvd_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return model, scaler, encoders

def get_student_input(df_example):
    """Only collect actual student attributes, not outcomes."""
    print("\n" + "-"*50)
    print("ENTER STUDENT PROFILE")
    print("-"*50)
    
    # These are the columns that define the student BEFORE they enter the workforce
    input_cols = [
        'Age', 'Gender', 'High_School_GPA', 'SAT_Score', 'University_GPA', 
        'Field_of_Study', 'Internships_Completed', 'Projects_Completed', 
        'Certifications', 'Soft_Skills_Score', 'Networking_Score'
    ]
    
    input_data = {}
    for col in input_cols:
        if df_example[col].dtype == 'object':
            options = sorted(df_example[col].unique())
            print(f"\nSelect {col}: ({', '.join(options)})")
            val = input(f"   > ").strip()
            while val not in options:
                print(f"   ! Invalid choice. Matches required for: {options}")
                val = input(f"   > ").strip()
            input_data[col] = val
        else:
            min_v, max_v = df_example[col].min(), df_example[col].max()
            mean_v = df_example[col].mean()
            
            val_input = input(f"Enter {col} (Range {min_v}-{max_v}, Default {mean_v:.2f}): ").strip()
            if val_input == "":
                input_data[col] = mean_v
            else:
                try:
                    input_data[col] = float(val_input)
                except ValueError:
                    input_data[col] = mean_v
                    
    return input_data

def main():
    print("="*70)
    print("      TRAJECTORY - RSVD BASED CAREER PREDICTION SYSTEM")
    print("="*70)
    
    model, scaler, encoders = load_assets()
    if model is None: return

    # Schema reference
    df_example = pd.read_csv("data/education_career_success.csv")
    
    # 1. Collect Input
    user_profile = get_student_input(df_example)
    
    # 2. Preparation: Add placeholders for all targets
    all_cols = list(df_example.drop('Student_ID', axis=1).columns)
    full_data = {}
    for col in all_cols:
        if col in user_profile:
            full_data[col] = user_profile[col]
        else:
            # Targets are filled with mean for the matrix structure
            if df_example[col].dtype == 'object':
                full_data[col] = df_example[col].mode()[0]
            else:
                full_data[col] = df_example[col].mean()
    
    # 3. Process
    input_df = pd.DataFrame([full_data])[all_cols]
    processed_input = input_df.copy()
    for col, le in encoders.items():
        if col in processed_input.columns:
            try:
                processed_input[col] = le.transform(processed_input[col])
            except:
                processed_input[col] = 0
                
    scaled_input = scaler.transform(processed_input)
    
    # 4. Infer Latent Factors for this student
    _, V = model.get_latent_features()
    latent_dim = V.shape[1]
    u_new = np.dot(scaled_input, V) @ np.linalg.inv(np.dot(V.T, V) + model.reg * np.eye(latent_dim))
    
    # 5. Predict outcomes
    full_prediction_scaled = np.dot(u_new, V.T)
    pred_df_scaled = pd.DataFrame(full_prediction_scaled, columns=processed_input.columns)
    pred_df_original = pd.DataFrame(scaler.inverse_transform(pred_df_scaled), columns=processed_input.columns)
    
    # 6. Interpret categorical predictions
    # For categoricals like Entrepreneurship or Job Level, inverse_transform gives a number. 
    # We round it and map back using encoders.
    for col in encoders:
        if col not in user_profile:
            idx = int(round(pred_df_original[col].values[0]))
            idx = max(0, min(idx, len(encoders[col].classes_) - 1))
            pred_df_original[col] = encoders[col].inverse_transform([idx])[0]

    # 7. Print Predictions
    print("\n" + "-"*60)
    print(" " * 18 + "PREDICTED CAREER FUTURE")
    print("-"*60)
    
    p = pred_df_original.iloc[0]
    print(f"Starting Salary:      ${p['Starting_Salary']:,.2f}")
    print(f"Potential Job Offers:  {int(round(p['Job_Offers']))}")
    print(f"Career Satisfaction:   {p['Career_Satisfaction']:.1f}/10")
    print(f"Time to Promotion:    {p['Years_to_Promotion']:.1f} Years")
    print(f"Target Job Level:      {p['Current_Job_Level']}")
    print(f"Work-Life Balance:    {p['Work_Life_Balance']:.1f}/10")
    print(f"Entrepreneurship:      {p['Entrepreneurship']}")
    print("-"*60)
    

if __name__ == "__main__":
    main()
