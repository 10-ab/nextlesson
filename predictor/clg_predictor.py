import pandas as pd
import json
import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# --- Define paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CUTOFF_DATA_FILE = os.path.join(BASE_DIR, 'neet_cutoffs_dataset.json')
MARKS_VS_RANK_FILE = os.path.join(BASE_DIR, 'neet_marks_vs_rank_overall.csv')
MODEL_FILE = os.path.join(BASE_DIR, 'admission_model.joblib')
PREPROCESSOR_FILE = os.path.join(BASE_DIR, 'preprocessor.joblib')

def estimate_rank_range_from_marks(marks_obtained):
    # This function remains the same as before
    try:
        df = pd.read_csv(MARKS_VS_RANK_FILE)
        score_window = df[(df['marks'] >= marks_obtained - 2) & (df['marks'] <= marks_obtained + 2)]
        if score_window.empty: return None, None
        min_rank = int(score_window['rank'].min())
        max_rank = int(score_window['rank'].max())
        return min_rank, max_rank
    except Exception:
        return None, None

def create_training_data(df):
    """Generates a labeled dataset of admitted/not admitted examples."""
    print("Generating training data from cutoffs...")
    examples = []
    for _, row in df.iterrows():
        cutoff = row['cutoff_max_rank']
        # Create 10 positive examples (admitted) and 10 negative examples (not admitted)
        # for a more balanced dataset.
        for _ in range(10):
            # Admitted: rank is better (lower) than cutoff
            admitted_rank = np.random.randint(row['cutoff_min_rank'], cutoff + 1)
            examples.append({**row, 'student_rank': admitted_rank, 'admitted': 1})
            # Not Admitted: rank is worse (higher) than cutoff
            not_admitted_rank = np.random.randint(cutoff + 1, cutoff * 1.2)
            examples.append({**row, 'student_rank': not_admitted_rank, 'admitted': 0})
    return pd.DataFrame(examples)

def train_admission_model():
    """
    Preprocesses data, trains the logistic regression model, and saves it.
    This function should be run once offline to train your model.
    """
    print("--- Starting Model Training ---")
    try:
        df = pd.read_json(CUTOFF_DATA_FILE)
        df.dropna(subset=['cutoff_max_rank', 'cutoff_min_rank', 'caste', 'college_name', 'type'], inplace=True)
    except (FileNotFoundError, ValueError):
        print("Error: Cutoff data file not found or invalid. Training aborted.")
        return

    # 1. Feature Engineering
    training_df = create_training_data(df)
    
    # Define features (X) and target (y)
    features = ['student_rank', 'college_name', 'type', 'caste', 'domicile_state']
    target = 'admitted'
    X = training_df[features]
    y = training_df[target]

    # 2. Preprocessing
    categorical_features = ['college_name', 'type', 'caste', 'domicile_state']
    numerical_features = ['student_rank']

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

    # 3. Model Training
    # Create a pipeline that preprocesses data and then trains the model
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(random_state=42, solver='liblinear'))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training the Logistic Regression model...")
    model.fit(X_train, y_train)

    # 4. Evaluation
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Training Complete. Accuracy: {accuracy:.4f}")
    # print(classification_report(y_test, y_pred))

    # 5. Save the trained model and preprocessor
    joblib.dump(model, MODEL_FILE)
    print(f"Model saved to {MODEL_FILE}")

def predict_admission_probability(user_marks, college_name, college_type, user_caste, user_domicile):
    """
    Predicts admission probability for a preferred college AND suggests a realistic alternative.
    """
    try:
        model = joblib.load(MODEL_FILE)
        cutoff_df = pd.read_json(CUTOFF_DATA_FILE)
    except FileNotFoundError:
        return {"error": "Model or data files not found. Please train the model and run the scrapers first."}

    # Use the worst-case rank from the estimated range for a conservative prediction
    _, estimated_rank = estimate_rank_range_from_marks(user_marks) 
    if estimated_rank is None:
        return {"error": "Could not estimate rank from marks."}

    # --- 1. PREDICTION FOR USER'S PREFERRED COLLEGE ---
    preferred_college_data = cutoff_df[
        (cutoff_df['college_name'] == college_name) &
        (cutoff_df['caste'] == user_caste.upper()) &
        (cutoff_df['domicile_state'].isin([user_domicile, 'All India']))
    ]

    if preferred_college_data.empty:
        return {"error": f"No historical cutoff data found for {college_name} with the selected criteria."}
    
    historical_cutoff = int(preferred_college_data.iloc[0]['cutoff_max_rank'])
    
    input_data = pd.DataFrame([{'student_rank': estimated_rank, 'college_name': college_name, 'type': college_type, 'caste': user_caste.upper(), 'domicile_state': user_domicile}])
    probability = model.predict_proba(input_data)[0][1]
    rank_gap = estimated_rank - historical_cutoff
    gap_description = f"You are approximately {-rank_gap} ranks ahead of the historical cutoff." if rank_gap <= 0 else f"You are approximately {rank_gap} ranks behind the historical cutoff."
    
    preferred_college_result = {
        "college_name": college_name,
        "admission_probability": round(probability * 100, 2),
        "rank_gap": rank_gap,
        "gap_description": gap_description
    }

    # --- 2. NEW: FIND A REALISTIC COLLEGE SUGGESTION ---
    realistic_suggestion = None
    
    # Filter all colleges available to the user
    available_colleges_df = cutoff_df[
        (cutoff_df['caste'] == user_caste.upper()) &
        (cutoff_df['domicile_state'].isin([user_domicile, 'All India']))
    ]
    
    # Find colleges where the user's rank is a safe bet (rank is better than the cutoff)
    safe_colleges_df = available_colleges_df[available_colleges_df['cutoff_max_rank'] >= estimated_rank].copy()
    
    if not safe_colleges_df.empty:
        # Sort these safe colleges by their cutoff rank in ascending order
        safe_colleges_df = safe_colleges_df.sort_values(by='cutoff_max_rank', ascending=True)
        # The "most realistic" is the best college they can safely get into.
        # This is the first one in the sorted list.
        best_safe_option = safe_colleges_df.iloc[0]
        realistic_suggestion = {
            "college_name": best_safe_option['college_name'],
            "historical_cutoff": int(best_safe_option['cutoff_max_rank']),
            "chance_description": "This is a likely option based on your estimated rank."
        }

    # --- 3. COMBINE AND RETURN BOTH RESULTS ---
    return {
        "estimated_rank": estimated_rank,
        "preferred_college_prediction": preferred_college_result,
        "realistic_college_suggestion": realistic_suggestion
    }

# --- To train your model, you would run this script directly once ---
if __name__ == '__main__':
    # This will create the model file 'admission_model.joblib'
    train_admission_model()