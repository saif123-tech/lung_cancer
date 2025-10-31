import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def preprocess_data(filepath):
    """
    Preprocess lung cancer dataset for machine learning
    
    Parameters:
    filepath (str): Path to the lung cancer CSV file
    
    Returns:
    tuple: (X, y, scaler) where X is the feature matrix, y is the target vector, and scaler is the fitted scaler
    """
    # Load the dataset
    df = pd.read_csv(filepath)
    
    # Handle missing values
    imputer = SimpleImputer(strategy='most_frequent')
    df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
    
    # Clean column names (remove trailing spaces)
    df.columns = df.columns.str.strip()
    
    # Encode categorical features
    # Convert gender to binary (M: 0, F: 1)
    df['GENDER'] = df['GENDER'].map({'M': 0, 'F': 1})
    
    # Convert target variable to binary (YES: 1, NO: 0)
    df['LUNG_CANCER'] = df['LUNG_CANCER'].map({'YES': 1, 'NO': 0})
    
    # Convert all other columns to numeric (they appear to be categorical with values 1, 2)
    for col in df.columns:
        if col not in ['GENDER', 'LUNG_CANCER']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Scale numerical features (Age)
    scaler = StandardScaler()
    df[['AGE']] = scaler.fit_transform(df[['AGE']])
    
    # Prepare features and target
    X = df.drop('LUNG_CANCER', axis=1)
    y = df['LUNG_CANCER']
    
    return X, y, scaler

def get_feature_names():
    """Return the feature names for the lung cancer dataset"""
    return [
        'GENDER', 'AGE', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY', 
        'PEER_PRESSURE', 'CHRONIC_DISEASE', 'FATIGUE', 'ALLERGY', 
        'WHEEZING', 'ALCOHOL_CONSUMING', 'COUGHING', 
        'SHORTNESS_OF_BREATH', 'SWALLOWING_DIFFICULTY', 'CHEST_PAIN'
    ]

if __name__ == "__main__":
    # Test the preprocessing function
    X, y, scaler = preprocess_data('../data/survey_lung_cancer.csv')
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    print(f"Feature names: {list(X.columns)}")
