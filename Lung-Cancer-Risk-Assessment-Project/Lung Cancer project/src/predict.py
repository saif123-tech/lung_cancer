"""
Lung Cancer Prediction Module
"""
import pandas as pd
import numpy as np
import joblib
from src.preprocessing import preprocess_data

class LungCancerPredictor:
    def __init__(self, model_path='./models/lung_cancer_model.pkl', 
                 feature_names_path='./models/feature_names.pkl',
                 scaler_path='./models/scaler.pkl'):
        """
        Initialize the lung cancer predictor
        
        Parameters:
        model_path (str): Path to the trained model
        feature_names_path (str): Path to the feature names file
        scaler_path (str): Path to the scaler file
        """
        try:
            self.model = joblib.load(model_path)
            self.feature_names = joblib.load(feature_names_path)
            self.scaler = joblib.load(scaler_path)
            print("Model, feature names, and scaler loaded successfully")
        except FileNotFoundError:
            print("Model files not found. Please train the model first.")
            self.model = None
            self.feature_names = None
            self.scaler = None
    
    def predict_single(self, features_dict):
        """
        Predict lung cancer for a single sample
        
        Parameters:
        features_dict (dict): Dictionary containing feature values
        
        Returns:
        dict: Prediction results with probability and confidence
        """
        if self.model is None:
            return {"error": "Model not loaded. Please train the model first."}
        
        try:
            # Create a feature vector with default values
            features = np.zeros(len(self.feature_names))
            
            # Map input features to the correct positions
            for feature_name, value in features_dict.items():
                # Clean feature name to match training data (convert to uppercase and handle spaces)
                clean_name = feature_name.upper()
                if clean_name in self.feature_names:
                    idx = list(self.feature_names).index(clean_name)
                    
                    # Handle special cases
                    if clean_name == 'GENDER':
                        # Convert gender to numeric (M: 0, F: 1)
                        if isinstance(value, str):
                            features[idx] = 0 if value.upper() in ['M', 'MALE'] else 1
                        else:
                            features[idx] = value
                    elif clean_name == 'AGE':
                        # Scale age using the trained scaler
                        age_array = np.array([[value]])
                        features[idx] = self.scaler.transform(age_array)[0][0]
                    else:
                        # For other features, use as-is (they should be numeric)
                        features[idx] = float(value)
            
            # Make prediction
            prediction = self.model.predict([features])[0]
            probability = self.model.predict_proba([features])[0]
            
            # Format results
            result = {
                'prediction': int(prediction),
                'prediction_label': 'HIGH RISK' if prediction == 1 else 'LOW RISK',
                'probability_high_risk': float(probability[1]),
                'probability_low_risk': float(probability[0]),
                'confidence': float(max(probability)),
                'features_used': dict(zip(self.feature_names, features))
            }
            
            return result
            
        except Exception as e:
            return {"error": f"Prediction failed: {str(e)}"}
    
    def predict_batch(self, data):
        """
        Predict lung cancer for multiple samples
        
        Parameters:
        data (list): List of dictionaries containing feature values
        
        Returns:
        list: List of prediction results
        """
        results = []
        for sample in data:
            results.append(self.predict_single(sample))
        return results
    
    def get_feature_names(self):
        """Return the feature names used by the model"""
        return self.feature_names if self.feature_names else []

def predict_from_csv(csv_filepath):
    """
    Make predictions from a CSV file
    
    Parameters:
    csv_filepath (str): Path to CSV file with features
    
    Returns:
    pandas.DataFrame: DataFrame with predictions
    """
    try:
        # Load and preprocess data
        X, y, _ = preprocess_data(csv_filepath)
        
        # Load model
        predictor = LungCancerPredictor()
        if predictor.model is None:
            return None
        
        # Make predictions
        predictions = predictor.model.predict(X)
        probabilities = predictor.model.predict_proba(X)
        
        # Create results DataFrame
        results_df = X.copy()
        results_df['prediction'] = predictions
        results_df['prediction_label'] = results_df['prediction'].map({1: 'HIGH RISK', 0: 'LOW RISK'})
        results_df['probability_high_risk'] = probabilities[:, 1]
        results_df['probability_low_risk'] = probabilities[:, 0]
        results_df['confidence'] = np.max(probabilities, axis=1)
        
        return results_df
        
    except Exception as e:
        print(f"Error making predictions from CSV: {str(e)}")
        return None

if __name__ == "__main__":
    # Test the predictor
    predictor = LungCancerPredictor()
    
    # Test with sample data
    sample_data = {
        'GENDER': 'M',
        'AGE': 65,
        'SMOKING': 2,
        'YELLOW_FINGERS': 2,
        'ANXIETY': 1,
        'PEER_PRESSURE': 1,
        'CHRONIC DISEASE': 2,
        'FATIGUE': 2,
        'ALLERGY': 1,
        'WHEEZING': 2,
        'ALCOHOL CONSUMING': 2,
        'COUGHING': 2,
        'SHORTNESS OF BREATH': 2,
        'SWALLOWING DIFFICULTY': 2,
        'CHEST PAIN': 2
    }
    
    result = predictor.predict_single(sample_data)
    print("Sample prediction result:")
    print(result)
    
    # Show available feature names
    print(f"\nAvailable features: {predictor.get_feature_names()}")
