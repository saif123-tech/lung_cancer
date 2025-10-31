# Lung Cancer Detection Project

A machine learning-based web application for predicting lung cancer risk based on patient symptoms and demographic data.

## Project Structure

```
lung_cancer_detection/
│
├── data/                      # Raw and processed datasets
│   └── survey_lung_cancer.csv
│
├── models/                    # Saved ML models
│   ├── lung_cancer_model.pkl
│   ├── feature_names.pkl
│   └── scaler.pkl
│
├── notebooks/                 # Jupyter notebooks for EDA & prototyping
│
├── src/                       # Source code
│   ├── preprocessing.py       # Data cleaning & feature engineering
│   ├── train_model.py         # Model training & evaluation
│   ├── predict.py             # Prediction logic
│   └── utils.py               # Helper functions
│
├── webapp/                    # Web application
│   ├── static/                # CSS, JS, images
│   │   ├── css/
│   │   │   └── style.css
│   │   └── js/
│   │       └── script.js
│   ├── templates/             # HTML templates
│   │   ├── index.html         # Original assessment page
│   │   ├── new_page.html      # New advanced assessment page
│   │   └── results.html       # Results display page
│   └── fastapi_app.py         # FastAPI backend
│
├── reports/                   # Generated prediction reports
│
├── requirements.txt           # Python dependencies
└── README.md                  # Project overview
```

## Dataset

The project uses the "Lung Cancer Prediction" dataset containing 309 instances with 16 attributes:

- **Demographic Features**: GENDER, AGE
- **Lifestyle Factors**: SMOKING, ALCOHOL CONSUMING
- **Symptoms** (rated 1-2 where 1=Mild/No, 2=Severe/Yes):
  - YELLOW_FINGERS, ANXIETY, PEER_PRESSURE, CHRONIC DISEASE
  - FATIGUE, ALLERGY, WHEEZING, COUGHING
  - SHORTNESS OF BREATH, SWALLOWING DIFFICULTY, CHEST PAIN
- **Target**: LUNG_CANCER (YES/NO)

## Installation

1. Clone or download the project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Train the Model

```bash
python src/train_model.py
```

This will:
- Preprocess the data
- Train multiple machine learning models
- Perform hyperparameter tuning
- Save the best model to `models/lung_cancer_model.pkl`
- Generate evaluation reports in `reports/`

### 2. Run the FastAPI Web Application

```bash
cd webapp
python fastapi_app.py
```

Visit `http://localhost:8000` in your browser to use the original web interface.

### 3. Access the New Advanced Web Page

The new advanced assessment page is available at:
```
http://localhost:8000/new
```

### 4. Make Predictions Programmatically

```python
from src.predict import LungCancerPredictor, predict_from_csv

# Single prediction
predictor = LungCancerPredictor()
result = predictor.predict_single({
    'GENDER': 'M',
    'AGE': 65,
    'SMOKING': 2,
    # ... other features
})

# Batch prediction from CSV
results = predict_from_csv('path/to/data.csv')
```

## Features

- **Multiple ML Models**: Logistic Regression, Random Forest, SVM, Gradient Boosting, etc.
- **Hyperparameter Tuning**: Automated optimization using GridSearchCV
- **Web Interface**: User-friendly form for risk assessment
- **Advanced Web Page**: Modern glass-morphism design with enhanced UI/UX
- **Real-time Predictions**: Instant results with confidence scores
- **Comprehensive Reports**: Confusion matrix, ROC curves, feature importance
- **Health Recommendations**: Personalized health advice based on risk factors

## New Features (Latest Update)

### Advanced Web Interface (`/new` endpoint)
- Modern glass-morphism design with gradient backgrounds
- Improved form layout with grid-based organization
- Enhanced modal-based results display
- Better mobile responsiveness
- Smooth animations and transitions

### FastAPI Backend
- High-performance API with async support
- Enhanced error handling and logging
- Comprehensive health recommendations system
- Real-time prediction processing

## Model Performance

The trained Random Forest model typically achieves:
- Accuracy: ~90-95%
- ROC AUC: ~0.95-0.98
- Good balance between precision and recall

## API Endpoints

- `GET /` - Original web interface
- `GET /new` - New advanced web interface
- `GET /results` - Results display page
- `POST /predict` - Make prediction (accepts JSON)
- `GET /features` - List available features

## Example Prediction Request

```json
{
  "GENDER": "M",
  "AGE": 65,
  "SMOKING": 2,
  "YELLOW_FINGERS": 2,
  "ANXIETY": 1,
  "PEER_PRESSURE": 1,
  "CHRONIC_DISEASE": 2,
  "FATIGUE": 2,
  "ALLERGY": 1,
  "WHEEZING": 2,
  "ALCOHOL_CONSUMING": 2,
  "COUGHING": 2,
  "SHORTNESS_OF_BREATH": 2,
  "SWALLOWING_DIFFICULTY": 2,
  "CHEST_PAIN": 2
}
```

## Health Recommendations System

The application provides personalized health recommendations based on:
- Risk level (High/Low)
- Specific risk factors identified
- Age and lifestyle factors
- Symptom severity
- Model confidence level

## Disclaimer

This project is for educational and research purposes only. The predictions are based on machine learning models and should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult qualified healthcare providers for medical concerns.

## License

This project is open source and available under the MIT License.
