# Heart Disease Prediction Project

## Overview
A beginner-friendly machine learning project that predicts the likelihood of heart disease in patients using the UCI Heart Disease dataset. This project demonstrates data preprocessing, exploratory data analysis, and binary classification using scikit-learn.

## Dataset
- **Source**: UCI Heart Disease Dataset
- **Total Patients**: 920
- **Features**: 13 (after preprocessing)
- **Target**: Binary classification (0 = No Disease, 1 = Heart Disease)
- **Class Distribution**: 509 patients with disease, 411 without

## Key Features Analyzed
- Age
- Sex
- Chest Pain Type (cp)
- Resting Blood Pressure (trestbps)
- Cholesterol Level (chol)
- Fasting Blood Sugar (fbs)
- Resting ECG Results (restecg)
- Maximum Heart Rate (thalch)
- Exercise Induced Angina (exang)
- ST Depression (oldpeak)
- Slope of Peak Exercise ST Segment (slope)
- Number of Major Vessels (ca)
- Thalassemia (thal)

## Model Performance

### Logistic Regression
- **Accuracy**: 80.43%
- Simple baseline model

### Random Forest Classifier (Recommended)
- **Accuracy**: 85.87%
- **Precision**: 86%
- **Recall**: 86%
- **Best Performing Model**

## Results & Visualizations

### 1. Heart Disease Distribution
Shows the balance between patients with and without heart disease in the dataset.

![Heart Disease Count](results/plot1_heart_disease_count.png)

### 2. Age Distribution by Disease Status
Analyzes how age correlates with heart disease presence.

![Age Distribution](results/plot2_age_distribution.png)

### 3. Feature Correlation Heatmap
Displays the relationships between all features in the dataset.

![Correlation Heatmap](results/plot3_correlation_heatmap.png)

### 4. Confusion Matrix
Shows the model's prediction accuracy - correct vs incorrect classifications.

![Confusion Matrix](results/plot4_confusion_matrix.png)

### 5. Feature Importance
Identifies which medical factors contribute most to predictions.

![Feature Importance](results/plot5_feature_importance.png)

## Top 3 Important Features
1. **Chest Pain Type (cp)** - 15.5%
2. **Cholesterol (chol)** - 13.0%
3. **Max Heart Rate (thalch)** - 12.8%

## Project Structure
```
HeartDisease/
├── heart_disease.py              # Main Python script
├── heart_disease_uci.csv         # Dataset
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── project_overview.txt          # Project summary
├── techstack.txt                 # Technology stack details
├── HOW_TO_VIEW_SOLUTION.md       # Guide to view results
└── results/                      # Saved visualizations
    ├── plot1_heart_disease_count.png
    ├── plot2_age_distribution.png
    ├── plot3_correlation_heatmap.png
    ├── plot4_confusion_matrix.png
    └── plot5_feature_importance.png
```

## How to Run

### Prerequisites
Install all required dependencies:
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Execute
```bash
python3 heart_disease.py
```

## What the Script Does

1. **Data Loading**: Imports the UCI heart disease dataset
2. **Data Exploration**: Displays dataset statistics and information
3. **Data Preprocessing**:
   - Handles missing values
   - Converts categorical variables to numeric
   - Creates binary target variable
4. **Visualization**: Creates 5 plots showing data distributions and correlations
5. **Data Splitting**: 80% training, 20% testing
6. **Feature Scaling**: StandardScaler normalization
7. **Model Training**: Trains Logistic Regression and Random Forest models
8. **Model Evaluation**: Shows accuracy, classification report, and confusion matrix
9. **Feature Importance**: Identifies which factors matter most
10. **Prediction**: Demonstrates prediction on a sample patient

## Output

The script will:
- Display detailed statistics and analysis in the terminal
- Generate 5 high-quality visualizations saved in the `results/` folder
- Show model accuracy scores and performance metrics
- Provide a summary of the most important features for prediction

All plots are automatically saved as PNG files and can be viewed at any time.

## Learning Objectives

This project is perfect for beginners to learn:
- Data loading and exploration with pandas
- Data preprocessing and cleaning
- Handling missing values
- Encoding categorical variables
- Data visualization with matplotlib and seaborn
- Train-test splitting
- Feature scaling
- Binary classification models
- Model evaluation metrics
- Feature importance analysis

## Future Improvements

- Add more models (SVM, Neural Networks, XGBoost)
- Implement cross-validation
- Hyperparameter tuning
- Create a web interface for predictions
- Add SHAP values for better interpretability
- Deploy as a REST API
