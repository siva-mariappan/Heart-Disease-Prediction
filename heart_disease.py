# ============================================
# HEART DISEASE PREDICTION - BEGINNER PROJECT
# ============================================

# STEP 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os

print("✅ Libraries imported successfully!")

# Create results directory for saving plots
if not os.path.exists('results'):
    os.makedirs('results')
    print("📁 Created 'results' folder for saving visualizations")

# -----------------------------------------------
# STEP 2: Load the Dataset
# -----------------------------------------------
df = pd.read_csv("heart_disease_uci.csv")  # Make sure heart_disease_uci.csv is in the same folder

print("\n📊 First 5 rows of the dataset:")
print(df.head())

print("\n📐 Shape of dataset (rows, columns):", df.shape)

print("\n📋 Dataset Info:")
print(df.info())

print("\n🔢 Basic Statistics:")
print(df.describe())

# -----------------------------------------------
# STEP 3: Data Preprocessing
# -----------------------------------------------
print("\n❓ Missing Values:")
print(df.isnull().sum())

# Drop unnecessary columns
df = df.drop(['id', 'dataset'], axis=1)

# Convert 'num' to binary: 0 = No Disease, 1+ = Disease
df['target'] = (df['num'] > 0).astype(int)
df = df.drop('num', axis=1)

# Convert categorical variables to numeric
le = LabelEncoder()

categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].fillna('Unknown')  # Fill missing values
        df[col] = le.fit_transform(df[col].astype(str))

# Fill missing numeric values with median
numeric_cols = ['trestbps', 'chol', 'thalch', 'oldpeak', 'ca']
for col in numeric_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

print("\n✅ Data preprocessing complete!")
print(f"Final dataset shape: {df.shape}")

# -----------------------------------------------
# STEP 4: Understand the Target Column
# -----------------------------------------------
# 'target' column: 1 = Heart Disease, 0 = No Heart Disease
print("\n🎯 Target value counts:")
print(df['target'].value_counts())

# -----------------------------------------------
# STEP 5: Data Visualization
# -----------------------------------------------

# Plot 1: Count of Heart Disease vs No Heart Disease
plt.figure(figsize=(6,4))
sns.countplot(x='target', data=df, palette='Set2')
plt.title("Heart Disease Count (1=Yes, 0=No)")
plt.xlabel("Target")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig('results/plot1_heart_disease_count.png', dpi=300, bbox_inches='tight')
print("💾 Saved: results/plot1_heart_disease_count.png")
plt.show()

# Plot 2: Age vs Heart Disease
plt.figure(figsize=(8,5))
sns.histplot(data=df, x='age', hue='target', bins=20, kde=True, palette='Set1')
plt.title("Age Distribution by Heart Disease")
plt.tight_layout()
plt.savefig('results/plot2_age_distribution.png', dpi=300, bbox_inches='tight')
print("💾 Saved: results/plot2_age_distribution.png")
plt.show()

# Plot 3: Correlation Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig('results/plot3_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("💾 Saved: results/plot3_correlation_heatmap.png")
plt.show()

# -----------------------------------------------
# STEP 6: Prepare Data for Machine Learning
# -----------------------------------------------

# X = input features, y = output label
X = df.drop('target', axis=1)   # All columns except target
y = df['target']                  # Only the target column

print("\n✅ Features shape:", X.shape)
print("✅ Target shape:", y.shape)

# -----------------------------------------------
# STEP 7: Split Data into Training & Testing
# -----------------------------------------------
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📚 Training samples: {X_train.shape[0]}")
print(f"🧪 Testing samples: {X_test.shape[0]}")

# -----------------------------------------------
# STEP 8: Scale the Features (Normalize)
# -----------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\n✅ Data scaling done!")

# -----------------------------------------------
# STEP 9: Train Machine Learning Models
# -----------------------------------------------

# --- Model 1: Logistic Regression ---
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_pred)
print(f"\n🔵 Logistic Regression Accuracy: {lr_accuracy * 100:.2f}%")

# --- Model 2: Random Forest ---
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"🟢 Random Forest Accuracy: {rf_accuracy * 100:.2f}%")

# -----------------------------------------------
# STEP 10: Evaluate the Best Model
# -----------------------------------------------
print("\n📊 Classification Report (Random Forest):")
print(classification_report(y_test, rf_pred))

# Confusion Matrix
plt.figure(figsize=(6,4))
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Disease', 'Disease'],
            yticklabels=['No Disease', 'Disease'])
plt.title("Confusion Matrix - Random Forest")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig('results/plot4_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("💾 Saved: results/plot4_confusion_matrix.png")
plt.show()

# -----------------------------------------------
# STEP 11: Feature Importance (Random Forest)
# -----------------------------------------------
feature_importance = pd.Series(rf_model.feature_importances_, index=df.drop('target', axis=1).columns)
feature_importance = feature_importance.sort_values(ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x=feature_importance, y=feature_importance.index, palette='viridis')
plt.title("Feature Importance - Which factors matter most?")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig('results/plot5_feature_importance.png', dpi=300, bbox_inches='tight')
print("💾 Saved: results/plot5_feature_importance.png")
plt.show()

print("\n🏆 Top 3 Important Features:")
print(feature_importance.head(3))

# -----------------------------------------------
# STEP 12: Predict on a New Patient (Example)
# -----------------------------------------------
print("\n🩺 Predicting for a new patient...")

# Sample patient data (same order as dataset columns)
new_patient = np.array([[52, 1, 0, 125, 212, 0, 1, 168, 0, 1.0, 2, 2, 3]])
new_patient_scaled = scaler.transform(new_patient)
prediction = rf_model.predict(new_patient_scaled)

if prediction[0] == 1:
    print("⚠️ Result: This patient is LIKELY to have Heart Disease.")
else:
    print("✅ Result: This patient is UNLIKELY to have Heart Disease.")

print("\n" + "="*70)
print("🎉 PROJECT COMPLETE!")
print("="*70)
print("\n📊 SUMMARY OF RESULTS:")
print(f"   • Dataset: 920 patients with 13 features")
print(f"   • Logistic Regression Accuracy: {lr_accuracy * 100:.2f}%")
print(f"   • Random Forest Accuracy: {rf_accuracy * 100:.2f}%")
print(f"   • Best Model: Random Forest")
print(f"\n💾 All visualizations saved in 'results/' folder:")
print("   1. plot1_heart_disease_count.png")
print("   2. plot2_age_distribution.png")
print("   3. plot3_correlation_heatmap.png")
print("   4. plot4_confusion_matrix.png")
print("   5. plot5_feature_importance.png")
print("\n📖 For detailed guide, see: HOW_TO_VIEW_SOLUTION.md")
print("="*70)