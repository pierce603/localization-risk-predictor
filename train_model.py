import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Load clean data
df = pd.read_csv('data.csv')

# Convert text columns to numbers (ML models require numeric input)
le_dict = {}
categorical_cols = ['language_pair', 'vendor', 'project_type', 'urgency']

for col in categorical_cols:
    le_dict[col] = LabelEncoder()
    df[f'{col}_encoded'] = le_dict[col].fit_transform(df[col])

# Features (X) and Target (y)
feature_cols = ['word_count', 'actual_days', 
                'language_pair_encoded', 'vendor_encoded', 
                'project_type_encoded', 'urgency_encoded']

X = df[feature_cols]
y = df['on_time']

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train a Random Forest classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)

print("=== MODEL TRAINING COMPLETE ===")
print(f"Training Accuracy: {train_accuracy:.1%}")
print(f"Test Accuracy: {test_accuracy:.1%}")

# Feature importance - what drives delays?
print("\n=== WHAT CAUSES DELAYS? ===")
importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

for _, row in importance_df.iterrows():
    bar = '█' * int(row['Importance'] * 50)
    print(f"{row['Feature']:25} {row['Importance']:.3f} {bar}")

# Save the model and encoders
joblib.dump(model, 'localization_risk_model.pkl')
joblib.dump(le_dict, 'label_encoders.pkl')
print("\n✅ Model saved as 'localization_risk_model.pkl'")
print("✅ Encoders saved as 'label_encoders.pkl'")