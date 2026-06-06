# src/model/model_evaluation.py

import pandas as pd
import pickle
import json
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime

# Load model and vectorizer
model = pickle.load(open('lgbm_model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

# Load test data
test = pd.read_csv('data/interim/test_processed.csv')
test = test.dropna(subset=['clean_comment'])
test['clean_comment'] = test['clean_comment'].astype(str)

# Transform and predict
X_test = tfidf.transform(test['clean_comment'])
y_pred = model.predict(X_test)
y_true = test['category']

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
report = classification_report(y_true, y_pred, output_dict=True)

# Save experiment info
experiment_info = {
    'timestamp': datetime.now().isoformat(),
    'test_accuracy': float(accuracy),
    'classification_report': report
}

with open('experiment_info.json', 'w') as f:
    json.dump(experiment_info, f, indent=4)

print(f"✅ Evaluation complete!")
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Results saved to: experiment_info.json")