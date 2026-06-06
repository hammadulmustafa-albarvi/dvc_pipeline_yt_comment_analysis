# src/model/model_building.py

import pandas as pd
import pickle
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score
import logging
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('model_building')

def main():
    try:
        logger.info("Starting model building...")
        
        # Load parameters
        with open('params.yaml', 'r') as f:
            params = yaml.safe_load(f)['model_building']
        
        # Load data
        train_data = pd.read_csv('data/interim/train_processed.csv')
        
        print(f"Columns: {train_data.columns.tolist()}")
        print(f"Initial shape: {train_data.shape}")
        
        # Remove NaN values from text column
        train_data = train_data.dropna(subset=['clean_comment'])
        print(f"Shape after removing NaN: {train_data.shape}")
        
        # Replace empty strings with a placeholder
        train_data['clean_comment'] = train_data['clean_comment'].astype(str)
        train_data['clean_comment'] = train_data['clean_comment'].apply(lambda x: 'empty' if x.strip() == '' else x)
        
        # Prepare data
        X = train_data['clean_comment']
        y = train_data['category']
        
        print(f"Working with {len(X)} samples")
        print(f"Target classes: {y.unique()}")
        
        # Create TF-IDF vectorizer
        tfidf = TfidfVectorizer(
            ngram_range=tuple(params['ngram_range']),
            max_features=params['max_features'],
            lowercase=True,
            strip_accents='unicode'
        )
        
        # Transform text
        print("Vectorizing text...")
        X_transformed = tfidf.fit_transform(X)
        
        # Train model
        print("Training model...")
        model = LGBMClassifier(
            learning_rate=params['learning_rate'],
            n_estimators=params['n_estimators'],
            max_depth=params['max_depth'],
            verbose=-1,
            random_state=42
        )
        
        model.fit(X_transformed, y)
        
        # Evaluate
        y_pred = model.predict(X_transformed)
        accuracy = accuracy_score(y, y_pred)
        f1 = f1_score(y, y_pred, average='weighted')
        
        # Save model and vectorizer
        with open('lgbm_model.pkl', 'wb') as f:
            pickle.dump(model, f)
        
        with open('tfidf_vectorizer.pkl', 'wb') as f:
            pickle.dump(tfidf, f)
        
        # Save metrics
        import json
        metrics = {
            'accuracy': float(accuracy),
            'f1_score': float(f1),
            'n_samples': len(X),
            'n_classes': len(y.unique())
        }
        with open('metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        print("\n" + "="*50)
        print("✅ SUCCESS!")
        print("="*50)
        print(f"Training Accuracy: {accuracy:.4f}")
        print(f"Training F1 Score: {f1:.4f}")
        print(f"Number of classes: {len(y.unique())}")
        print(f"\nFiles saved:")
        print(f"  - lgbm_model.pkl")
        print(f"  - tfidf_vectorizer.pkl")
        print(f"  - metrics.json")
        print("="*50)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == '__main__':
    main()