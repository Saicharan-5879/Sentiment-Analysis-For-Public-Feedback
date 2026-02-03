import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV
import joblib
import os
import sys

sys.path.append('..')
from utils.data_processor import DataProcessor
from config import Config

class SentimentModelTrainer:
    def __init__(self):
        self.config = Config()
        self.processor = DataProcessor()
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.MAX_FEATURES,
            ngram_range=(1, 2),
            stop_words='english'
        )
        self.models = {
            'logistic_regression': LogisticRegression(random_state=Config.RANDOM_STATE),
            'random_forest': RandomForestClassifier(random_state=Config.RANDOM_STATE),
            'svm': SVC(random_state=Config.RANDOM_STATE)
        }
    
    def load_data(self, file_path):
        """Load and prepare data"""
        df = pd.read_csv(file_path)
        df = self.processor.prepare_data(df)
        return df
    
    def train_models(self, data_path=None, df=None):
        """Train multiple models and select the best one"""
        if df is None and data_path:
            df = self.load_data(data_path)
        elif df is None:
            raise ValueError("Either data_path or df must be provided")
        
        # Prepare features and labels
        X = df['processed_text']
        y = df['sentiment']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.TEST_SIZE, random_state=self.config.RANDOM_STATE
        )
        
        # Vectorize text
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        best_model = None
        best_score = 0
        best_model_name = ""
        
        # Train and evaluate models
        results = {}
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train_vec, y_train)
            y_pred = model.predict(X_test_vec)
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'report': classification_report(y_test, y_pred)
            }
            
            if accuracy > best_score:
                best_score = accuracy
                best_model = model
                best_model_name = name
        
        print(f"\nBest model: {best_model_name} with accuracy: {best_score:.4f}")
        
        # Save the best model and vectorizer
        self.save_model(best_model, self.vectorizer)
        
        return best_model, results
    
    def save_model(self, model, vectorizer):
        """Save the trained model and vectorizer"""
        # Create models directory if it doesn't exist
        os.makedirs(os.path.dirname(self.config.MODEL_PATH), exist_ok=True)
        
        joblib.dump(model, self.config.MODEL_PATH)
        joblib.dump(vectorizer, self.config.VECTORIZER_PATH)
        print(f"Model saved to {self.config.MODEL_PATH}")
        print(f"Vectorizer saved to {self.config.VECTORIZER_PATH}")

if __name__ == "__main__":
    # Train model with sample data
    trainer = SentimentModelTrainer()
    trainer.train_models('data/sample_data.csv')