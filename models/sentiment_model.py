import joblib
import pandas as pd
import sys
import os

sys.path.append('..')
from utils.data_processor import DataProcessor
from config import Config

class SentimentAnalyzer:
    def __init__(self):
        self.config = Config()
        self.processor = DataProcessor()
        self.model = None
        self.vectorizer = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model and vectorizer"""
        try:
            self.model = joblib.load(self.config.MODEL_PATH)
            self.vectorizer = joblib.load(self.config.VECTORIZER_PATH)
            print("Model loaded successfully")
        except FileNotFoundError:
            print("Model files not found. Please train the model first.")
            self.model = None
            self.vectorizer = None
    
    def analyze_sentiment(self, text):
        """Analyze sentiment of a single text"""
        if self.model is None or self.vectorizer is None:
            return self.processor.get_textblob_sentiment(text)
        
        # Preprocess text
        cleaned_text = self.processor.clean_text(text)
        processed_text = self.processor.tokenize_and_lemmatize(cleaned_text)
        
        # Vectorize and predict
        text_vec = self.vectorizer.transform([processed_text])
        prediction = self.model.predict(text_vec)[0]
        
        return prediction
    
    def analyze_batch(self, texts):
        """Analyze sentiment for multiple texts"""
        results = []
        for text in texts:
            sentiment = self.analyze_sentiment(text)
            sentiment_label = self.config.SENTIMENT_LABELS[sentiment]
            results.append({
                'text': text,
                'sentiment': sentiment,
                'sentiment_label': sentiment_label
            })
        return results
    
    def analyze_dataframe(self, df, text_column='feedback'):
        """Analyze sentiment for a DataFrame"""
        df_copy = df.copy()
        df_copy['sentiment'] = df_copy[text_column].apply(self.analyze_sentiment)
        df_copy['sentiment_label'] = df_copy['sentiment'].map(self.config.SENTIMENT_LABELS)
        return df_copy