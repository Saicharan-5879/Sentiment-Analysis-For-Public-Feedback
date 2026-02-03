import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
import string

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class DataProcessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.punctuation = string.punctuation
        
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)
        
        # Remove punctuation and numbers
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\d+', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        """Tokenize and lemmatize text"""
        tokens = nltk.word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words and token not in self.punctuation]
        return ' '.join(tokens)
    
    def get_textblob_sentiment(self, text):
        """Get sentiment using TextBlob"""
        analysis = TextBlob(text)
        # Convert polarity to discrete classes
        if analysis.sentiment.polarity > 0.1:
            return 1  # Positive
        elif analysis.sentiment.polarity < -0.1:
            return -1  # Negative
        else:
            return 0  # Neutral
    
    def prepare_data(self, df, text_column='feedback', label_column='sentiment'):
        """Prepare data for model training"""
        # Clean text
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        df['processed_text'] = df['cleaned_text'].apply(self.tokenize_and_lemmatize)
        
        # If no labels, use TextBlob for initial sentiment
        if label_column not in df.columns:
            df['sentiment'] = df['processed_text'].apply(self.get_textblob_sentiment)
        
        return df