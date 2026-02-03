import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import base64
from io import BytesIO

class Visualization:
    def __init__(self):
        self.sentiment_colors = {
            'Positive': '#2ecc71',
            'Neutral': '#f39c12', 
            'Negative': '#e74c3c'
        }
    
    def create_sentiment_pie_chart(self, df, sentiment_column='sentiment_label'):
        """Create a pie chart of sentiment distribution"""
        sentiment_counts = df[sentiment_column].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=sentiment_counts.index,
            values=sentiment_counts.values,
            marker_colors=[self.sentiment_colors[label] for label in sentiment_counts.index]
        )])
        
        fig.update_layout(
            title='Sentiment Distribution',
            showlegend=True
        )
        
        return fig
    
    def create_sentiment_bar_chart(self, df, sentiment_column='sentiment_label'):
        """Create a bar chart of sentiment counts"""
        sentiment_counts = df[sentiment_column].value_counts()
        
        fig = go.Figure(data=[go.Bar(
            x=sentiment_counts.index,
            y=sentiment_counts.values,
            marker_color=[self.sentiment_colors[label] for label in sentiment_counts.index]
        )])
        
        fig.update_layout(
            title='Sentiment Counts',
            xaxis_title='Sentiment',
            yaxis_title='Count'
        )
        
        return fig
    
    def create_wordcloud(self, df, text_column='processed_text', sentiment=None):
        """Create a word cloud for specified sentiment"""
        if sentiment:
            texts = df[df['sentiment_label'] == sentiment][text_column]
        else:
            texts = df[text_column]
        
        all_text = ' '.join(texts.astype(str))
        
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=100
        ).generate(all_text)
        
        # Convert to base64 for HTML display
        img_buffer = BytesIO()
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(img_buffer, format='png', bbox_inches='tight')
        plt.close()
        
        img_buffer.seek(0)
        img_str = base64.b64encode(img_buffer.read()).decode()
        
        return f"data:image/png;base64,{img_str}"
    
    def create_timeseries_analysis(self, df, date_column=None):
        """Create time series analysis if date column exists"""
        if date_column and date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column])
            daily_sentiment = df.groupby([date_column, 'sentiment_label']).size().unstack(fill_value=0)
            
            fig = go.Figure()
            for sentiment in daily_sentiment.columns:
                fig.add_trace(go.Scatter(
                    x=daily_sentiment.index,
                    y=daily_sentiment[sentiment],
                    name=sentiment,
                    line=dict(color=self.sentiment_colors[sentiment])
                ))
            
            fig.update_layout(
                title='Sentiment Over Time',
                xaxis_title='Date',
                yaxis_title='Count'
            )
            
            return fig
        return None