import dotenv
from transformers import pipeline
import os
from openai import OpenAI

dotenv.load_dotenv()

class Analyzer():
    def __init__(self):
        self.classifier = pipeline('zero-shot-classification', 'typeform/distilbert-base-uncased-mnli')
        
        self.messages = [
                    {
                        "role": "system",
                        "content": "Clasify the sentiment of the text as positive, negative, or neutral" 
                    }
                ]

    def sentiment_analysis(self, text):
        labels = ['finance', 'health', 'sport']

        result = self.classifier(text, candidate_labels= labels)
        
        return result



def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis('fitness activity is good for our body')
    print(sentiment)

if __name__ == "__main__":
    main()