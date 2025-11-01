# src/predict.py
import joblib

MODEL_PATH = r'D:\GUVI\tfidf_logreg.joblib'

class SentimentPredictor:
    def __init__(self, model_path=MODEL_PATH):
        self.pipe = joblib.load(model_path)

    def predict(self, text):
        return self.pipe.predict([text])[0]

if __name__ == '__main__':
    p = SentimentPredictor()
    print(p.predict('I love ChatGPT.'))