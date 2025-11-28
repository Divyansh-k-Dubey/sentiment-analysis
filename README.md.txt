# Sentiment Analysis Web App

A simple web app that performs sentiment analysis on user-provided text using a pre-trained Transformer model from HuggingFace and Streamlit for the UI.

## Features
- Classifies text as positive, negative, etc.
- Shows model confidence score
- Simple and interactive web interface

## Tech Stack
- Python
- Streamlit
- HuggingFace Transformers
- Torch

## How to Run

```bash
git clone <your-repo-link>
cd sentiment-analysis-app
python -m venv venv
venv\Scripts\activate  # On Windows
pip install -r requirements.txt
streamlit run app.py
