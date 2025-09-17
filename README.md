# AI Ticket Assistant (minimal implementation)

Files:
- train.py            # trains and saves model to model/ticket_classifier.pkl
- fastapi_app.py      # FastAPI API to serve /predict
- streamlit_app.py    # Streamlit demo UI (uses saved model locally)
- requirements.txt

This project implements an AI Ticket Answering System that classifies employee support tickets into predefined categories using TF-IDF and Logistic Regression.
It provides automated, polite responses for each ticket type to simplify IT/HR support.
A Streamlit web interface allows users to input tickets and view predictions in real-time.
The system is fully deployable, lightweight, and showcases end-to-end AI application from model training to interactive UI.
## 1) Setup (local)
1. Create & activate a Python environment (recommended):

2. Install dependencies:
pip install -r requirements.txt

3. Train the model (creates model/ticket_classifier.pkl):
python train.py

## 2) Run Streamlit demo (local)
streamlit run streamlit_app.py

## PUBLIC Link to app: https://ticketanswering.streamlit.app/
-Deployed on streamlit cloud
