# fastapi_app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
from fastapi.middleware.cors import CORSMiddleware

MODEL_PATH = os.getenv("MODEL_PATH", "model/ticket_classifier.pkl")
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model not found at {MODEL_PATH}. Run train.py first.")

model = joblib.load(MODEL_PATH)

app = FastAPI(title="Ticket Classifier API")

# Allow CORS so a Streamlit or other frontend can call it (adjust origins in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# canned replies per intent
CANNED = {
    "PasswordReset": {
        "reply": "🔑 Password Reset: Use the 'Forgot Password' option on the login page. "
                 "If you don't receive the reset email, check spam or reply with your employee ID.",
        "action": "auto_reply"
    },
    "LoginIssue": {
        "reply": "🚪 Login Issue: Your credentials are being rejected. Try resetting your password. "
                 "If problem persists, reply with a screenshot/error and employee ID.",
        "action": "auto_reply"
    },
    "LeaveBalance": {
        "reply": "📅 Leave Balance: Log in to the HR portal → My Profile → Leave Balance. "
                 "If you don't see it, reply with your employee ID for manual check.",
        "action": "auto_reply"
    },
    "Unknown": {
        "reply": "❓ We couldn't confidently classify your request. A human agent will review this ticket.",
        "action": "escalate"
    }
}

class TicketIn(BaseModel):
    ticket_text: str
    channel: str = None
    employee_id: str = None

class TicketOut(BaseModel):
    intent: str
    confidence: float
    reply: str
    action: str

@app.get("/")
def root():
    return {"status": "up", "info": "POST /predict with JSON { ticket_text: ... }"}

@app.post("/predict", response_model=TicketOut)
def predict(ticket: TicketIn):
    text = ticket.ticket_text
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="ticket_text cannot be empty")

    # Rule-based shortcut for super common keywords (high-precision)
    tl = text.lower()
    if "forgot" in tl and "password" in tl or "reset password" in tl:
        intent = "PasswordReset"
        confidence = 0.99
    elif ("can't log in" in tl) or ("can't login" in tl) or ("cannot log in" in tl) or ("password is incorrect" in tl) or ("unable to login" in tl):
        intent = "LoginIssue"
        confidence = 0.90
    else:
        # ML prediction
        probs = model.predict_proba([text])[0]
        idx = probs.argmax()
        intent = model.classes_[idx]
        confidence = float(probs[idx])

        # if confidence is low, fallback to Unknown
        if confidence < 0.6:
            intent = "Unknown"

    canned = CANNED.get(intent, CANNED["Unknown"])
    return {
        "intent": intent,
        "confidence": round(float(confidence), 3),
        "reply": canned["reply"],
        "action": canned["action"]
    }
