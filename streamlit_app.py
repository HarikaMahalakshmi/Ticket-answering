# streamlit_app.py
import streamlit as st
import joblib
import os

st.set_page_config(page_title="AI Ticket Assistant", page_icon="🤖", layout="centered")

st.title("🤖 AI Ticket Assistant")
st.write("Type a support ticket and get an intent + canned answer. This demo uses a small model trained for the 3 example tickets.")

MODEL_PATH = os.getenv("MODEL_PATH", "model/ticket_classifier.pkl")
if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run train.py first to create model/ticket_classifier.pkl")
    st.stop()

model = joblib.load(MODEL_PATH)

# canned replies (same as API)
CANNED = {
    "PasswordReset": "🔑 Password Reset: Use the 'Forgot Password' option on the login page. If you don't receive email, check spam or share employee ID.",
    "LoginIssue": "🚪 Login Issue: Try resetting your password. If issue persists, share screenshot/error and employee ID.",
    "LeaveBalance": "📅 Leave Balance: Log in to HR portal → My Profile → Leave Balance. If not visible, share employee ID.",
    "Unknown": "❓ I couldn't confidently classify this request. A human agent will review it."
}

with st.form("ticket_form"):
    ticket_text = st.text_input("Enter ticket text", "")
    submitted = st.form_submit_button("Classify")
    if submitted:
        if not ticket_text.strip():
            st.warning("Please enter a ticket text.")
        else:
            # simple rule-first check (fast)
            tl = ticket_text.lower()
            if "forgot" in tl and "password" in tl or "reset password" in tl:
                intent = "PasswordReset"
                confidence = 0.99
            elif ("can't log in" in tl) or ("can't login" in tl) or ("cannot log in" in tl) or ("password is incorrect" in tl) or ("unable to login" in tl):
                intent = "LoginIssue"
                confidence = 0.9
            else:
                probs = model.predict_proba([ticket_text])[0]
                idx = probs.argmax()
                intent = model.classes_[idx]
                confidence = float(probs[idx])
                if confidence < 0.6:
                    intent = "Unknown"

            st.info(f"**Intent:** {intent}  \n**Confidence:** {round(confidence,3)}")
            st.success(f"**Suggested reply:** {CANNED.get(intent)}")

# quick examples
st.markdown("---")
st.write("**Example tickets:**")
st.write("- I forgot my password, how to reset it?")
st.write("- I can't log in, as password is incorrect.")
st.write("- How to see leave balance?")
