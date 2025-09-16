# train.py
import os
import csv
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Create model folder
os.makedirs("model", exist_ok=True)

# Small starter dataset (expand later)
dataset = [
    ("I forgot my password, how to reset it?", "PasswordReset"),
    ("How to reset my password?", "PasswordReset"),
    ("I can't remember my password", "PasswordReset"),
    ("Reset password link not working", "PasswordReset"),
    ("I can't log in, as password is incorrect.", "LoginIssue"),
    ("Unable to login to my account", "LoginIssue"),
    ("My credentials are rejected", "LoginIssue"),
    ("Password rejected, cannot log in", "LoginIssue"),
    ("How to see leave balance?", "LeaveBalance"),
    ("Where can I check my leave balance", "LeaveBalance"),
    ("How do I view my leave balance in portal?", "LeaveBalance"),
    ("Show my leave balance", "LeaveBalance"),
    # small extra examples to add some variety
    ("Forgot credentials, need help logging in", "LoginIssue"),
    ("I didn't get a password reset email", "PasswordReset"),
    ("Where is the leave balance page?", "LeaveBalance")
]

# Optional: save CSV copy for reference
csv_path = "model/sample_tickets.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["ticket_text", "label"])
    for text, label in dataset:
        writer.writerow([text, label])

# Separate texts and labels
texts = [t for t, l in dataset]
labels = [l for t, l in dataset]

# Build pipeline: TF-IDF + Logistic Regression
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=1)),
    ("clf", LogisticRegression(max_iter=1000))
])

# Train
pipeline.fit(texts, labels)

# Save model
model_path = "model/ticket_classifier.pkl"
joblib.dump(pipeline, model_path)
print(f"Model trained and saved to: {model_path}")
print(f"Sample CSV saved to: {csv_path}")
