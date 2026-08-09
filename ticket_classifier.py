import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, classification_report
import joblib


# -------------------------------
# Load Dataset
# -------------------------------

data = pd.read_csv("support_tickets_large.csv")

print(data.head())


X = data["ticket"]
y = data["category"]


# -------------------------------
# Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -------------------------------
# NLP Pipeline
# -------------------------------

model = Pipeline([
    
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1,2),
        max_features=5000
    )),
    
    ("classifier", LogisticRegression(class_weight="balanced"))
])


# -------------------------------
# Training
# -------------------------------

model.fit(
    X_train,
    y_train
)


# -------------------------------
# Evaluation
# -------------------------------

predictions = model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    predictions
)


print("\nModel Accuracy:")
print(round(accuracy*100,2), "%")


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)


# -------------------------------
# Live Ticket Routing
# -------------------------------

def classify_ticket(ticket):

    prediction = model.predict([ticket])[0]

    probability = model.predict_proba([ticket]).max()

    print("\nIncoming Ticket:")
    print(ticket)

    print("\nRouting Department:")
    print(prediction)

    print(
        "Confidence:",
        round(probability*100,2),
        "%"
    )


# -------------------------------
# Test Live Tickets
# -------------------------------


while True:

    user_ticket = input(
        "\nEnter support ticket (type exit to stop): "
    )


    if user_ticket.lower()=="exit":
        break


    classify_ticket(user_ticket)
    
    

joblib.dump(model, "ticket_model.pkl")

print("Model saved successfully!")