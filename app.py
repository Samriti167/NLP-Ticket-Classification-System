import streamlit as st
import joblib


# Load trained model
model = joblib.load("ticket_model.pkl")


st.set_page_config(
    page_title="AI Ticket Categorizer",
    page_icon="📩"
)


st.title("📩 AI Support Ticket Categorizer")

st.write(
    "Automatically route incoming support tickets "
    "to the correct department."
)


ticket = st.text_area(
    "Enter Support Ticket",
    placeholder="Example: invoice not received"
)


if st.button("Predict Department"):

    if ticket.strip():

        prediction = model.predict([ticket])[0]

        confidence = model.predict_proba([ticket]).max()


        st.subheader("Routing Result")


        st.success(f"Department: {prediction}")

        if confidence < 0.50:
            st.warning("⚠ Low confidence. Recommended for human verification.")


        st.info(
            f"Confidence: {round(confidence*100,2)}%"
        )


        st.divider()


        st.write("Ticket:")
        st.write(ticket)


    else:

        st.warning(
            "Please enter a ticket message"
        )


st.sidebar.title("Departments")

st.sidebar.write(
"""
💳 BILLING

🛠 TECHNICAL

👥 HR

📌 GENERAL
"""
)

def get_priority(ticket):

    urgent_words = [
        "urgent",
        "down",
        "not working",
        "failed",
        "crash",
        "error"
    ]

    for word in urgent_words:
        if word in ticket.lower():
            return "HIGH"

    return "NORMAL"

priority = get_priority(ticket)

st.info(
    f"Priority: {priority}"
)