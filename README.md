# AI Support Ticket Categorizer

An NLP-based AI system that automatically classifies incoming support tickets into different departments — Billing, Technical, HR, and General.

## Project Overview

This project simulates an internal helpdesk ticket routing system where incoming customer queries are analyzed and automatically assigned to the correct department using Machine Learning.

## Features

- Text preprocessing using TF-IDF Vectorization
- Multi-class ticket classification
- Logistic Regression based NLP model
- Accuracy evaluation with classification report
- Confidence score prediction
- Low-confidence ticket flagging for human review
- Priority tagging for urgent issues
- Streamlit-based live prediction interface

## Tech Stack

- Python
- Scikit-learn
- Pandas
- TF-IDF
- Logistic Regression
- Streamlit

## Categories

The model classifies tickets into:

- 💳 Billing
- 🛠 Technical
- 👥 HR
- 📌 General

## Approach

1. Load and clean the ticket dataset
2. Convert text data into numerical features using TF-IDF
3. Train a Logistic Regression classifier
4. Evaluate model performance
5. Use the trained model for real-time ticket classification

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/NLP-Ticket-Classification-System.git
```

### 2. Navigate to Project Directory   

```bash
cd AI-Support-Ticket-Categorizer
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit Application

```bash
streamlit run app.py
```
