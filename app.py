import pandas as pd
import streamlit as st
import pickle
import re
import matplotlib.pyplot as plt
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
df=pd.read_csv("customer_support_tickets.csv")
# Load stopwords
stop_words = set(stopwords.words('english'))

# Load models
model_cat = pickle.load(open('model_category.pkl', 'rb'))
model_pri = pickle.load(open('model_priority.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# 🎨 Page Config
st.set_page_config(page_title="Smart Ticket Classifier", layout="wide")

# 🎨 Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: white;
    }
    .stTextArea textarea {
        border-radius: 10px;
        border: 1px solid #00adb5;
    }
    .stButton>button {
        background-color: #00adb5;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)

# 🏷️ Title
st.title("🎫 Smart Support Ticket Classifier")
st.write("AI-powered system to classify and prioritize support tickets")

# 📌 Sidebar
st.sidebar.title("📊 Dashboard")
st.sidebar.write("Real-time prediction + analytics")

# Input
user_input = st.text_area("✍️ Enter Support Ticket")

# Sample button
if st.button("📌 Use Sample"):
    user_input = "My payment failed and money was deducted urgently"

# Prediction
if st.button("🚀 Predict"):
    if user_input.strip() == "":
        st.warning("Please enter text")
    else:
        clean = clean_text(user_input)
        vec = vectorizer.transform([clean])

        category = model_cat.predict(vec)[0]
        priority = model_pri.predict(vec)[0]

        # Results UI
        col1, col2 = st.columns(2)

        with col1:
            st.success("📂 Category")
            st.markdown(f"### {category}")

        with col2:
            st.error("⚡ Priority")
            st.markdown(f"### {priority}")

        # 📊 Confidence Graph
        st.subheader("📊 Prediction Confidence")

        try:
            probs = model_cat.predict_proba(vec)[0]
            labels = model_cat.classes_

            fig, ax = plt.subplots()
            ax.barh(labels, probs)
            ax.set_xlabel("Confidence")
            ax.set_ylabel("Category")

            st.pyplot(fig)

        except:
            st.info("Model does not support probability output")

# 📊 Static Analytics (Demo)
st.subheader("📈 Sample Ticket Distribution")

data = pd.DataFrame({
    "Category": ["Billing", "Technical", "Account", "General"],
    "Count": [50, 70, 40, 30]
})

fig2, ax2 = plt.subplots()
ax2.bar(data["Category"], data["Count"])
ax2.set_ylabel("Tickets")
ax2.set_title("Ticket Distribution")

fig, ax = plt.subplots()
ax.bar(data["Category"], data["Count"])
ax.set_ylabel("Tickets")
ax.set_title("Ticket Distribution")

st.pyplot(fig)  
fig, ax = plt.subplots()
df['Ticket Priority'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax)

st.pyplot(fig) 
