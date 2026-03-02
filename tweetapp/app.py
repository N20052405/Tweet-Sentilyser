
import streamlit as st
import pickle
import time
import numpy as np

# 1. Load the saved assets
# Ensure these files are in your GitHub repository
try:
    model = pickle.load(open('sentiment_model.pkl', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
except FileNotFoundError:
    st.error("Model files not found! Please upload sentiment_model.pkl and vectorizer.pkl.")

# 2. Page Configuration & Custom Style
st.set_page_config(page_title="Tweet Sentiment Pro", page_icon="🐦", layout="centered")

st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        border-radius: 25px;
        height: 3.5em;
        background-color: #1DA1F2;
        color: white;
        font-weight: bold;
        border: none;
    }
    .stTextArea>div>div>textarea {
        border-radius: 15px;
        border: 1px solid #1DA1F2;
    }
    .history-item {
        padding: 10px;
        border-radius: 10px;
        margin-bottom: 5px;
        background-color: #f8f9fa;
        border-left: 5px solid #1DA1F2;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Initialize History in Session State
if 'history' not in st.session_state:
    st.session_state.history = []

# 4. Header Section
col1, col2 = st.columns([1, 6])
with col1:
    st.image("https://upload.wikimedia.org/wikipedia/commons/6/6f/Logo_of_Twitter.svg", width=60)
with col2:
    st.title("Tweet Sentiment Pro")
    st.caption("Powered by Machine Learning & Streamlit")

st.write("---")
tweet_input = st.text_area("What's on your mind?", placeholder="Enter a tweet to analyze...", height=120)

# 5. Prediction Logic
if st.button("Analyze Vibe 🔍"):
    if tweet_input.strip() != "":
        with st.spinner('✨ Decoding the sentiment...'):
            time.sleep(0.8) # Smooth UX transition
            
            # Transform and Predict
            transformed_input = vectorizer.transform([tweet_input])
            prediction = model.predict(transformed_input)[0]
            
            # Confidence Score
            proba = model.predict_proba(transformed_input)
            confidence = np.max(proba) * 100
            
            label = "Positive" if prediction == 1 else "Negative"
            emoji = "😊" if prediction == 1 else "😡"
            color = "green" if prediction == 1 else "red"

            # Add to History
            st.session_state.history.insert(0, {
                "text": tweet_input[:50] + "...", 
                "label": label, 
                "score": f"{confidence:.1f}%"
            })

        # 6. Display Results
        st.write("### Analysis Result")
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            if prediction == 1:
                st.balloons()
                st.success(f"**{label}** {emoji}")
            else:
                st.snow()
                st.error(f"**{label}** {emoji}")
        
        with res_col2:
            st.metric(label="AI Confidence", value=f"{confidence:.2f}%")
            
        st.markdown(f"**Detailed Breakdown:** The model is highly confident this is a :{color}[{label}] tweet.")
            
    else:
        st.warning("⚠️ Please type something first!")

# 7. Sidebar History Feature
st.sidebar.title("🕒 Scan History")
if st.session_state.history:
    for item in st.session_state.history[:5]: # Show last 5
        st.sidebar.markdown(f"""
        <div class="history-item">
            <strong>{item['label']}</strong> ({item['score']})<br>
            <small>{item['text']}</small>
        </div>
        """, unsafe_allow_html=True)
    if st.sidebar.button("Clear History"):
        st.session_state.history = []
        st.rerun()
else:
    st.sidebar.write("No scans yet. Start typing!")

st.sidebar.write("---")
st.sidebar.caption("v2.0 | Built with Python")