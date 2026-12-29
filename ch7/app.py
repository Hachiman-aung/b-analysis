import os
import pickle
import joblib
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# -----------------------------------------------------------------------------
# 1. Page Configuration & Setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_page_title="AI Multi-Tool Dashboard",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Multi-Functional AI & Chatbot Dashboard")
st.write("An interactive showcase of **Intent Classification**, **Semantic Vector Matching**, and **SMS Spam Detection**.")

# -----------------------------------------------------------------------------
# 2. Cached Resource Loading (Prevents Reloading Heavy Models on Every Click)
# -----------------------------------------------------------------------------


@st.cache_resource
def load_chatbot_models():
    """Loads the Intent Classifier and Semantic Search Database."""
    intent_model = None
    semantic_db = None
    encoder = None

    if os.path.exists("intent_model.pkl"):
        with open("intent_model.pkl", "rb") as f:
            intent_model = pickle.load(f)

    if os.path.exists("semantic_db.pkl"):
        with open("semantic_db.pkl", "rb") as f:
            semantic_db = pickle.load(f)
        # Load embedding model defined in trained DB
        model_name = semantic_db.get("model_name", "all-MiniLM-L6-v2")
        encoder = SentenceTransformer(model_name)

    return intent_model, semantic_db, encoder


@st.cache_resource
def load_spam_models():
    """Loads the Spam Classification Model and Vectorizer."""
    spam_model = None
    spam_tfidf = None

    if os.path.exists("spam_model.pkl") and os.path.exists("tfidf_vectorizer.pkl"):
        spam_model = joblib.load("spam_model.pkl")
        spam_tfidf = joblib.load("tfidf_vectorizer.pkl")

    return spam_model, spam_tfidf


# Load models
intent_model, semantic_db, encoder = load_chatbot_models()
spam_model, spam_tfidf = load_spam_models()

# -----------------------------------------------------------------------------
# 3. Main Navigation UI (Tabs)
# -----------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "💬 Semantic Chatbot (Option 3)",
    "🎯 Intent Classifier (Option 2)",
    "📧 SMS Spam Detector"
])

# ================= ================= ================= ================= ======
# TAB 1: SEMANTIC VECTOR SEARCH CHATBOT
# ================= ================= ================= ================= ======
with tab1:
    st.header("💬 Semantic Search Chatbot")
    st.write("Uses **Sentence Embeddings** and **Cosine Similarity** to match user questions with the closest contextually relevant answer.")

    if not semantic_db or not encoder:
        st.error(
            "⚠️ `semantic_db.pkl` not found! Please run your `train.py` script first.")
    else:
        # Initialize chat history state
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display historical chat messages
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # User Input Box
        user_prompt = st.chat_input("Ask the chatbot anything...")

        if user_prompt:
            # Display user prompt in UI
            st.session_state.messages.append(
                {"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            # Compute semantic matching
            user_vector = encoder.encode([user_prompt])
            similarities = cosine_similarity(
                user_vector, semantic_db["embeddings"])[0]

            best_idx = np.argmax(similarities)
            best_score = float(similarities[best_idx])
            best_response = semantic_db["answers"][best_idx]
            matched_q = semantic_db["questions"][best_idx]
            category = semantic_db["categories"][best_idx]

            # Threshold for fallback answer
            if best_score < 0.30:
                bot_reply = "I'm not sure I understand that topic yet. Could you try rephrasing?"
            else:
                bot_reply = best_response

            # Display response and confidence metrics
            with st.chat_message("assistant"):
                st.markdown(bot_reply)
                st.caption(
                    f"🎯 **Matched Question:** '{matched_q}' | "
                    f"📂 **Category:** `{category}` | "
                    f"📊 **Similarity Score:** `{best_score:.2%}`"
                )

            # Save assistant response to state
            st.session_state.messages.append(
                {"role": "assistant", "content": bot_reply})


# ================= ================= ================= ================= ======
# TAB 2: INTENT & TOPIC CLASSIFIER
# ================= ================= ================= ================= ======
with tab2:
    st.header("🎯 Topic & Intent Classifier")
    st.write("Predicts which domain category an incoming question belongs to using **TF-IDF + Machine Learning**.")

    if not intent_model:
        st.error(
            "⚠️ `intent_model.pkl` not found! Please run your `train.py` script first.")
    else:
        intent_input = st.text_input(
            "Enter a query to classify its topic domain:", "Tell me a joke about computers")

        if st.button("Predict Category"):
            if intent_input.strip() == "":
                st.warning("Please enter some text first!")
            else:
                prediction = intent_model.predict([intent_input])[0]
                probabilities = intent_model.predict_proba([intent_input])[0]
                classes = intent_model.classes_

                st.success(
                    f"Predicted Domain Category: **{prediction.upper()}**")

                st.subheader("Top Category Probabilities")
                # Top 5 highest probability classes
                top_indices = np.argsort(probabilities)[::-1][:5]
                for idx in top_indices:
                    cat_name = classes[idx]
                    prob = probabilities[idx]
                    st.write(f"**{cat_name}**: {prob:.1%}")
                    st.progress(float(prob))


# ================= ================= ================= ================= ======
# TAB 3: SMS SPAM DETECTOR
# ================= ================= ================= ================= ======
with tab3:
    st.header("📧 SMS Spam Detection")
    st.write("Classifies incoming SMS content as **Spam** or **Legitimate (Ham)**.")

    if not spam_model or not spam_tfidf:
        st.warning(
            "⚠️ Spam detection models (`spam_model.pkl` / `tfidf_vectorizer.pkl`) were not detected in the current folder.")
    else:
        spam_text = st.text_area(
            "Message content:", height=120, key="spam_input")

        if st.button("Check if Spam"):
            if spam_text.strip() == "":
                st.warning("Please enter a message first!")
            else:
                input_vec = spam_tfidf.transform([spam_text])
                prediction = spam_model.predict(input_vec)

                if prediction[0] == 1:
                    st.error("🚨 Result: This message is SPAM!")
                else:
                    st.success("✅ Result: This message is LEGITIMATE (Ham).")

# -----------------------------------------------------------------------------
# 4. Footer Information
# -----------------------------------------------------------------------------
st.markdown("---")
st.caption("Built with Streamlit • Scikit-Learn • SentenceTransformers • Joblib")
