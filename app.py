import streamlit as st
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
import numpy as np
import pandas as pd

nltk.download("stopwords")

# Load the saved models
@st.cache_resource
def load_models():
    model = pickle.load(open('models/best_emotion_model.pkl', 'rb'))
    tfidf = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))
    emotion_labels = pickle.load(open('models/emotion_labels.pkl', 'rb'))
    
    return model, tfidf, emotion_labels

# Text preprocessing function
def clean_text(text):
    stop_words = set(stopwords.words("english"))
    punct = string.punctuation
    
    text = text.lower()
    text = re.sub(f"[{re.escape(punct)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = " ".join([w for w in text.split() if w not in stop_words])
    return text

# Load models
try:
    model, tfidf, emotion_labels = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    error_message = str(e)

# Streamlit App UI
st.set_page_config(
    page_title="Emotion Classification",
    page_icon="😊",
    layout="centered"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stTextInput > div > div > input {
        font-size: 16px;
    }
    .emotion-tag {
        display: inline-block;
        padding: 8px 16px;
        margin: 5px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 20px;
        font-weight: 600;
        font-size: 16px;
    }
    .confidence-bar {
        background: #e0e0e0;
        border-radius: 10px;
        height: 20px;
        margin: 5px 0;
        overflow: hidden;
    }
    .confidence-fill {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        height: 100%;
        border-radius: 10px;
        transition: width 0.3s ease;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.title("😊 Multi-Label Emotion Classification")
st.markdown("### Predict emotions from text using NLP")
st.markdown("---")

if not models_loaded:
    st.error(f"⚠️ Error loading models: {error_message}")
    st.info("Please make sure these files are in the same directory as app.py:")
    st.code("""
    - best_emotion_model.pkl
    - tfidf_vectorizer.pkl
    - emotion_labels.pkl
    """)
else:
    # Show available emotions
    with st.expander(f"📋 Available Emotion Categories ({len(emotion_labels)} emotions)"):
        emotions_list = ", ".join(emotion_labels)
        st.write(emotions_list)
    
    st.markdown("---")
    
    # Input methods
    input_method = st.radio("Choose input method:", ["Type Text", "Example Texts"])
    
    if input_method == "Type Text":
        user_input = st.text_area(
            "Enter text to analyze:",
            height=150,
            placeholder="Type or paste your text here..."
        )
    else:
        example_texts = {
            "Happy & Excited": "I just got promoted at work! This is the best day ever! I'm so grateful and proud!",
            "Sad & Disappointed": "I miss my old friends and feel lonely. Nothing went as planned today.",
            "Angry & Annoyed": "This is so frustrating! Nothing is working right and people keep ignoring me!",
            "Mixed Emotions": "I'm excited about the new opportunity but also nervous and confused about the changes.",
            "Grateful & Loving": "Thank you so much for everything! I really appreciate and love you all!",
            "Fearful & Anxious": "I'm really worried about the exam tomorrow. What if I fail?",
        }
        
        selected_example = st.selectbox("Select an example:", list(example_texts.keys()))
        user_input = st.text_area(
            "Example text:",
            value=example_texts[selected_example],
            height=100
        )
    
    # Predict button
    if st.button("🔍 Analyze Emotions", type="primary"):
        if user_input.strip() == "":
            st.warning("⚠️ Please enter some text to analyze!")
        else:
            with st.spinner("Analyzing emotions..."):
                # Preprocess
                cleaned = clean_text(user_input)
                
                # Vectorize
                vectorized = tfidf.transform([cleaned])
                
                # Predict
                prediction = model.predict(vectorized)[0]
                
                # Get predicted emotions (where prediction = 1)
                predicted_indices = np.where(prediction == 1)[0]
                predicted_emotions = [emotion_labels[i] for i in predicted_indices]

                
                # Display results
                st.markdown("---")
                st.subheader("📊 Prediction Results")
                
                if len(predicted_emotions) > 0:
                    st.success(f"✅ Detected {len(predicted_emotions)} Emotion(s):")
                    
                    # Display emotions as tags
                    emotions_html = ""
                    for emotion in predicted_emotions:
                        emotions_html += f'<span class="emotion-tag">{emotion}</span>'
                    
                    st.markdown(emotions_html, unsafe_allow_html=True)
                    
                    # Show all predictions in a table
                    with st.expander("📈 View All Emotion Predictions"):
                        results_data = []
                        for i, label in enumerate(emotion_labels):
                            status = "✅ Detected" if prediction[i] == 1 else "❌ Not Detected"
                            results_data.append({
                                "Emotion": label,
                                "Status": status,
                                "Prediction": int(prediction[i])
                            })
                        
                        results_df = pd.DataFrame(results_data)
                        st.dataframe(results_df, use_container_width=True)
                    
                    # Show cleaned text
                    with st.expander("🔧 Preprocessed Text"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Original Text:**")
                            st.info(user_input)
                        with col2:
                            st.write("**Cleaned Text:**")
                            st.info(cleaned)
                else:
                    st.info("ℹ️ No emotions detected. Try different text.")

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This app uses machine learning to detect multiple emotions in text.
    
    **Features:**
    - 28 emotion categories
    - TF-IDF text vectorization
    - Multi-label classification
    - Real-time predictions
    
    **Project Info:**
    - Course: NLP
    - Dataset: GoEmotions
    - Models: 10 ML algorithms tested
    """)
    
    st.markdown("---")
    st.write("**Built with:**")
    st.write("🐍 Python • 🤖 Scikit-learn • 🎈 Streamlit")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: white;'>
        <p>Built with Streamlit | NLP Course Project</p>
        <p>Multi-Label Emotion Classification using TF-IDF & Machine Learning</p>
    </div>
""", unsafe_allow_html=True)