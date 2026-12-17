import streamlit as st
import requests
import base64
import cv2
import numpy as np
import plotly.express as px
from PIL import Image

st.set_page_config(layout="wide", page_title="EmotionLens AI")

st.title("🎭 EmotionLens AI - Real-Time Analysis")

st.sidebar.header("Configuration")
backend_url = st.sidebar.text_input("Backend URL", value="http://127.0.0.1:5000")
input_mode = st.sidebar.radio("Select Input Source:", ["📸 Live Web Camera", "📁 Upload Image File"])

def image_to_base64(image):
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')

def process_uploaded_file(uploaded_file):
    image_bytes = uploaded_file.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

col1, col2 = st.columns(2)

input_image = None

if input_mode == "📸 Live Web Camera":
    with col1:
        st.subheader("Camera Input")
        input_image = st.camera_input("Capture your face")
elif input_mode == "📁 Upload Image File":
    with col1:
        st.subheader("File Upload")
        input_image = st.file_uploader("Upload an image (JPG, PNG, JPEG)", type=['jpg', 'jpeg', 'png'])

if input_image is not None:
    try:
        if input_mode == "📸 Live Web Camera":
            image = Image.open(input_image)
            image_np = np.array(image)
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_np = process_uploaded_file(input_image)
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        image_base64 = image_to_base64(image_bgr)
        
        try:
            response = requests.post(
                f"{backend_url.rstrip('/')}/predict_emotion",
                json={'image': f'data:image/jpeg;base64,{image_base64}'},
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                
                if result['faces_detected'] == 0:
                    st.warning("No face detected in the image. Please try again with a clearer photo.")
                else:
                    face_data = result['faces'][0]
                    box = face_data['box']
                    dominant_emotion = face_data['dominant_emotion']
                    confidence = face_data['confidence']
                    probabilities = face_data['probabilities']
                    
                    processed_image = image_np.copy()
                    x, y, w, h = box
                    cv2.rectangle(processed_image, (x, y), (x + w, y + h), (0, 255, 0), 3)
                    cv2.putText(
                        processed_image,
                        dominant_emotion.upper(),
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        2
                    )
                    
                    with col1:
                        st.subheader("Detected Face")
                        st.image(processed_image, use_column_width=True)
                    
                    with col2:
                        st.subheader("Emotion Analysis")
                        st.metric("Dominant Emotion", dominant_emotion.title(), f"{confidence:.2%}")
                        
                        st.subheader("Emotion Probabilities")
                        emotions = list(probabilities.keys())
                        values = list(probabilities.values())
                        
                        fig = px.bar(
                            x=emotions,
                            y=values,
                            labels={'x': 'Emotion', 'y': 'Probability'},
                            title='Emotion Distribution',
                            color=values,
                            color_continuous_scale='Viridis'
                        )
                        fig.update_layout(showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)
            else:
                st.error(f"Server error: {response.status_code}")
                
        except requests.exceptions.RequestException as e:
            st.error(f"Cannot connect to backend server. Please ensure the Flask API is running at {backend_url}")
            st.error(f"Error details: {str(e)}")
            
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
else:
    st.info("Please capture an image using the camera or upload an image file to analyze emotions.")
