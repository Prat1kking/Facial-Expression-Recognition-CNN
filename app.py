import os
import base64
import numpy as np
import cv2
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from deepface import DeepFace

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

app = Flask(__name__)
CORS(app)

HAAR_CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
HAAR_CASCADE_FILE = "haarcascade_frontalface_default.xml"

def ensure_haar_cascade():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cascade_path = os.path.join(base_dir, HAAR_CASCADE_FILE)
    
    if not os.path.exists(cascade_path):
        try:
            print(f"Downloading Haar Cascade from {HAAR_CASCADE_URL}...")
            response = requests.get(HAAR_CASCADE_URL, timeout=30)
            response.raise_for_status()
            with open(cascade_path, 'wb') as f:
                f.write(response.content)
            print("Haar Cascade downloaded successfully.")
        except Exception as e:
            print(f"Failed to download Haar Cascade: {e}")
            raise
    
    return cascade_path

cascade_path = ensure_haar_cascade()
face_cascade = cv2.CascadeClassifier(cascade_path)

@app.route('/predict_emotion', methods=['POST'])
def predict_emotion():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        image_data = data['image']
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': 'Failed to decode image'}), 400
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        if len(faces) == 0:
            return jsonify({'faces_detected': 0, 'faces': []}), 200
        
        faces_with_area = [(x, y, w, h, w * h) for x, y, w, h in faces]
        faces_with_area.sort(key=lambda f: f[4], reverse=True)
        x, y, w, h, _ = faces_with_area[0]
        
        height, width = img.shape[:2]
        pad_x = int(0.15 * w)
        pad_y = int(0.15 * h)
        
        x_start = max(0, x - pad_x)
        y_start = max(0, y - pad_y)
        x_end = min(width, x + w + pad_x)
        y_end = min(height, y + h + pad_y)
        
        padded_face = img[y_start:y_end, x_start:x_end]
        
        if padded_face.size == 0:
            return jsonify({'faces_detected': 0, 'faces': []}), 200
        
        try:
            result = DeepFace.analyze(
                img_path=padded_face,
                actions=['emotion'],
                enforce_detection=False,
                detector_backend='skip'
            )
            
            if isinstance(result, list):
                result = result[0]
            
            dominant_emotion = result.get('dominant_emotion', 'unknown')
            confidence = result.get('emotion', {}).get(dominant_emotion, 0.0)
            probabilities = result.get('emotion', {})
            
            return jsonify({
                'faces_detected': 1,
                'faces': [{
                    'box': [int(x), int(y), int(w), int(h)],
                    'dominant_emotion': dominant_emotion,
                    'confidence': float(confidence),
                    'probabilities': {k: float(v) for k, v in probabilities.items()}
                }]
            }), 200
            
        except Exception as e:
            print(f"DeepFace analysis error: {type(e).__name__}: {str(e)}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': 'Emotion analysis failed'}), 500

    except Exception as e:
        print(f"Server error: {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
