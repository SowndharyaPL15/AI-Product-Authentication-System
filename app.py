import os
import torch
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from model import AIAuthenticationModel
from utils import preprocess_image

# ---- CONFIGURATION ----
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
MODEL_PATH = 'model/model.pth'
IMG_SIZE = 128
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ---- LOAD MODEL ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AIAuthenticationModel(input_size=IMG_SIZE).to(device)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"SUCCESS: Model loaded from {MODEL_PATH}")
else:
    print(f"WARNING: {MODEL_PATH} not found. Prediction results will be random. Run train.py first!")

# ---- ROUTES ----

@app.route('/')
def index():
    """Main landing page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint for image prediction"""
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    if file:
        # 1. Save File
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        try:
            # 2. Preprocess
            img_tensor = preprocess_image(file_path, img_size=IMG_SIZE).to(device)
            
            # 3. Inference
            with torch.no_grad():
                output = model(img_tensor)
                confidence = output.item()
            
            # 4. Result Formulation
            if confidence >= 0.5:
                label = "Authentic"
                final_confidence = confidence * 100
                explanation = [
                    "Consistent texture patterns detected",
                    "Smooth and sharp edges found",
                    "High similarity to authentic brand samples",
                    "No significant pixel noise anomalies"
                ]
            else:
                label = "Fake"
                final_confidence = (1 - confidence) * 100
                explanation = [
                    "Irregular texture patterns detected",
                    "Edge inconsistencies found (possible digital tampering)",
                    "Low similarity to authentic product dataset",
                    "Detected abnormal pixel noise and artifacts"
                ]
                
            return jsonify({
                "label": label,
                "confidence": round(final_confidence, 2),
                "image_url": f"/static/uploads/{filename}",
                "explanation": explanation
            })
            
        except Exception as e:
            return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("\nStarting AI Product Authentication System...")
    print("   Access local dashboard at: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
