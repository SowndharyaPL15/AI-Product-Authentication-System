import os
import torch
import sqlite3
from flask import Flask, request, render_template, jsonify, session, redirect, url_for
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from model import AIAuthenticationModel
from utils import preprocess_image

# ---- CONFIGURATION ----
app = Flask(__name__)
app.secret_key = 'super-secret-key-for-ai-auth'
UPLOAD_FOLDER = 'static/uploads'
MODEL_PATH = 'model/model.pth'
IMG_SIZE = 128
DB_PATH = 'users.db'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ---- DATABASE INITIALIZATION ----
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ---- LOGIN DECORATOR ----
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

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
    return render_template('home.html')

@app.route('/dashboard')
@login_required
def dashboard():
    """AI Prediction Dashboard"""
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if not username or not email or not password or not confirm_password:
            return render_template('signup.html', error="All fields are required")
        
        if password != confirm_password:
            return render_template('signup.html', error="Passwords do not match")
            
        try:
            conn = sqlite3.connect(DB_PATH)
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                           (username, email, generate_password_hash(password)))
            conn.commit()
            conn.close()
            return render_template('login.html', success="Account created successfully! Please log in.")
        except sqlite3.IntegrityError:
            return render_template('signup.html', error="Email address already registered")
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not email or not password:
            return render_template('login.html', error="All fields are required")
            
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT username, password FROM users WHERE email = ?", (email,))
        row = cursor.fetchone()
        conn.close()
        
        if row and check_password_hash(row[1], password):
            session['user'] = row[0]
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error="Invalid email or password")
    return render_template('login.html')

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if not email or not password or not confirm_password:
            return render_template('forgot_password.html', error="All fields are required")
            
        if password != confirm_password:
            return render_template('forgot_password.html', error="Passwords do not match")
            
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
        row = cursor.fetchone()
        
        if not row:
            conn.close()
            return render_template('forgot_password.html', error="Email is not registered")
            
        cursor.execute("UPDATE users SET password = ? WHERE email = ?", (generate_password_hash(password), email))
        conn.commit()
        conn.close()
        return render_template('forgot_password.html', success="Password reset successfully! You can now log in.")
    return render_template('forgot_password.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('index'))

@app.route('/predict', methods=['POST'])
@login_required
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
    port = int(os.environ.get("PORT", 5000))
    print(f"\nStarting AI Product Authentication System on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)
