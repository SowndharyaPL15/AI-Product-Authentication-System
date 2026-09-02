# AI Product Authentication System (Real vs Fake)

This is a deep learning-based project designed to classify products as **Authentic** or **Fake** using image analysis. It utilizes **PyTorch** for the neural network, **OpenCV** for image preprocessing, and **Flask** for the web dashboard.

##Website URL
https://ai-product-authentication-system.onrender.com


## 🚀 Features
- **Modern UI**: Premium dark-mode dashboard with Glassmorphism.
- **Deep Learning**: Simple CNN architecture built using PyTorch.
- **OpenCV Integration**: Robust image preprocessing (noise reduction, normalization).
- **Fast Inference**: Real-time classification with confidence scores.
- **Modular Code**: Separate files for model architecture, utilities, training, and inference.

## 🛠️ Tech Stack
- **Backend**: Python, Flask
- **Machine Learning**: PyTorch, Torchvision
- **Computer Vision**: OpenCV, NumPy
- **Frontend**: HTML5, CSS3 (Vanilla), JavaScript

## 📁 Project Structure
```text
project/
│── app.py           # Flask Web Interface
│── train.py         # Model Training Script
│── model.py         # CNN Architecture
│── utils.py         # Image Preprocessing (OpenCV)
│── requirements.txt # Dependencies
│── model/
│   └── model.pth    # Trained Model Weights
│── templates/
│   └── index.html   # Frontend Layout
│── static/
│   └── uploads/     # Directory for uploaded images
```

## ⚙️ Setup & Installation

### 1. Install Dependencies
Ensure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Train the Model
To generate the model weights (`model.pth`), run the training script:
```bash
python train.py
```

### 3. Generate Test Samples (Optional but Recommended)
Since this is a simulation, you can generate two test images to see how the model distinguishes them:
```bash
python generate_samples.py
```
This will create `authentic_sample.jpg` and `fake_sample.jpg` in your folder.

### 4. Run the Application
Start the Flask server:
```bash
python app.py
```
Open your browser and visit: `http://127.0.0.1:5000`

## 📊 Sample Output
- **Label**: Authentic Product / Fake Product
- **Confidence**: 98.4%
- **Preprocessing**: OpenCV Gaussian Blur + Resizing

---
*Note: This project uses synthetic data patterns to simulate the classification of "Real" and "Fake" products for educational purposes.*
