import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import cv2
from model import AIAuthenticationModel

# ---- CONFIGURATION ----
IMG_SIZE = 128
MODEL_PATH = "model/model.pth"
EPOCHS = 15
BATCH_SIZE = 16
LEARNING_RATE = 0.001

def create_synthetic_image(is_authentic=True):
    """
    Creates a more realistic synthetic image.
    Authentic: Sharp edges, structured colors, gradients.
    Fake: Blurred, noisy, or color-shifted versions.
    """
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    
    # 1. Base Gradient/Color
    color = np.random.randint(50, 200, (3,))
    img[:, :] = color
    
    # 2. Add some "Product" structure (e.g., a central rectangle)
    rect_color = (color + 50) % 255
    cv2.rectangle(img, (20, 20), (108, 108), tuple(map(int, rect_color)), -1)
    
    # 3. Add Some Lines/Features
    line_color = (color + 100) % 255
    cv2.line(img, (0, 0), (128, 128), tuple(map(int, line_color)), 2)
    
    if is_authentic:
        # Authentic traits: Sharp, maybe subtle noise
        noise = np.random.normal(0, 5, (IMG_SIZE, IMG_SIZE, 3))
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
    else:
        # Fake traits: Heavy blur, high noise, or color distortion
        img = cv2.GaussianBlur(img, (9, 9), 0)
        noise = np.random.normal(0, 30, (IMG_SIZE, IMG_SIZE, 3))
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        
    # Convert to Float tensor [0, 1]
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1)) # HWC -> CHW
    return img

def generate_synthetic_data(num_samples=400):
    print(f"Generating {num_samples} improved synthetic samples...")
    images = []
    labels = []
    
    for i in range(num_samples):
        is_auth = i < num_samples // 2
        img = create_synthetic_image(is_authentic=is_auth)
        images.append(img)
        labels.append(1 if is_auth else 0)
        
    X = torch.tensor(np.array(images))
    y = torch.tensor(np.array(labels)).float().unsqueeze(1)
    return X, y

def train():
    os.makedirs("model", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    X, y = generate_synthetic_data(600)
    
    split = int(0.8 * len(X))
    train_ds = TensorDataset(X[:split], y[:split])
    val_ds = TensorDataset(X[split:], y[split:])
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    
    model = AIAuthenticationModel(input_size=IMG_SIZE).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print("\nStarting training (Improved Data)...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {accuracy:.1f}%")
        
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nTraining complete. Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()
