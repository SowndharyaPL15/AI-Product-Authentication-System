import cv2
import numpy as np
import torch

def preprocess_image(image_path, img_size=128):
    """
    Process an image using OpenCV and prepare it for the PyTorch model.
    
    1. Read image (BGR)
    2. Apply basic noise reduction (Gaussian Blur)
    3. Resize to target dimensions
    4. Convert BGR to RGB
    5. Normalize pixel values [0, 1]
    6. Convert to PyTorch Tensor (C, H, W)
    """
    # 1. Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Image not found or invalid format at: {image_path}")
        
    # 2. Noise Reduction (Simple Gaussian Blur)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    # 3. Resize
    img = cv2.resize(img, (img_size, img_size))
    
    # 4. BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 5. Normalize
    img = img.astype(np.float32) / 255.0
    
    # 6. Tensor conversion (H, W, C) -> (C, H, W)
    img = np.transpose(img, (2, 0, 1))
    img_tensor = torch.tensor(img).unsqueeze(0) # Add batch dimension (1, C, H, W)
    
    return img_tensor
