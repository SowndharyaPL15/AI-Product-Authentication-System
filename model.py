import torch
import torch.nn as nn

class AIAuthenticationModel(nn.Module):
    """
    A Convolutional Neural Network (CNN) for binary classification 
    of "Authentic" vs "Fake" products.
    """
    def __init__(self, input_size=128):
        super(AIAuthenticationModel, self).__init__()
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # Layer 1: Conv -> ReLU -> Pool
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 128 -> 64
            
            # Layer 2: Conv -> ReLU -> Pool
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # 64 -> 32
            
            # Layer 3: Conv -> ReLU -> Pool
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 32 -> 16
        )
        
        # Calculate the size of the flattened features
        # For 128x128 input, after 3 pools of stride 2, it is 128/8 = 16
        self.flatten_size = 64 * (input_size // 8) * (input_size // 8)
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid() # Output probability (0 to 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1) # Flatten
        x = self.classifier(x)
        return x
