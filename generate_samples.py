import cv2
import numpy as np
import os

def generate_test_samples():
    """Generates sample 'Authentic' and 'Fake' images for the user to test."""
    print("Generating sample test images...")
    
    # Authentic Sample
    auth_img = np.zeros((300, 300, 3), dtype=np.uint8)
    auth_img[:] = (100, 150, 200) # Nice blue base
    cv2.rectangle(auth_img, (50, 50), (250, 250), (255, 255, 255), 5)
    cv2.putText(auth_img, "AUTHENTIC", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    # Add subtle detail
    cv2.circle(auth_img, (150, 260), 20, (0, 255, 0), -1)
    
    # Fake Sample (Blurred and Noisy version of the above)
    fake_img = auth_img.copy()
    fake_img = cv2.GaussianBlur(fake_img, (15, 15), 0)
    noise = np.random.normal(0, 40, fake_img.shape).astype(np.int16)
    fake_img = np.clip(fake_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.putText(fake_img, "FAKE", (100, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Save images
    cv2.imwrite("authentic_sample.jpg", auth_img)
    cv2.imwrite("fake_sample.jpg", fake_img)
    
    print("\nDONE! Two samples generated:")
    print("   1. authentic_sample.jpg")
    print("   2. fake_sample.jpg")
    print("\nYou can now upload these to the web app to see the difference.")

if __name__ == "__main__":
    generate_test_samples()
