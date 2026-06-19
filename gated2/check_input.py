import torch
import cv2
import numpy as np
import os

def verify_preprocessing(img_path):
    # 1. Load as the model does
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128, 32), interpolation=cv2.INTER_LANCZOS4)
    
    # 2. Apply the "Research Standard" Normalization
    # Most Gated CNNs expect white text on black background
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # If background is white (mean > 127), flip it
    if np.mean(thresh) > 127:
        thresh = cv2.bitwise_not(thresh)
        
    # 3. Save for your review
    debug_path = "debug_input.jpg"
    cv2.imwrite(debug_path, thresh)
    print(f"\n[DIAGNOSTIC COMPLETE]")
    print(f"Saved preprocessed image to: {os.getcwd()}/{debug_path}")
    print("Open this file! If the text isn't bright white on a dark background, the model will output '9U9393'.\n")

if __name__ == "__main__":
    TEST_IMG = "/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test/eng_AF_004.jpg"
    verify_preprocessing(TEST_IMG)
