import cv2
import os
import numpy as np

input_folder = "data/photos"
output_folder = "data/sketches"
os.makedirs(output_folder, exist_ok=True)

for img_name in os.listdir(input_folder):
    img_path = os.path.join(input_folder, img_name)
    img = cv2.imread(img_path)
    img = cv2.resize(img, (128,128))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    canny = cv2.Canny(gray, 50, 150)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    sobel = cv2.convertScaleAbs(sobelx + sobely)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian = cv2.convertScaleAbs(laplacian)

    combined = cv2.addWeighted(canny, 0.4, sobel, 0.3, 0)
    combined = cv2.addWeighted(combined, 1.0, laplacian, 0.3, 0)

    cv2.imwrite(os.path.join(output_folder, img_name), combined)

print("Advanced sketch generation complete.")