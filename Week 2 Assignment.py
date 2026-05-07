import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('doc.jpg')
# 1.Apply grayscale conversion
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2.CLAHE contrast enhancement
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
eq_clahe = clahe.apply(gray)

# 3.Gaussian denoising
gaussian = cv2.GaussianBlur(eq_clahe, (5, 5), 0)

# 4.Adaptive thresholding
thresh_adaptive_gauss = cv2.adaptiveThreshold(gaussian, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

# 5.Morphological cleaning (opening + closing)
kernel = np.ones((3, 3), np.uint8)
opened = cv2.morphologyEx(thresh_adaptive_gauss, cv2.MORPH_OPEN, kernel)
closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

# 6.Save the final clean image
cv2.imwrite('Final.jpg', closed)