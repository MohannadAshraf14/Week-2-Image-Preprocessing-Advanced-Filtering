import cv2
import numpy as np
import matplotlib.pyplot as plt

def preprocess(image_path):

    # 1.Loads the image
    img = cv2.imread(image_path)

    # 2.Converts to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3.Applies CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq_clahe = clahe.apply(gray)

    # 4.Denoises with Gaussian blur
    gaussian = cv2.GaussianBlur(eq_clahe, (3, 3), 0)

    # 5.Applies Otsu's thresholding
    _,thresh_otsu = cv2.threshold(gaussian, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 6.Performs morphological opening
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(thresh_otsu, cv2.MORPH_OPEN, kernel)

    # 7.Returns and displays the result alongside the original
    edited = cv2.cvtColor(opened, cv2.COLOR_BGR2RGB)
    titles = ['Original', 'Edited']
    images = [img, edited]
    plt.figure(figsize=(20, 10))
    for i, (t, im) in enumerate(zip(titles, images)):
        plt.subplot(1, 2, i+1)
        plt.imshow(im, cmap='gray')
        plt.title(t)
        plt.axis('off')
    return plt.show()

preprocess('doc.jpg')