import cv2
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

mapping = {0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
           10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'I',
           19: 'J', 20: 'K', 21: 'L', 22: 'M', 23: 'N', 24: 'O', 25: 'P', 26: 'Q', 27: 'R',
           28: 'S', 29: 'T', 30: 'U', 31: 'V', 32: 'W', 33: 'X', 34: 'Y', 35: 'Z',
           36: 'a', 37: 'b', 38: 'd', 39: 'e', 40: 'f', 41: 'g', 42: 'h', 43: 'n', 44: 'q', 45: 'r', 46: 't'}

model = load_model('emnist_augmented_model.keras')  # <-- naya model

def preprocess_like_emnist(image_path):
    pil_img = Image.open(image_path)
    pil_img = ImageOps.exif_transpose(pil_img)
    pil_img = pil_img.convert('L')
    img = np.array(pil_img)

    blurred = cv2.GaussianBlur(img, (7,7), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    white_pixels = np.sum(binary == 255)
    black_pixels = np.sum(binary == 0)
    if white_pixels > black_pixels:
        binary = 255 - binary

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        binary = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    coords = np.column_stack(np.where(binary > 0))
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    pad = max(3, int((y_max - y_min) * 0.1))
    y_min = max(0, y_min - pad); x_min = max(0, x_min - pad)
    y_max = min(binary.shape[0]-1, y_max + pad); x_max = min(binary.shape[1]-1, x_max + pad)

    cropped = binary[y_min:y_max+1, x_min:x_max+1]
    h, w = cropped.shape
    if h > w:
        new_h = 20; new_w = max(1, int(w * (20/h)))
    else:
        new_w = 20; new_h = max(1, int(h * (20/w)))

    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28,28), dtype=np.uint8)
    y_off = (28-new_h)//2; x_off = (28-new_w)//2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    return canvas

def predict_character(image_path):
    processed = preprocess_like_emnist(image_path)
    arr = processed.astype('float32')/255.0
    arr = arr.reshape(1,28,28,1)
    pred = model.predict(arr, verbose=0)
    predicted_class = np.argmax(pred)
    confidence = np.max(pred)*100
    print(f"{image_path}: {mapping[predicted_class]} ({confidence:.2f}%)")
    return mapping[predicted_class], confidence

# ============ TEST SAB LETTERS EK SATH ============
test_files = [r"pics\\H.jpg", r"pics\\e.jpg", r"pics\\a.jpg", r"pics\\l.jpg", r"pics\\o.jpg"]
for f in test_files:
    try:
        predict_character(f)
    except Exception as ex:
        print(f"{f}: Error - {ex}")