import cv2
import numpy as np
from .config import INPUT_MEAN, INPUT_STD
def preprocess(image, input_size):
    original_height, original_width = image.shape[:2]
    input_width, input_height = input_size
    # Preserve the original aspect ratio
    scale = min(
        input_width / original_width,
        input_height / original_height
    )
    resized_width = max(1, int(original_width * scale))
    resized_height = max(1, int(original_height * scale))
    resized_image = cv2.resize(
        image,
        (resized_width, resized_height)
    )
    # Create a padded input image
    padded_image = np.zeros(
        (input_height, input_width, 3),
        dtype=np.uint8
    )
    padded_image[
        :resized_height,
        :resized_width
    ] = resized_image
    # Convert BGR to RGB and normalize
    blob = cv2.dnn.blobFromImage(
        padded_image,
        scalefactor=1.0 / INPUT_STD,
        size=input_size,
        mean=(INPUT_MEAN, INPUT_MEAN, INPUT_MEAN),
        swapRB=True
    )
    # Scaling factors for restoring original coordinates
    scale_x = resized_width / original_width
    scale_y = resized_height / original_height
    return blob, scale_x, scale_y
