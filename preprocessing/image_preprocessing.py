
import numpy as np
from PIL import Image


def preprocess_image(image):
    """
    Preserve original image resolution and colours.
    Normalize pixel values between 0 and 1.
    """

    # Preserve RGB colour information
    image = image.convert("RGB")

    # Convert to NumPy array
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Normalize pixel values
    image_array = image_array / 255.0

    return image_array


if __name__ == "__main__":

    print("IMAGE PREPROCESSING TEST")

    sample = Image.fromarray(
        np.random.randint(
            0, 256, (400, 300, 3), dtype=np.uint8
        )
    )

    processed = preprocess_image(sample)

    print("Original size:", sample.size)
    print("Processed shape:", processed.shape)
    print("Minimum:", processed.min())
    print("Maximum:", processed.max())

    print("Preprocessing test successful!")
