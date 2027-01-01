
import numpy as np
import random


class BraTSAugmentation:
    """
    Basic 3D augmentation for multimodal brain MRI.

    Image shape: (4, D, H, W)
    Label shape: (D, H, W)
    """

    def __init__(
        self,
        flip_probability=0.5,
        rotation_probability=0.5
    ):
        self.flip_probability = flip_probability
        self.rotation_probability = rotation_probability

    def __call__(self, image, label):

        image = image.copy()
        label = label.copy()

        # Randomly flip along spatial axes.
        for axis in range(3):

            if random.random() < self.flip_probability:

                image = np.flip(
                    image, axis=axis + 1
                )

                label = np.flip(
                    label, axis=axis
                )

        # Random 90-degree rotation in the H-W plane.
        if random.random() < self.rotation_probability:

            k = random.randint(1, 3)

            image = np.rot90(
                image, k=k, axes=(2, 3)
            )

            label = np.rot90(
                label, k=k, axes=(1, 2)
            )

        # Make arrays contiguous for PyTorch.
        image = np.ascontiguousarray(image)
        label = np.ascontiguousarray(label)

        return image, label


if __name__ == "__main__":

    print("Testing 3D MRI augmentation...")

    image = np.random.rand(
        4, 64, 64, 64
    ).astype(np.float32)

    label = np.random.randint(
        0, 4, (64, 64, 64)
    ).astype(np.int64)

    augmentation = BraTSAugmentation()

    augmented_image, augmented_label = augmentation(
        image, label
    )

    print("Augmentation test successful!")
    print("Image shape:", augmented_image.shape)
    print("Label shape:", augmented_label.shape)
