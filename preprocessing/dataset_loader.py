import os
import glob
import random

import nibabel as nib
import numpy as np
import torch

from torch.utils.data import Dataset


class BraTSDataset(Dataset):

    def __init__(
        self,
        dataset_dir="dataset",
        patch_size=(64, 64, 64),
        transform=None,
        training=True,
        patient_folders=None,
        patches_per_patient=4,
        background_probability=0.20
    ):

        self.dataset_dir = dataset_dir
        self.patch_size = patch_size
        self.transform = transform
        self.training = training
        self.patches_per_patient = patches_per_patient

        self.background_probability = float(
            background_probability
        )

        if self.patches_per_patient < 1:
            raise ValueError(
                "patches_per_patient must be at least 1."
            )

        if not 0.0 <= self.background_probability <= 1.0:
            raise ValueError(
                "background_probability must be between 0 and 1."
            )

        if patient_folders is not None:

            self.patient_folders = sorted(patient_folders)

        else:

            self.patient_folders = []

            required_suffixes = [
                "-t1n.nii.gz",
                "-t1c.nii.gz",
                "-t2w.nii.gz",
                "-t2f.nii.gz",
                "-seg.nii.gz"
            ]

            for root, dirs, files in os.walk(dataset_dir):

                if all(
                    any(name.endswith(suffix) for name in files)
                    for suffix in required_suffixes
                ):

                    self.patient_folders.append(root)

            self.patient_folders.sort()

        if not self.patient_folders:

            raise RuntimeError(
                f"No complete patient folders found in {dataset_dir}"
            )

        print("BraTS dataset loaded successfully.")
        print("Total patients:", len(self.patient_folders))
        print("Training mode:", self.training)

        if self.training:

            print(
                "Patches per patient per epoch:",
                self.patches_per_patient
            )

            print(
                "Background sampling probability:",
                self.background_probability
            )

            print(
                "Tumour sampling probability:",
                1.0 - self.background_probability
            )

    # ======================================
    # FILE LOADING
    # ======================================

    def find_file(self, folder, suffix):

        matches = glob.glob(
            os.path.join(folder, "*" + suffix)
        )

        if len(matches) != 1:

            raise RuntimeError(
                f"Expected one file ending in {suffix}, "
                f"found {len(matches)} in {folder}"
            )

        return matches[0]

    def load_nifti(self, file_path):

        nii = nib.load(file_path)

        image = nii.get_fdata(
            dtype=np.float32
        )

        return image, nii.affine

    # ======================================
    # MRI NORMALIZATION
    # ======================================

    def normalize_image(self, image):

        image = image.astype(np.float32)

        nonzero = image != 0

        if np.any(nonzero):

            values = image[nonzero]

            mean = values.mean()

            std = values.std()

            if std > 1e-8:

                image[nonzero] = (
                    image[nonzero] - mean
                ) / std

            else:

                image[nonzero] = 0.0

        return image

    # ======================================
    # CLASS-AWARE PATCH SAMPLING
    # ======================================

    def select_training_centre(self, label, brain_mask):

        available_classes = []

        class_voxels = {}

        for class_id in [1, 2, 3]:

            locations = np.argwhere(
                label == class_id
            )

            if len(locations) > 0:

                available_classes.append(class_id)

                class_voxels[class_id] = locations

        # Select a background-centred patch
        # according to the configured probability.

        select_background = (
            random.random() < self.background_probability
        )

        if not available_classes:

            select_background = True

        if select_background:

            background_mask = (
                (label == 0) & brain_mask
            )

            background_voxels = np.argwhere(
                background_mask
            )

            if len(background_voxels) > 0:

                centre = background_voxels[
                    random.randrange(
                        len(background_voxels)
                    )
                ]

                return centre

        # Select uniformly among tumour classes
        # present in the current patient.

        if available_classes:

            selected_class = random.choice(
                available_classes
            )

            locations = class_voxels[
                selected_class
            ]

            centre = locations[
                random.randrange(len(locations))
            ]

            return centre

        # Fallback if no suitable locations exist.

        return np.array([
            random.randint(0, size - 1)
            for size in label.shape
        ])

    # ======================================
    # PATCH EXTRACTION
    # ======================================

    def extract_patch(
        self,
        image,
        label,
        brain_mask=None
    ):

        patch_size = self.patch_size

        volume_shape = label.shape

        if any(
            volume < patch
            for volume, patch in zip(
                volume_shape,
                patch_size
            )
        ):

            raise ValueError(
                "MRI volume is smaller than requested patch."
            )

        if self.training:

            centre = self.select_training_centre(
                label,
                brain_mask
            )

        else:

            # Validation patch location depends only
            # on MRI dimensions, not segmentation labels.

            centre = np.array([
                size // 2
                for size in volume_shape
            ])

        starts = []

        for coordinate, patch, dimension in zip(
            centre,
            patch_size,
            volume_shape
        ):

            start = int(coordinate) - patch // 2

            start = max(
                0,
                min(start, dimension - patch)
            )

            starts.append(start)

        d, h, w = starts

        pd, ph, pw = patch_size

        image_patch = image[
            :,
            d:d + pd,
            h:h + ph,
            w:w + pw
        ]

        label_patch = label[
            d:d + pd,
            h:h + ph,
            w:w + pw
        ]

        return image_patch, label_patch

    # ======================================
    # DATASET LENGTH
    # ======================================

    def __len__(self):

        if self.training:

            return (
                len(self.patient_folders)
                * self.patches_per_patient
            )

        return len(self.patient_folders)

    # ======================================
    # LOAD ONE PATIENT PATCH
    # ======================================

    def __getitem__(self, index):

        if self.training:

            patient_index = (
                index // self.patches_per_patient
            )

        else:

            patient_index = index

        patient_folder = self.patient_folders[
            patient_index
        ]

        modality_suffixes = [
            "-t1n.nii.gz",
            "-t1c.nii.gz",
            "-t2w.nii.gz",
            "-t2f.nii.gz"
        ]

        modalities = []

        reference_affine = None

        reference_shape = None

        # ----------------------------------
        # LOAD FOUR MRI MODALITIES
        # ----------------------------------

        for suffix in modality_suffixes:

            file_path = self.find_file(
                patient_folder,
                suffix
            )

            image, affine = self.load_nifti(
                file_path
            )

            if reference_shape is None:

                reference_shape = image.shape

                reference_affine = affine

            else:

                if image.shape != reference_shape:

                    raise ValueError(
                        "MRI modality dimensions do not match."
                    )

                if not np.allclose(
                    affine,
                    reference_affine,
                    atol=1e-4
                ):

                    raise ValueError(
                        "MRI modality affines do not match."
                    )

            image = self.normalize_image(image)

            modalities.append(image)

        image = np.stack(
            modalities,
            axis=0
        )

        # ----------------------------------
        # CREATE CANDIDATE BRAIN MASK
        # ----------------------------------

        brain_mask = np.any(
            image != 0,
            axis=0
        )

        # This is an approximate MRI support mask,
        # not a validated anatomical brain mask.

        # ----------------------------------
        # LOAD SEGMENTATION
        # ----------------------------------

        label_path = self.find_file(
            patient_folder,
            "-seg.nii.gz"
        )

        label, label_affine = self.load_nifti(
            label_path
        )

        if label.shape != image.shape[1:]:

            raise ValueError(
                "MRI and segmentation dimensions do not match."
            )

        if not np.allclose(
            label_affine,
            reference_affine,
            atol=1e-4
        ):

            raise ValueError(
                "MRI and segmentation affines do not match."
            )

        label = np.rint(
            label
        ).astype(np.int64)

        if not np.isin(
            label,
            [0, 1, 2, 3]
        ).all():

            raise ValueError(
                "Unexpected segmentation labels found."
            )

        # ----------------------------------
        # EXTRACT PATCH
        # ----------------------------------

        image, label = self.extract_patch(
            image,
            label,
            brain_mask
        )

        # ----------------------------------
        # AUGMENTATION
        # ----------------------------------

        if self.transform is not None:

            image, label = self.transform(
                image,
                label
            )

        # ----------------------------------
        # CONVERT TO PYTORCH
        # ----------------------------------

        image = torch.from_numpy(
            np.ascontiguousarray(
                image.astype(np.float32)
            )
        )

        label = torch.from_numpy(
            np.ascontiguousarray(
                label.astype(np.int64)
            )
        )

        return {
            "image": image,
            "label": label
        }


# ==========================================
# BASIC DATASET TEST
# ==========================================

if __name__ == "__main__":

    print("=" * 60)

    print("CLASS-AWARE BRATS DATASET TEST")

    print("=" * 60)

    dataset = BraTSDataset(
        dataset_dir="dataset",
        patch_size=(64, 64, 64),
        training=True,
        patches_per_patient=4,
        background_probability=0.20
    )

    print("\nDataset length:", len(dataset))

    sample = dataset[0]

    image = sample["image"]

    label = sample["label"]

    print("\nImage shape:", tuple(image.shape))

    print("Label shape:", tuple(label.shape))

    print("\nPatch class distribution:")

    for class_id in [0, 1, 2, 3]:

        count = (
            label == class_id
        ).sum().item()

        print(
            f"Class {class_id}: {count} voxels"
        )

    print("\nDataset loader test completed.")