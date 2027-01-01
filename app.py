import streamlit as st
import os
import zipfile
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Brain Tumour MRI Segmentation",
    page_icon="🧠",
    layout="wide"
)

CHECKPOINT_PATH = "checkpoints/experiment2_best_model.pth"

MODALITY_SUFFIXES = {
    "T1": "-t1n.nii.gz",
    "T1CE": "-t1c.nii.gz",
    "T2": "-t2w.nii.gz",
    "FLAIR": "-t2f.nii.gz"
}

SEGMENTATION_SUFFIX = "-seg.nii.gz"


# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def get_trained_model(checkpoint_path):

    from predict import load_model

    return load_model(checkpoint_path)


# =====================================================
# ZIP EXTRACTION
# =====================================================

def extract_patient_zip(uploaded_file, temp_dir):

    zip_path = os.path.join(temp_dir, "patient.zip")

    with open(zip_path, "wb") as file:
        file.write(uploaded_file.getvalue())

    with zipfile.ZipFile(zip_path, "r") as archive:

        root_path = os.path.realpath(temp_dir)

        for member in archive.infolist():

            destination = os.path.realpath(
                os.path.join(temp_dir, member.filename)
            )

            if not (
                destination == root_path
                or destination.startswith(root_path + os.sep)
            ):
                raise ValueError("Unsafe ZIP contents detected.")

        archive.extractall(temp_dir)

    complete_patients = []

    for root, dirs, files in os.walk(temp_dir):

        found = []

        for suffix in MODALITY_SUFFIXES.values():

            if any(name.lower().endswith(suffix) for name in files):
                found.append(suffix)

        if len(found) == 4:
            complete_patients.append(root)

    if len(complete_patients) != 1:

        raise ValueError(
            "ZIP must contain exactly one patient with all four MRI modalities."
        )

    return complete_patients[0]


# =====================================================
# INDIVIDUAL MRI FILES
# =====================================================

def save_uploaded_modalities(uploaded_files, temp_dir):

    found = {}

    for uploaded in uploaded_files:

        filename = uploaded.name.lower()

        for modality, suffix in MODALITY_SUFFIXES.items():

            if filename.endswith(suffix):

                if modality in found:
                    raise ValueError(f"Duplicate {modality} file.")

                path = os.path.join(
                    temp_dir,
                    os.path.basename(uploaded.name)
                )

                with open(path, "wb") as file:
                    file.write(uploaded.getvalue())

                found[modality] = path

    missing = [
        name for name in MODALITY_SUFFIXES
        if name not in found
    ]

    if missing:
        raise ValueError(
            "Missing modalities: " + ", ".join(missing)
        )

    return temp_dir


# =====================================================
# GROUND TRUTH LOADING
# =====================================================

def load_ground_truth(patient_folder, reference_image):

    matches = [
        name for name in os.listdir(patient_folder)
        if name.lower().endswith(SEGMENTATION_SUFFIX)
    ]

    if len(matches) == 0:
        return None

    if len(matches) > 1:
        raise ValueError("Multiple ground-truth segmentation files found.")

    seg_path = os.path.join(patient_folder, matches[0])

    seg_image = nib.load(seg_path)

    ground_truth = np.asarray(
        seg_image.dataobj
    ).astype(np.uint8)

    if ground_truth.shape != reference_image.shape:
        raise ValueError("Ground-truth and MRI dimensions do not match.")

    if not np.allclose(
        seg_image.affine,
        reference_image.affine,
        atol=1e-4
    ):
        raise ValueError("Ground-truth and MRI affine matrices do not match.")

    if not np.all(np.isin(np.unique(ground_truth), [0, 1, 2, 3])):
        raise ValueError("Unexpected ground-truth label values.")

    return ground_truth


# =====================================================
# DICE CALCULATION
# =====================================================

def calculate_dice(ground_truth, prediction, labels):

    gt_mask = np.isin(ground_truth, labels)
    pred_mask = np.isin(prediction, labels)

    denominator = np.sum(gt_mask) + np.sum(pred_mask)

    if denominator == 0:
        return 1.0

    intersection = np.sum(gt_mask & pred_mask)

    return float(2.0 * intersection / denominator)


def calculate_all_dice(ground_truth, prediction):

    regions = {
        "Whole Tumour (WT)": [1, 2, 3],
        "Tumour Core (TC)": [1, 3],
        "Enhancing Tumour (ET)": [3]
    }

    return {
        name: calculate_dice(
            ground_truth,
            prediction,
            labels
        )
        for name, labels in regions.items()
    }


# =====================================================
# QUALITY ASSESSMENT
# =====================================================

def show_quality_reports(images):

    st.header("MRI Modality Quality Assessment")

    try:

        from preprocessing.modality_quality import assess_mri_quality

        for modality, image in images.items():

            with st.expander(f"{modality} Quality Report"):

                quality = assess_mri_quality(image)

                for key, value in quality.items():
                    st.write(f"**{key}:** {value}")

    except Exception as error:

        st.warning(
            f"Quality assessment unavailable: {error}"
        )


# =====================================================
# MRI VIEWER
# =====================================================

def display_nifti(image_data, title, key):

    st.subheader(title)

    slice_index = st.slider(
        "Select MRI slice",
        0,
        image_data.shape[2] - 1,
        image_data.shape[2] // 2,
        key=key
    )

    fig, ax = plt.subplots(figsize=(4, 4))

    ax.imshow(
        image_data[:, :, slice_index].T,
        cmap="gray",
        origin="lower"
    )

    ax.axis("off")

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)


# =====================================================
# COMPARISON VISUALIZATION
# =====================================================

def show_comparison(flair, ground_truth, prediction):

    st.header("Ground Truth vs Model Prediction")

    slice_index = st.slider(
        "Select comparison slice",
        0,
        prediction.shape[2] - 1,
        prediction.shape[2] // 2,
        key="comparison_slice"
    )

    flair_slice = flair[:, :, slice_index].T
    gt_slice = ground_truth[:, :, slice_index].T
    pred_slice = prediction[:, :, slice_index].T

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("Original FLAIR")

        fig, ax = plt.subplots(figsize=(4, 4))

        ax.imshow(flair_slice, cmap="gray", origin="lower")
        ax.axis("off")

        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

    with col2:

        st.subheader("Ground Truth")

        fig, ax = plt.subplots(figsize=(4, 4))

        ax.imshow(flair_slice, cmap="gray", origin="lower")

        ax.contourf(
            np.isin(gt_slice, [1, 2, 3]).astype(float),
            levels=[0.5, 1.5],
            colors=["red"],
            alpha=0.35
        )

        ax.axis("off")

        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

    with col3:

        st.subheader("Model Prediction")

        fig, ax = plt.subplots(figsize=(4, 4))

        ax.imshow(flair_slice, cmap="gray", origin="lower")

        ax.contourf(
            np.isin(pred_slice, [1, 2, 3]).astype(float),
            levels=[0.5, 1.5],
            colors=["red"],
            alpha=0.35
        )

        ax.axis("off")

        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

    st.caption(
        "Red indicates Whole Tumour (WT). "
        "The comparison uses the same MRI slice for all three panels."
    )


# =====================================================
# DICE SCORE DISPLAY
# =====================================================

def show_dice_results(ground_truth, prediction):

    st.header("Quantitative Evaluation")

    dice_scores = calculate_all_dice(
        ground_truth,
        prediction
    )

    st.write(
        "Dice scores calculated using the complete 3D volumes."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Whole Tumour Dice",
        f"{dice_scores['Whole Tumour (WT)']:.4f}"
    )

    col2.metric(
        "Tumour Core Dice",
        f"{dice_scores['Tumour Core (TC)']:.4f}"
    )

    col3.metric(
        "Enhancing Tumour Dice",
        f"{dice_scores['Enhancing Tumour (ET)']:.4f}"
    )

    st.subheader("Dice Score Details")

    for name, score in dice_scores.items():

        st.write(f"**{name}:** {score:.4f}")

        st.progress(score)

    st.info(
        "Dice measures the overlap between the predicted segmentation "
        "and the ground-truth segmentation. A higher value indicates "
        "better overlap."
    )


# =====================================================
# SEGMENTATION VISUALIZATION
# =====================================================

def show_segmentation(flair, prediction):

    st.header("Brain Tumour Segmentation")

    slice_index = st.slider(
        "Select segmentation slice",
        0,
        prediction.shape[2] - 1,
        prediction.shape[2] // 2,
        key="segmentation_slice"
    )

    original = flair[:, :, slice_index].T
    predicted = prediction[:, :, slice_index].T

    brain_mask = (
        np.isfinite(original)
        & (np.abs(original) > 1e-6)
    )

    wt = np.isin(predicted, [1, 2, 3]) & brain_mask
    tc = np.isin(predicted, [1, 3]) & brain_mask
    et = (predicted == 3) & brain_mask

    fig, ax = plt.subplots(figsize=(5, 5))

    ax.imshow(original, cmap="gray", origin="lower")

    if np.any(wt):
        ax.contourf(
            wt.astype(float),
            levels=[0.5, 1.5],
            colors=["red"],
            alpha=0.25
        )

    if np.any(tc):
        ax.contour(
            tc.astype(float),
            levels=[0.5],
            colors=["yellow"]
        )

    if np.any(et):
        ax.contour(
            et.astype(float),
            levels=[0.5],
            colors=["cyan"]
        )

    ax.axis("off")

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

    st.caption(
        "Red: Whole Tumour | Yellow: Tumour Core | Cyan: Enhancing Tumour"
    )

    st.caption(
        "The approximate MRI support mask only affects visualization, "
        "not the saved prediction."
    )


# =====================================================
# TUMOUR STATISTICS
# =====================================================

def show_tumour_statistics(prediction):

    st.header("Tumour Statistics")

    total = prediction.size

    class_names = {
        0: "Background",
        1: "Necrotic / Non-enhancing Tumour",
        2: "Peritumoral Oedema",
        3: "Enhancing Tumour"
    }

    for class_id, name in class_names.items():

        count = int(np.sum(prediction == class_id))
        percentage = count / total * 100

        st.write(
            f"**{name}:** {count:,} voxels ({percentage:.3f}%)"
        )

    wt = int(np.sum(np.isin(prediction, [1, 2, 3])))
    tc = int(np.sum(np.isin(prediction, [1, 3])))
    et = int(np.sum(prediction == 3))

    col1, col2, col3 = st.columns(3)

    col1.metric("Whole Tumour", f"{wt:,}")
    col2.metric("Tumour Core", f"{tc:,}")
    col3.metric("Enhancing Tumour", f"{et:,}")

    if wt > total * 0.15:

        st.warning(
            "Large tumour prediction detected. "
            "This experimental model requires further validation."
        )


# =====================================================
# SESSION STATE
# =====================================================

if "mri_modalities" not in st.session_state:
    st.session_state.mri_modalities = None

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "prediction_bytes" not in st.session_state:
    st.session_state.prediction_bytes = None

if "ground_truth" not in st.session_state:
    st.session_state.ground_truth = None


# =====================================================
# MAIN APPLICATION
# =====================================================

st.title("🧠 Brain Tumour MRI Segmentation")

st.subheader(
    "Quality-Aware Hybrid Swin Transformer U-Net"
)

st.info(
    "Academic research prototype. Not intended for clinical diagnosis."
)

st.write("Default model: Experiment 2 baseline")

st.markdown("---")

st.header("1. Upload MRI Data")

upload_type = st.radio(
    "Select upload method",
    [
        "Patient ZIP file",
        "Four individual MRI files"
    ]
)

if upload_type == "Patient ZIP file":

    uploaded_zip = st.file_uploader(
        "Upload patient ZIP containing MRI files and optional ground truth",
        type=["zip"]
    )

    uploaded_files = None

else:

    uploaded_files = st.file_uploader(
        "Upload T1, T1CE, T2 and FLAIR",
        type=["gz"],
        accept_multiple_files=True
    )

    uploaded_zip = None


# =====================================================
# RUN SEGMENTATION
# =====================================================

if st.button(
    "Run Brain Tumour Segmentation",
    type="primary"
):

    if upload_type == "Patient ZIP file" and uploaded_zip is None:

        st.warning("Please upload a patient ZIP file.")

    elif upload_type == "Four individual MRI files" and not uploaded_files:

        st.warning("Please upload all four MRI files.")

    else:

        try:

            from predict import (
                prepare_mri,
                sliding_window_prediction,
                save_prediction
            )

            with tempfile.TemporaryDirectory() as temp_dir:

                with st.spinner("Preparing MRI files..."):

                    if upload_type == "Patient ZIP file":

                        patient_folder = extract_patient_zip(
                            uploaded_zip,
                            temp_dir
                        )

                    else:

                        patient_folder = save_uploaded_modalities(
                            uploaded_files,
                            temp_dir
                        )

                with st.spinner("Loading MRI modalities..."):

                    images, reference_image = prepare_mri(
                        patient_folder
                    )

                st.success("MRI modalities loaded successfully.")

                ground_truth = load_ground_truth(
                    patient_folder,
                    reference_image
                )

                modality_images = {
                    "T1": images[0].copy(),
                    "T1CE": images[1].copy(),
                    "T2": images[2].copy(),
                    "FLAIR": images[3].copy()
                }

                st.write(
                    "MRI dimensions:",
                    images.shape[1:]
                )

                if ground_truth is not None:

                    st.success(
                        "Ground-truth segmentation detected."
                    )

                else:

                    st.info(
                        "No ground truth found. "
                        "Quantitative Dice comparison will not be available."
                    )

                show_quality_reports(modality_images)

                with st.spinner(
                    "Loading Experiment 2 baseline model..."
                ):

                    model = get_trained_model(
                        CHECKPOINT_PATH
                    )

                st.success(
                    "Experiment 2 baseline model loaded successfully."
                )

                with st.spinner(
                    "Running full-volume segmentation. Please wait..."
                ):

                    prediction = sliding_window_prediction(
                        model,
                        images
                    )

                output_path = os.path.join(
                    temp_dir,
                    "brain_tumour_segmentation.nii.gz"
                )

                save_prediction(
                    prediction,
                    reference_image,
                    output_path
                )

                with open(output_path, "rb") as file:

                    prediction_bytes = file.read()

                st.session_state.mri_modalities = modality_images
                st.session_state.prediction = prediction.copy()
                st.session_state.prediction_bytes = prediction_bytes

                st.session_state.ground_truth = (
                    ground_truth.copy()
                    if ground_truth is not None
                    else None
                )

                st.success(
                    "Segmentation completed successfully!"
                )

        except Exception as error:

            st.error(
                f"Segmentation failed: {error}"
            )

            st.exception(error)


# =====================================================
# DISPLAY RESULTS
# =====================================================

if st.session_state.mri_modalities is not None:

    st.markdown("---")

    st.header("2. MRI Visualization")

    modality = st.selectbox(
        "Select MRI modality",
        ["T1", "T1CE", "T2", "FLAIR"]
    )

    display_nifti(
        st.session_state.mri_modalities[modality],
        modality + " MRI",
        "mri_slice"
    )

    st.markdown("---")

    show_segmentation(
        st.session_state.mri_modalities["FLAIR"],
        st.session_state.prediction
    )

    show_tumour_statistics(
        st.session_state.prediction
    )

    if st.session_state.ground_truth is not None:

        st.markdown("---")

        show_comparison(
            st.session_state.mri_modalities["FLAIR"],
            st.session_state.ground_truth,
            st.session_state.prediction
        )

        show_dice_results(
            st.session_state.ground_truth,
            st.session_state.prediction
        )

    st.markdown("---")

    st.header("Download Segmentation")

    st.download_button(
        "Download NIfTI Segmentation",
        data=st.session_state.prediction_bytes,
        file_name="brain_tumour_segmentation.nii.gz",
        mime="application/gzip"
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "B.Tech Final Year Project | Brain Tumour MRI Segmentation"
)

st.caption(
    "Experimental research software. Not for clinical use."
)