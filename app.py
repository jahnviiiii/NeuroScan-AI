
import os
import io
import json
import base64
import uuid
import subprocess

import numpy as np
import tensorflow as tf

from flask import (
    Flask,
    render_template,
    request,
    send_file,
    abort
)

from werkzeug.utils import secure_filename
from PIL import UnidentifiedImageError

from report_generator import generate_pdf_report


# =========================================================
# 1. FLASK CONFIGURATION
# =========================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

IMG_SIZE = 224

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumour",
    "pituitary": "Pituitary"
}

REPORTS = {}


# =========================================================
# 2. PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "scripts",
    "best_brain_tumor_cnn_v2.keras"
)

VALIDATOR_SCRIPT = os.path.join(
    BASE_DIR,
    "scripts",
    "validator",
    "predict_validator.py"
)

VALIDATOR_PYTHON = os.path.join(
    BASE_DIR,
    ".venv_validator",
    "Scripts",
    "python.exe"
)


# =========================================================
# 3. LOAD EXISTING CNN V2 MODEL
# =========================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"CNN V2 model not found at: {MODEL_PATH}"
    )

print("\nLoading Brain Tumour CNN V2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("CNN V2 model loaded successfully!")


# =========================================================
# 4. CHECK IMAGE EXTENSION
# =========================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# =========================================================
# 5. MRI INPUT VALIDATOR
# Runs independently in .venv_validator
# =========================================================

def validate_mri_image(image_bytes, filename):

    import tempfile

    if not os.path.exists(VALIDATOR_PYTHON):
        raise RuntimeError(
            "MRI validator Python environment not found."
        )

    if not os.path.exists(VALIDATOR_SCRIPT):
        raise RuntimeError(
            "MRI validator script not found."
        )

    extension = os.path.splitext(filename)[1].lower()

    if extension not in [".jpg", ".jpeg", ".png", ".webp"]:
        extension = ".jpg"

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temporary_file:

            temporary_file.write(image_bytes)

            temporary_path = temporary_file.name

        process = subprocess.run(
            [
                VALIDATOR_PYTHON,
                VALIDATOR_SCRIPT,
                temporary_path
            ],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=BASE_DIR
        )

        if process.returncode != 0:

            raise RuntimeError(
                "MRI validator failed: "
                + process.stdout
                + process.stderr
            )

        output = json.loads(process.stdout.strip())

        if "error" in output:
            raise RuntimeError(output["error"])

        return output

    finally:

        if temporary_path and os.path.exists(temporary_path):

            os.remove(temporary_path)


# =========================================================
# 6. EXISTING CNN V2 IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image_bytes):

    image = tf.keras.utils.load_img(
        io.BytesIO(image_bytes),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb"
    )

    image_array = tf.keras.utils.img_to_array(image)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =========================================================
# 7. EXISTING CNN V2 PREDICTION
# =========================================================

def predict_tumour(image_array):

    predictions = model.predict(
        image_array,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    predicted_class = CLASSES[predicted_index]

    confidence = float(
        predictions[0][predicted_index] * 100
    )

    class_probabilities = {}

    for i, class_name in enumerate(CLASSES):

        class_probabilities[class_name] = round(
            float(predictions[0][i] * 100),
            2
        )

    return {
        "predicted_class": predicted_class,
        "display_name": DISPLAY_NAMES[predicted_class],
        "confidence": round(confidence, 2),
        "probabilities": class_probabilities
    }


# =========================================================
# 8. WEBSITE HOME PAGE
# =========================================================

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    image_data = None
    error = None
    report_error = None
    report_id = None

    if request.method == "POST":

        if "mri_image" not in request.files:

            error = "Please select an MRI image."

        else:

            uploaded_file = request.files["mri_image"]

            if uploaded_file.filename == "":

                error = "No image selected."

            elif not allowed_file(uploaded_file.filename):

                error = (
                    "Invalid image format. "
                    "Upload JPG, JPEG, PNG or WEBP."
                )

            else:

                try:

                    image_bytes = uploaded_file.read()

                    if not image_bytes:
                        raise ValueError(
                            "The uploaded file is empty."
                        )

                    safe_filename = secure_filename(
                        uploaded_file.filename
                    )

                    # -------------------------------------
                    # FIRST: CHECK WHETHER IMAGE IS MRI
                    # -------------------------------------

                    print("\nRunning MRI input validator...")

                    validation_result = validate_mri_image(
                        image_bytes,
                        safe_filename
                    )

                    print(
                        "MRI probability:",
                        validation_result["mri_probability"],
                        "%"
                    )

                    if not validation_result["accepted"]:

                        error = (
                            "This image does not appear to be "
                            "a brain MRI. Please upload a valid "
                            "brain MRI scan."
                        )

                        print("Non-MRI image rejected.")

                        return render_template(
                            "index.html",
                            result=None,
                            image_data=None,
                            error=error,
                            report_id=None,
                            report_error=None
                        )

                    print("MRI image accepted.")

                    # -------------------------------------
                    # SECOND: EXISTING CNN V2 PREDICTION
                    # -------------------------------------

                    image_array = preprocess_image(image_bytes)

                    result = predict_tumour(image_array)

                    # -------------------------------------
                    # THIRD: IMAGE PREVIEW
                    # -------------------------------------

                    encoded_image = base64.b64encode(
                        image_bytes
                    ).decode("utf-8")

                    extension = safe_filename.rsplit(
                        ".", 1
                    )[1].lower()

                    mime_type = (
                        "image/jpeg"
                        if extension in ["jpg", "jpeg"]
                        else f"image/{extension}"
                    )

                    image_data = (
                        f"data:{mime_type};base64,{encoded_image}"
                    )

                    # -------------------------------------
                    # FOURTH: GENERATE PDF REPORT
                    # -------------------------------------

                    try:

                        pdf_bytes = generate_pdf_report(
                            image_bytes,
                            result,
                            safe_filename
                        )

                        report_id = uuid.uuid4().hex

                        if len(REPORTS) >= 10:

                            oldest_report = next(iter(REPORTS))

                            del REPORTS[oldest_report]

                        REPORTS[report_id] = pdf_bytes

                        print(
                            "PDF report generated successfully!"
                        )

                    except Exception as pdf_error:

                        print(
                            "PDF generation error:",
                            str(pdf_error)
                        )

                        report_error = (
                            "Prediction completed, but the PDF "
                            "could not be generated. Please try again."
                        )

                    print("\n========== WEBSITE PREDICTION ==========")

                    print(
                        "Predicted:",
                        result["display_name"]
                    )

                    print(
                        "Confidence:",
                        result["confidence"],
                        "%"
                    )

                    print(
                        "Probabilities:",
                        result["probabilities"]
                    )

                except (
                    UnidentifiedImageError,
                    OSError,
                    ValueError
                ):

                    error = (
                        "Unable to process this image. "
                        "Please upload a valid image."
                    )

                except subprocess.TimeoutExpired:

                    print("MRI validator timed out.")

                    error = (
                        "Image validation took too long. "
                        "Please try again."
                    )

                except Exception as e:

                    print("Prediction error:", str(e))

                    error = (
                        "Something went wrong during image "
                        "validation or prediction. Please try again."
                    )

    return render_template(
        "index.html",
        result=result,
        image_data=image_data,
        error=error,
        report_id=report_id,
        report_error=report_error
    )


# =========================================================
# 9. DOWNLOAD PDF REPORT
# =========================================================

@app.route("/download-report/<report_id>")
def download_report(report_id):

    pdf_bytes = REPORTS.get(report_id)

    if pdf_bytes is None:

        abort(
            404,
            description="PDF report not found or expired."
        )

    pdf_buffer = io.BytesIO(pdf_bytes)

    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name="NeuroScan_MRI_Analysis_Report.pdf"
    )


# =========================================================
# 10. APPLICATION ENTRY POINT
# =========================================================

if __name__ == "__main__":

    print("\n======================================")

    print(" BRAIN TUMOUR DETECTION SYSTEM V1.0")

    print("======================================")

    print("\nStarting Flask server...")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
