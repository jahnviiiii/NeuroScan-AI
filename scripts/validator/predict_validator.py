
import sys
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.models import mobilenet_v3_small


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT
    / "scripts"
    / "validator"
    / "models"
    / "brain_mri_validator.pth"
)

DEVICE = torch.device("cpu")

THRESHOLD = 0.5

torch.set_num_threads(4)


# =========================================================
# 2. IMAGE PREPROCESSING
# Same as final validator evaluation
# =========================================================

evaluation_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================================================
# 3. LOAD TRAINED MRI VALIDATOR
# =========================================================

def load_validator():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Validator checkpoint not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if checkpoint.get("architecture") != "mobilenet_v3_small":
        raise ValueError("Unexpected validator architecture.")

    model = mobilenet_v3_small(weights=None)

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        1
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    return model


# =========================================================
# 4. VALIDATE ONE IMAGE
# =========================================================

def validate_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError("Uploaded image was not found.")

    with Image.open(image_path) as image:

        image = image.convert("RGB")

    image_tensor = evaluation_transform(image)

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        output = model(image_tensor)

        probability = torch.sigmoid(output).item()

    is_mri = probability >= THRESHOLD

    return {
        "accepted": bool(is_mri),
        "mri_probability": round(probability * 100, 2),
        "threshold": THRESHOLD
    }


# =========================================================
# 5. COMMAND LINE ENTRY POINT
# =========================================================

if __name__ == "__main__":

    try:

        if len(sys.argv) != 2:
            raise ValueError(
                "Usage: predict_validator.py <image_path>"
            )

        model = load_validator()

        result = validate_image(sys.argv[1])

        print(json.dumps(result))

    except (
        FileNotFoundError,
        ValueError,
        UnidentifiedImageError,
        OSError
    ) as error:

        print(
            json.dumps({
                "error": str(error)
            })
        )

        sys.exit(1)

    except Exception as error:

        print(
            json.dumps({
                "error": f"Validator error: {str(error)}"
            })
        )

        sys.exit(1)
