"""
RadiologyAI - Chest X-Ray Image Classifier
Uses TorchXRayVision pre-trained DenseNet model for 18-pathology classification.
"""

import torch
import torchxrayvision as xrv
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
from skimage.io import imread
import io
import warnings

warnings.filterwarnings("ignore")

# Pathology labels from TorchXRayVision
PATHOLOGY_LABELS = [
    "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax",
    "Edema", "Emphysema", "Fibrosis", "Effusion",
    "Pneumonia", "Pleural_Thickening", "Cardiomegaly", "Nodule",
    "Mass", "Hernia", "Lung Lesion", "Fracture",
    "Lung Opacity", "Enlarged Cardiomediastinum"
]


class ChestXRayClassifier:
    """Classifies chest X-ray images using TorchXRayVision DenseNet."""

    def __init__(self):
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_model()

    def _load_model(self):
        """Load the pre-trained DenseNet model."""
        print("Loading TorchXRayVision DenseNet model...")
        self.model = xrv.models.DenseNet(weights="densenet121-res224-all")
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded on {self.device}")

    def preprocess_image(self, image_bytes: bytes) -> torch.Tensor:
        """
        Preprocess an uploaded image for the model.
        TorchXRayVision expects: single-channel, 224x224, normalized to [-1024, 1024].
        """
        # Load image from bytes
        img = Image.open(io.BytesIO(image_bytes))

        # Convert to grayscale if needed
        if img.mode != "L":
            img = img.convert("L")

        # Resize to 224x224
        img = img.resize((224, 224), Image.LANCZOS)

        # Convert to numpy array
        img_array = np.array(img, dtype=np.float32)

        # Normalize to [0, 1] then scale to [-1024, 1024] as expected by TorchXRayVision
        img_array = img_array / 255.0
        img_array = (img_array - 0.5) * 2048  # Scale to [-1024, 1024]

        # Add channel dimension: (H, W) -> (1, H, W)
        img_array = img_array[np.newaxis, :, :]

        # Convert to tensor and add batch dimension: (1, 1, 224, 224)
        tensor = torch.from_numpy(img_array).unsqueeze(0).to(self.device)

        return tensor

    def classify(self, image_bytes: bytes) -> dict:
        """
        Classify a chest X-ray image.
        Returns dict with pathology names and their confidence scores.
        """
        # Preprocess
        img_tensor = self.preprocess_image(image_bytes)

        # Inference
        with torch.no_grad():
            predictions = self.model(img_tensor)

        # Convert predictions to probabilities using sigmoid
        probs = torch.sigmoid(predictions).cpu().numpy()[0]

        # Build results
        results = {}
        for i, label in enumerate(self.model.pathologies):
            if label in PATHOLOGY_LABELS or label != "":
                confidence = float(probs[i])
                results[label] = {
                    "confidence": round(confidence, 4),
                    "percentage": round(confidence * 100, 2),
                    "severity": self._get_severity(confidence)
                }

        # Sort by confidence (descending)
        results = dict(sorted(results.items(), key=lambda x: x[1]["confidence"], reverse=True))

        # Get top findings (>30% confidence)
        significant_findings = {
            k: v for k, v in results.items() if v["confidence"] > 0.3
        }

        return {
            "all_pathologies": results,
            "significant_findings": significant_findings,
            "has_findings": len(significant_findings) > 0,
            "summary": self._generate_summary(significant_findings)
        }

    def _get_severity(self, confidence: float) -> str:
        """Map confidence score to severity level."""
        if confidence > 0.8:
            return "high"
        elif confidence > 0.5:
            return "moderate"
        elif confidence > 0.3:
            return "low"
        else:
            return "minimal"

    def _generate_summary(self, findings: dict) -> str:
        """Generate a brief text summary of significant findings."""
        if not findings:
            return "No significant pathological findings detected. The chest X-ray appears within normal limits."

        finding_names = list(findings.keys())
        if len(finding_names) == 1:
            name = finding_names[0]
            conf = findings[name]["percentage"]
            return f"Possible {name.replace('_', ' ')} detected ({conf}% confidence). Clinical correlation recommended."
        else:
            names = ", ".join([f.replace("_", " ") for f in finding_names[:3]])
            return f"Multiple findings detected: {names}. Further evaluation and clinical correlation recommended."
