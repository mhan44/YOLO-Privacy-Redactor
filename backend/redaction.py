from pathlib import Path
import argparse
import cv2

from detection import PrivacyDetector

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def redact_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unable to load image: {image_path}")

    detector = PrivacyDetector()

    #Detect faces and license plates
    detections = detector.detect(image)

    for detection in detections:
        print(
            f"Model: {detection['category']} | "
            f"Class: {detection['class_name']} | "
            f"Confidence: {detection['confidence']:.3f} | "
            f"Bounding Box: {detection['bbox']}"
        )

    redacted = image.copy()

    height, width = image.shape[:2]

    for detection in detections:

        x1, y1, x2, y2 = detection["bbox"]

        # Expand boxes slightly to cover object boundaries
        pad_x = max(2, int((x2 - x1) * 0.10))
        pad_y = max(2, int((y2 - y1) * 0.10))

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)

        if x2 <= x1 or y2 <= y1:
            continue

        # Extract region of interest
        region = redacted[y1:y2, x1:x2]

        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(
            region,
            (0, 0),
            sigmaX=25,
            sigmaY=25
        )

        # Replace original region
        redacted[y1:y2, x1:x2] = blurred

        print(
            f"Redacted {detection['category']} "
            f"(confidence: {detection['confidence']:.2f})"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{Path(image_path).stem}_redacted.png"

    if not cv2.imwrite(str(output_path), redacted):
        raise RuntimeError("Failed to save redacted image")

    print(f"Total detections: {len(detections)}")
    print(f"Saved to: {output_path}")

def redact_array(image, detector, confidence=0.25):
    detections = detector.detect(
        image,
        confidence=confidence
    )

    for detection in detections:
        print(
            f"Model: {detection['category']} | "
            f"Class: {detection['class_name']} | "
            f"Confidence: {detection['confidence']:.3f} | "
            f"Bounding Box: {detection['bbox']}"
        )

    redacted = image.copy()
    height, width = redacted.shape[:2]

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]

        # Expand bounding box by 10%
        pad_x = max(2, int((x2 - x1) * 0.10))
        pad_y = max(2, int((y2 - y1) * 0.10))

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(width, x2 + pad_x)
        y2 = min(height, y2 + pad_y)

        if x2 <= x1 or y2 <= y1:
            continue

        region = redacted[y1:y2, x1:x2]

        blurred = cv2.GaussianBlur(
            region,
            (0, 0),
            sigmaX=25,
            sigmaY=25
        )

        redacted[y1:y2, x1:x2] = blurred

    return redacted, detections

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        required=True
    )

    args = parser.parse_args()

    redact_image(args.image)