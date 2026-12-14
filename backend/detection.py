from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

FACE_MODEL = ROOT / "models/face_best.pt"
PLATE_MODEL = ROOT / "models/license_plate_best.pt"


class PrivacyDetector:

    def __init__(self):
        self.face_model = YOLO(str(FACE_MODEL))
        self.plate_model = YOLO(str(PLATE_MODEL))

        print("Face classes:", self.face_model.names)
        print("License plate classes:", self.plate_model.names)

    def detect(self, image, confidence=0.25):
        detections = []

        models = [
            ("face", self.face_model),
            ("license_plate", self.plate_model),
        ]

        for category, model in models:
            threshold = 0.10 if category == "face" else 0.50

            result = model.predict(
                source=image,
                conf=threshold,
                imgsz=960,
                device=0,
                verbose=False
            )[0]

            for box in result.boxes:

                class_id = int(box.cls.item())
                class_name = result.names[class_id].lower()

                # Only redact faces, not entire people
                if category == "face" and class_name != "face":
                    continue

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                detections.append({
                    "category": category,
                    "class_name": class_name,
                    "confidence": float(box.conf.item()),
                    "bbox": [x1, y1, x2, y2]
                })

        return detections