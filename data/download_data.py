from pathlib import Path
from getpass import getpass
from roboflow import Roboflow

#Project directory
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

#Authenticate with Roboflow
api_key = getpass("Enter Roboflow API key: ")
rf = Roboflow(api_key=api_key)

#Face detection dataset
face_project = rf.workspace("pmldcctv").project("people-recognition-9ysrg")

face_dataset = face_project.version(3).download(
    "yolov8",
    location=str(DATA_DIR / "face")
)

print("Face dataset:", face_dataset.location)

#License plate detection dataset
plate_project = rf.workspace("roboflow-universe-projects").project("license-plate-recognition-rxg4e")

plate_dataset = plate_project.version(13).download(
    "yolov8",
    location=str(DATA_DIR / "license_plate")
)

print("Plate dataset:", plate_dataset.location)

#WIDER FACE dataset
face_project = rf.workspace(
    "large-benchmark-datasets"
).project("wider-face-ndtcz")

face_dataset = face_project.version(1).download(
    "yolov8",
    location=str(DATA_DIR / "face_wider")
)

print("WIDER FACE dataset:", face_dataset.location)