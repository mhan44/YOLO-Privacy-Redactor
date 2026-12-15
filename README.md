# YOLO-Privacy-Redactor
Semantic segmentation and object detection application which automatically applies a gaussian blur to faces, license plates, and sensitive information in user-uploaded images.

## Initializing and running frontend - In the root directory, initialize node.js frontend and run with npm run dev
npm create vite@latest frontend -- --template react-ts
cd frontend
npm install

### In the jetson environment, in the root directory, not in in the docker container 
npm run dev -- --host 0.0.0.0

## Running backend
In the root directory, run:
MPLBACKEND=Agg python backend/app.py

## Application Demo
The application automatically detects and blurs faces and license plates using YOLO.

### Demo 1 - Face + Plate Redaction
![Demo 1 - Face + Plate Redaction](images/demo_1.png)

### Demo 2 - Face Redaction
![Demo 2 - Face Redaction](images/demo_2.png)
