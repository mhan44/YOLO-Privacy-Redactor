# YOLO-Privacy-Redactor
Semantic segmentation and object detection application which automatically applies a gaussian blur to faces, license plates, and sensitive information in user-uploaded images.

## Initializing and running frontend - In the root directory, initialize node.js frontend and run with npm run dev
npm create vite@latest frontend -- --template react-ts
cd frontend
npm install

npm run dev -- --host 0.0.0.0

## Running backend
In the root directory, run:
MPLBACKEND=Agg python backend/app.py
