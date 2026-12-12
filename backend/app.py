
from io import BytesIO

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_file

from detection import PrivacyDetector
from redaction import redact_array


app = Flask(__name__)

#Limit uploaded file size to 15 MB
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024

#Load models once, rather than once per request
detector = PrivacyDetector()


@app.get("/api/health")
def health():
    return jsonify({
        "status": "running",
        "models_loaded": True
    })


@app.post("/api/redact")
def redact():

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded"
        }), 400

    uploaded_file = request.files["image"]

    # Decode uploaded image
    image_bytes = uploaded_file.read()

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        return jsonify({
            "error": "Invalid image"
        }), 400

    # Detect and blur sensitive objects
    redacted, detections = redact_array(
        image,
        detector
    )

    # Encode processed image
    success, encoded = cv2.imencode(
        ".png",
        redacted
    )

    if not success:
        return jsonify({
            "error": "Failed to encode image"
        }), 500

    response = send_file(
        BytesIO(encoded.tobytes()),
        mimetype="image/png",
        as_attachment=True,
        download_name="redacted.png"
    )

    response.headers["X-Detection-Count"] = str(
        len(detections)
    )

    return response


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=False
    )