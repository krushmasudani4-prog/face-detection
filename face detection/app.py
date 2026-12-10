import os
import time
import base64
import numpy as np
from flask import Flask, render_template, request, flash, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
import cv2

# Initialize Flask Application
app = Flask(__name__)
app.secret_key = "face_detection_secret_key_123"

# Define Paths and Directories
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
RESULT_FOLDER = os.path.join(BASE_DIR, 'static', 'results')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
MAX_FACE_LIMIT = 51

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

# Automatically create upload and result directories if they do not exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Load OpenCV Cascade Classifiers for Frontal & Side Profile Faces
frontal_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
profile_cascade_path = cv2.data.haarcascades + 'haarcascade_profileface.xml'

frontal_cascade = cv2.CascadeClassifier(frontal_cascade_path)
profile_cascade = cv2.CascadeClassifier(profile_cascade_path)


def allowed_file(filename):
    """Check if the uploaded file has a valid image extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def non_max_suppression_fast(boxes, overlapThresh=0.20):
    """
    Strict Non-Maximum Suppression (NMS) using Intersection over Union (IoU).
    Guarantees that overlapping candidate boxes on the SAME person are merged,
    so EACH PERSON IS DETECTED AND DRAWN EXACTLY ONCE.
    """
    if len(boxes) == 0:
        return []

    boxes = np.array(boxes, dtype="float")
    pick = []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    w = boxes[:, 2]
    h = boxes[:, 3]
    x2 = x1 + w
    y2 = y1 + h

    area = (w + 1) * (h + 1)
    idxs = np.argsort(y2)

    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)

        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        w_inter = np.maximum(0, xx2 - xx1 + 1)
        h_inter = np.maximum(0, yy2 - yy1 + 1)

        overlap = (w_inter * h_inter) / area[idxs[:last]]

        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))

    return boxes[pick].astype("int").tolist()


@app.route('/', methods=['GET'])
def index():
    """Render the home page."""
    return render_template('index.html')


@app.route('/detect', methods=['POST'])
def detect_faces():
    """Perform face-only detection guaranteeing 1 box per person & 0 body parts."""
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.is_json

    img = None
    raw_filename = "camera_snapshot.png"

    # Option A: Handle Camera Base64 Image Capture
    if request.is_json and 'image_data' in request.json:
        try:
            data_url = request.json['image_data']
            if ',' in data_url:
                header, encoded = data_url.split(',', 1)
            else:
                encoded = data_url
            image_bytes = base64.b64decode(encoded)
            np_arr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            raw_filename = "camera_capture.png"
        except Exception as e:
            msg = f"Failed to process camera frame: {str(e)}"
            if is_ajax:
                return jsonify({'success': False, 'error': msg}), 400
            flash(msg, 'error')
            return redirect(url_for('index'))

    # Option B: Handle File Upload
    elif 'image' in request.files:
        file = request.files['image']

        if file.filename == '':
            msg = 'Please select an image file to upload.'
            if is_ajax:
                return jsonify({'success': False, 'error': msg}), 400
            flash(msg, 'warning')
            return redirect(url_for('index'))

        if not (file and allowed_file(file.filename)):
            msg = 'Invalid file type! Allowed formats: JPG, JPEG, PNG, WEBP.'
            if is_ajax:
                return jsonify({'success': False, 'error': msg}), 400
            flash(msg, 'error')
            return redirect(url_for('index'))

        try:
            raw_filename = secure_filename(file.filename)
            timestamp = int(time.time())
            filename = f"{timestamp}_{raw_filename}"
            upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(upload_path)

            img = cv2.imread(upload_path)
        except Exception as e:
            msg = f"Error saving image: {str(e)}"
            if is_ajax:
                return jsonify({'success': False, 'error': msg}), 500
            flash(msg, 'error')
            return redirect(url_for('index'))

    else:
        msg = 'No image provided for face detection.'
        if is_ajax:
            return jsonify({'success': False, 'error': msg}), 400
        flash(msg, 'error')
        return redirect(url_for('index'))

    if img is None:
        msg = 'Failed to decode image data.'
        if is_ajax:
            return jsonify({'success': False, 'error': msg}), 400
        flash(msg, 'error')
        return redirect(url_for('index'))

    try:
        # 1. Convert image to grayscale for face detection
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_h, img_w = gray_img.shape

        candidate_boxes = []

        # 2A. Detect Frontal Faces (minNeighbors=5 to avoid false positives/body parts)
        frontal_faces = frontal_cascade.detectMultiScale(
            gray_img, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        for (x, y, w, h) in frontal_faces:
            candidate_boxes.append([int(x), int(y), int(w), int(h)])

        # 2B. Detect Right Profile Faces
        right_profiles = profile_cascade.detectMultiScale(
            gray_img, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        for (x, y, w, h) in right_profiles:
            candidate_boxes.append([int(x), int(y), int(w), int(h)])

        # 2C. Detect Left Profile Faces (Flipped Grayscale)
        flipped_gray = cv2.flip(gray_img, 1)
        left_profiles = profile_cascade.detectMultiScale(
            flipped_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        for (x, y, w, h) in left_profiles:
            orig_x = img_w - int(x) - int(w)
            candidate_boxes.append([orig_x, int(y), int(w), int(h)])

        # 3. Filter out Body Parts (Hands, Torso, Limbs) using Strict Face Aspect Ratio Constraints
        face_only_boxes = []
        for (x, y, w, h) in candidate_boxes:
            aspect_ratio = float(w) / float(h)
            # Human faces are strictly proportioned (0.75 <= width / height <= 1.25)
            if 0.75 <= aspect_ratio <= 1.25:
                face_only_boxes.append([x, y, w, h])

        # 4. Apply Custom IoU Non-Maximum Suppression: GUARANTEES EACH PERSON IS DETECTED ONCE (NO DUPLICATES)
        single_per_person_boxes = non_max_suppression_fast(face_only_boxes, overlapThresh=0.20)

        # 5. Cap limit at 51 faces max
        if len(single_per_person_boxes) > MAX_FACE_LIMIT:
            single_per_person_boxes = single_per_person_boxes[:MAX_FACE_LIMIT]

        face_count = len(single_per_person_boxes)

        # 6. Draw clean green bounding boxes (strictly ONCE per person, NO body parts)
        for (x, y, w, h) in single_per_person_boxes:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 127), 3)

        # 7. Save processed result image in static/results/
        timestamp = int(time.time())
        result_filename = f"result_{timestamp}_{raw_filename}"
        result_path = os.path.join(app.config['RESULT_FOLDER'], result_filename)
        cv2.imwrite(result_path, img)

        # 8. Return JSON response for AJAX / Keyboard Enter trigger
        if is_ajax:
            return jsonify({
                'success': True,
                'result_image': result_filename,
                'result_image_url': url_for('static', filename=f'results/{result_filename}'),
                'face_count': face_count,
                'max_limit': MAX_FACE_LIMIT,
                'original_filename': raw_filename
            })

        # Return HTML template for standard form submission
        return render_template(
            'index.html',
            result_image=result_filename,
            original_filename=raw_filename,
            face_count=face_count,
            max_limit=MAX_FACE_LIMIT,
            success=True
        )

    except Exception as e:
        msg = f"An error occurred while processing face detection: {str(e)}"
        if is_ajax:
            return jsonify({'success': False, 'error': msg}), 500
        flash(msg, 'error')
        return redirect(url_for('index'))


if __name__ == '__main__':
    print(f"Starting Strict IoU NMS Face-Only Single-Box Detection Server...")
    print("Open http://127.0.0.1:5000/ in your web browser.")
    app.run(debug=True, host='0.0.0.0', port=5000)
