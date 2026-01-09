import cv2
import numpy as np
import os
import pandas as pd
from datetime import datetime
import mediapipe as mp
from numpy.linalg import norm

from keras_facenet import FaceNet
embedder = FaceNet()

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ================= PATHS =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(BASE_DIR, "Images_Attendance")
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_detector.tflite")
ATT_FILE = os.path.join(BASE_DIR, "Attendance.csv")

# ================= CONFIG =================
GLOBAL_THRESHOLD = 0.75
STABILITY_FRAMES = 7

# ================= UTILS =================
def cosine_distance(a, b):
    return 1 - np.dot(a, b) / (norm(a) * norm(b))

# ================= ATTENDANCE =================
def mark_attendance(name):
    if not os.path.exists(ATT_FILE):
        df = pd.DataFrame(columns=["Name", "Time"])
    else:
        df = pd.read_csv(ATT_FILE)
        if list(df.columns) != ["Name", "Time"]:
            df = pd.DataFrame(columns=["Name", "Time"])

    if name not in df["Name"].values:
        now = datetime.now().strftime("%H:%M:%S")
        df.loc[len(df)] = [name, now]
        df.to_csv(ATT_FILE, index=False)
        print(f"[ATTENDANCE] {name} marked")

# ================= LOAD KNOWN FACES =================
def load_known_faces(base_path):
    known = {}

    for person in os.listdir(base_path):
        person_dir = os.path.join(base_path, person)
        if not os.path.isdir(person_dir):
            continue

        embeddings = []

        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (160, 160))
            rgb = rgb.astype("float32")

            emb = embedder.embeddings([rgb])[0]
            embeddings.append(emb)

        if len(embeddings) >= 2:
            known[person] = embeddings
            print(f"[INFO] Loaded {len(embeddings)} images for {person}")

    return known

known_faces = load_known_faces(IMG_DIR)
print("[INFO] Users:", list(known_faces.keys()))


# ================= FACE DETECTOR =================
options = vision.FaceDetectorOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO
)
detector = vision.FaceDetector.create_from_options(options)

# ================= WEBCAM =================
cap = cv2.VideoCapture(0)
frame_id = 0
recent_predictions = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect_for_video(mp_image, frame_id)
    frame_id += 1

    if result.detections:
        for det in result.detections:
            bbox = det.bounding_box
            x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

            H, W, _ = rgb.shape
            pad = 20

            x1 = max(0, x + pad)
            y1 = max(0, y + pad)
            x2 = min(W, x + w - pad)
            y2 = min(H, y + h - pad)

            face = rgb[y1:y2, x1:x2]
            if face.size == 0:
                continue

            face = cv2.resize(face, (160, 160))
            face = face.astype("float32")

            face_emb = embedder.embeddings([face])[0]

            best_person = "Unknown"
            best_dist = float("inf")
            second_best = float("inf")

            for person, emb_list in known_faces.items():
                for ref in emb_list:
                    d = cosine_distance(face_emb, ref)
                    if d < best_dist:
                        second_best = best_dist
                        best_dist = d
                        best_person = person
                    elif d < second_best:
                        second_best = d

            print(f"[LIVE] Best={best_person} {best_dist:.3f} | 2nd={second_best:.3f}")

            if best_dist < GLOBAL_THRESHOLD and (second_best - best_dist) > 0.08:
                name = best_person
            else:
                name = "Unknown"

            # ---- STABILITY FILTER (FIXED INDENTATION) ----
            recent_predictions.append(name)
            if len(recent_predictions) > STABILITY_FRAMES:
                recent_predictions.pop(0)

            valid_names = [n for n in recent_predictions if n != "Unknown"]

            if valid_names:
                name = max(set(valid_names), key=valid_names.count)
            else:
                name = "Unknown"

            if name != "Unknown":
                mark_attendance(name)

            # ---- DRAW ----
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                name,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

    cv2.imshow("Attendance System (FINAL)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
