# backend/face_recognition.py
import cv2
import os
import uuid
import numpy as np
from pathlib import Path
import face_recognition
from imutils.video import FPS

BASE_DIR = Path(__file__).resolve().parent
KNOWN_DIR = BASE_DIR / "known_faces"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)


# ----------------------------------------------------------------------
# SIMPLE CENTROID TRACKER
# ----------------------------------------------------------------------
class CentroidTracker:
    def __init__(self, maxDisappeared=20):
        self.nextID = 0
        self.objects = {}       # id -> centroid
        self.disappeared = {}   # id -> frames disappeared
        self.maxDisappeared = maxDisappeared

    def update(self, rects):
        # No detections → mark disappearances
        if len(rects) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.maxDisappeared:
                    del self.objects[oid]
                    del self.disappeared[oid]
            return self.objects

        inputCentroids = []

        for (left, top, right, bottom) in rects:
            cX = int((left + right) / 2.0)
            cY = int((top + bottom) / 2.0)
            inputCentroids.append((cX, cY))

        if len(self.objects) == 0:
            for centroid in inputCentroids:
                self.objects[self.nextID] = centroid
                self.disappeared[self.nextID] = 0
                self.nextID += 1

        else:
            objIDs = list(self.objects.keys())
            objCenters = list(self.objects.values())

            # distance matrix for mapping old → new
            D = np.linalg.norm(
                np.array(objCenters)[:, None] - np.array(inputCentroids)[None, :],
                axis=2
            )

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows = set()
            usedCols = set()

            for r, c in zip(rows, cols):
                if r in usedRows or c in usedCols:
                    continue
                objID = objIDs[r]
                self.objects[objID] = inputCentroids[c]
                self.disappeared[objID] = 0
                usedRows.add(r)
                usedCols.add(c)

            # new detections
            for i in range(len(inputCentroids)):
                if i not in usedCols:
                    self.objects[self.nextID] = inputCentroids[i]
                    self.disappeared[self.nextID] = 0
                    self.nextID += 1

            # disappeared objects
            for i in range(len(objCenters)):
                if i not in usedRows:
                    objID = objIDs[i]
                    self.disappeared[objID] += 1

                    if self.disappeared[objID] > self.maxDisappeared:
                        del self.objects[objID]
                        del self.disappeared[objID]

        return self.objects


# ----------------------------------------------------------------------
# LOAD ALL KNOWN FACES
# ----------------------------------------------------------------------
def load_known_faces():
    known_encodings = []
    known_names = []

    for file in KNOWN_DIR.iterdir():
        if file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        name = file.stem
        image = face_recognition.load_image_file(str(file))
        encs = face_recognition.face_encodings(image)

        if len(encs) > 0:
            known_encodings.append(encs[0])
            known_names.append(name)
            print(f"[INFO] Loaded known face: {name}")
        else:
            print(f"[WARN] No face found in {file}")

    return known_encodings, known_names


# ----------------------------------------------------------------------
# MAIN FUNCTION: PROCESS VIDEO
# ----------------------------------------------------------------------
def process_video(input_video_path: str):
    """Run face recognition on video and save output file."""
    input_video_path = Path(input_video_path)

    if not input_video_path.exists():
        raise FileNotFoundError(f"Video not found: {input_video_path}")

    # Load known faces
    known_encodings, known_names = load_known_faces()

    # Open video
    cap = cv2.VideoCapture(str(input_video_path))

    if not cap.isOpened():
        raise RuntimeError("Failed to open video file.")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS_RATE = cap.get(cv2.CAP_PROP_FPS)

    # Output video file
    out_name = f"processed_faces_{uuid.uuid4().hex}.mp4"
    output_path = OUTPUT_DIR / out_name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, FPS_RATE, (W, H))

    tracker = CentroidTracker()
    fps_counter = FPS().start()

    frame_count = 0

    print("[INFO] Starting face recognition...")
    print("[INFO] Processing:", input_video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = frame[:, :, ::-1]  # BGR → RGB
        small = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)

        # Detect faces
        boxes = face_recognition.face_locations(small, model="hog")
        encs = face_recognition.face_encodings(small, boxes)

        rects = []
        names = []

        for (top, right, bottom, left), enc in zip(boxes, encs):
            # scale back to original size
            top, right, bottom, left = top * 2, right * 2, bottom * 2, left * 2
            rects.append((left, top, right, bottom))

            matches = face_recognition.compare_faces(known_encodings, enc, tolerance=0.5)
            name = "Unknown"

            if True in matches:
                idx = matches.index(True)
                name = known_names[idx]

            names.append(name)

        tracked_objects = tracker.update(rects)

        # Draw bounding boxes
        for i, rect in enumerate(rects):
            (left, top, right, bottom) = rect
            name = names[i]

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(
                frame,
                name,
                (left, top - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        out.write(frame)
        frame_count += 1
        fps_counter.update()

    fps_counter.stop()
    cap.release()
    out.release()

    print(f"[INFO] DONE. Output saved at: {output_path}")

    return {
        "processed_path": str(output_path),
        "frames": frame_count,
        "fps": fps_counter.fps(),
    }


# ----------------------------------------------------------------------
# FOR DIRECT RUN TESTING
# ----------------------------------------------------------------------
if __name__ == "__main__":
    test_video = BASE_DIR / "input" / "input_video.mp4"
    print(process_video(str(test_video)))
