# backend/tracking.py
"""
tracking.py

Contains:
1. CentroidTracker (default simple tracker)
2. SORTTracker (optional advanced tracking)
"""

import numpy as np
from scipy.optimize import linear_sum_assignment  # Hungarian Algorithm


# ============================================================
# 1. CENTROID TRACKER (Simple & Reliable)
# ============================================================

class CentroidTracker:
    def __init__(self, maxDisappeared=20):
        self.nextObjectID = 0
        self.objects = {}           # object_id -> (cX, cY)
        self.disappeared = {}       # object_id -> count
        self.maxDisappeared = maxDisappeared

    def register(self, centroid):
        """Register a new object."""
        self.objects[self.nextObjectID] = centroid
        self.disappeared[self.nextObjectID] = 0
        self.nextObjectID += 1

    def deregister(self, objectID):
        """Deregister object that disappeared too long."""
        del self.objects[objectID]
        del self.disappeared[objectID]

    def update(self, rects):
        """
        rects: list of (left, top, right, bottom)
        Returns tracked objects: dict object_id -> (cX, cY)
        """

        # No detection → mark disappearances
        if len(rects) == 0:
            to_delete = []
            for objectID in list(self.disappeared.keys()):
                self.disappeared[objectID] += 1

                if self.disappeared[objectID] > self.maxDisappeared:
                    to_delete.append(objectID)

            for objectID in to_delete:
                self.deregister(objectID)

            return self.objects

        # Compute centroids for new detections
        inputCentroids = np.zeros((len(rects), 2), dtype="int")

        for i, (l, t, r, b) in enumerate(rects):
            cX = int((l + r) / 2.0)
            cY = int((t + b) / 2.0)
            inputCentroids[i] = (cX, cY)

        # If no existing objects → register all
        if len(self.objects) == 0:
            for i in range(len(inputCentroids)):
                self.register(inputCentroids[i])
            return self.objects

        # Match existing objects to new detections
        objectIDs = list(self.objects.keys())
        objectCentroids = list(self.objects.values())

        # Compute distance matrix
        D = np.linalg.norm(
            np.array(objectCentroids)[:, None] - np.array(inputCentroids)[None, :],
            axis=2
        )

        # Hungarian algorithm (optimal assignment)
        rows, cols = linear_sum_assignment(D)

        usedRows = set()
        usedCols = set()

        # Update matched object centroids
        for row, col in zip(rows, cols):
            objectID = objectIDs[row]
            self.objects[objectID] = inputCentroids[col]
            self.disappeared[objectID] = 0

            usedRows.add(row)
            usedCols.add(col)

        # Unmatched existing objects → mark disappearances
        for row in set(range(D.shape[0])) - usedRows:
            objectID = objectIDs[row]
            self.disappeared[objectID] += 1

            if self.disappeared[objectID] > self.maxDisappeared:
                self.deregister(objectID)

        # Unmatched new detections → register
        for col in set(range(D.shape[1])) - usedCols:
            self.register(inputCentroids[col])

        return self.objects


# ============================================================
# 2. SORT TRACKER (OPTIONAL ADVANCED TRACKING)
# ============================================================

class KalmanBoxTracker:
    """
    Basic Kalman filter implementation for tracking bounding boxes.
    Used by SORTTracker.
    """

    count = 0

    def __init__(self, bbox):
        """
        bbox: (x1, y1, x2, y2)
        """
        # State is: [x, y, s, r, vx, vy, vs]
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        x = x1 + w / 2
        y = y1 + h / 2
        s = w * h
        r = w / h

        # State vector
        self.state = np.array([x, y, s, r, 0, 0, 0], dtype=float)

        # Covariance matrix (uncertainty)
        self.P = np.eye(7) * 10

        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.time_since_update = 0

    def predict(self):
        """Apply simple motion model."""
        # state: x, y, s, r, vx, vy, vs
        self.state[0] += self.state[4]
        self.state[1] += self.state[5]
        self.state[2] += self.state[6]

        self.time_since_update += 1
        return self.state_to_bbox()

    def update(self, bbox):
        """Update Kalman filter with new detection."""
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1

        # observed state
        x = x1 + w / 2
        y = y1 + h / 2
        s = w * h
        r = w / h

        Z = np.array([x, y, s, r])
        self.state[:4] = Z
        self.time_since_update = 0

    def state_to_bbox(self):
        """Convert KF state to bounding box."""
        x, y, s, r = self.state[:4]
        w = np.sqrt(s * r)
        h = s / w
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return [int(x1), int(y1), int(x2), int(y2)]


class SORTTracker:
    """
    Full SORT tracking algorithm.
    """

    def __init__(self, max_age=10, min_hits=3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.trackers = []
        self.frame_count = 0

    def update(self, dets):
        """
        dets: list of (l, t, r, bm)
        Returns dict id -> bbox
        """

        self.frame_count += 1
        updated_trackers = []

        # Predict new positions
        predicted_boxes = []
        for t in self.trackers:
            pred = t.predict()
            predicted_boxes.append(pred)

        # Match predicted boxes with detections
        if len(predicted_boxes) > 0 and len(dets) > 0:
            D = np.zeros((len(predicted_boxes), len(dets)), dtype=float)

            for i, p in enumerate(predicted_boxes):
                for j, d in enumerate(dets):
                    D[i, j] = np.linalg.norm(
                        [p[0] - d[0], p[1] - d[1]]
                    )

            rows, cols = linear_sum_assignment(D)
            matched = set()

            for r, c in zip(rows, cols):
                self.trackers[r].update(dets[c])
                matched.add((r, c))

        else:
            matched = set()

        # Add new trackers for unmatched detections
        for j, det in enumerate(dets):
            if all(j != m[1] for m in matched):
                self.trackers.append(KalmanBoxTracker(det))

        # Collect active trackers
        results = {}
        final_trackers = []
        for t in self.trackers:
            if t.time_since_update <= self.max_age:
                results[t.id] = t.state_to_bbox()
                final_trackers.append(t)

        self.trackers = final_trackers
        return results


# ============================================================
# End
# ============================================================

if __name__ == "__main__":
    # quick test
    ct = CentroidTracker()
    boxes = [(10, 10, 50, 50), (200, 200, 250, 250)]
    print("Test:", ct.update(boxes))
