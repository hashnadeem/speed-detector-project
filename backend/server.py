import base64
import math
import threading
import time
from collections import deque

import cv2
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

state_lock  = threading.Lock()
speed_lock  = threading.Lock()
bg_lock     = threading.Lock()

MIN_CONTOUR_AREA    = 400
MIN_MERGED_AREA     = 600
MERGE_DIST_PX       = 80
MAX_OVERLAY_OBJECTS = 2

bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=200, varThreshold=16, detectShadows=False
)

state = {
    "calibration": None,
    "frame_count": 0,
    "recent_logs": deque(maxlen=10),
}

speed_data = {}


class SimpleTracker:
    def __init__(self, max_lost=10, max_distance=200):
        self.next_id      = 0
        self.objects      = {}
        self.max_lost     = max_lost
        self.max_distance = max_distance

    def update(self, detections):
        removed_ids = []
        if not detections:
            for oid in list(self.objects.keys()):
                self.objects[oid]["lost"] += 1
                if self.objects[oid]["lost"] > self.max_lost:
                    removed_ids.append(oid)
                    del self.objects[oid]
            return self._pack(), removed_ids

        det_centroids = [d["centroid"] for d in detections]

        if not self.objects:
            for d in detections:
                self.objects[self.next_id] = {
                    "centroid": d["centroid"], "bbox": d["bbox"],
                    "class": d["class"], "lost": 0,
                }
                self.next_id += 1
            return self._pack(), removed_ids

        obj_ids       = list(self.objects.keys())
        obj_centroids = [self.objects[i]["centroid"] for i in obj_ids]

        cost = np.zeros((len(obj_centroids), len(det_centroids)), dtype=np.float32)
        for i, oc in enumerate(obj_centroids):
            for j, dc in enumerate(det_centroids):
                cost[i, j] = np.linalg.norm(np.array(oc) - np.array(dc))

        matched_o, matched_d = set(), set()
        while cost.size > 0:
            i, j = np.unravel_index(np.argmin(cost), cost.shape)
            if cost[i, j] > self.max_distance:
                break
            if i not in matched_o and j not in matched_d:
                oid = obj_ids[i]
                self.objects[oid].update({
                    "centroid": det_centroids[j],
                    "bbox":     detections[j]["bbox"],
                    "lost":     0,
                })
                matched_o.add(i); matched_d.add(j)
            cost[i, :] = 1e9; cost[:, j] = 1e9

        for i, oid in enumerate(obj_ids):
            if i not in matched_o:
                self.objects[oid]["lost"] += 1

        for oid in list(self.objects.keys()):
            if self.objects[oid]["lost"] > self.max_lost:
                removed_ids.append(oid)
                del self.objects[oid]

        for j, d in enumerate(detections):
            if j not in matched_d:
                self.objects[self.next_id] = {
                    "centroid": d["centroid"], "bbox": d["bbox"],
                    "class": d["class"], "lost": 0,
                }
                self.next_id += 1

        return self._pack(), removed_ids

    def _pack(self):
        return [
            {"id": oid, "centroid": obj["centroid"], "bbox": obj["bbox"],
             "class": obj["class"], "lost": obj["lost"]}
            for oid, obj in self.objects.items()
        ]


tracker = SimpleTracker(max_lost=10, max_distance=200)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def pixel_to_world(pt, H):
    p = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    w = H @ p
    if abs(w[2]) < 1e-9:
        return (0.0, 0.0)
    return (w[0] / w[2], w[1] / w[2])


def build_homography(image_pts, real_w_m, real_h_m):
    src = np.array(image_pts, dtype=np.float32)
    dst = np.array([
        [0,        0       ],
        [real_w_m, 0       ],
        [real_w_m, real_h_m],
        [0,        real_h_m],
    ], dtype=np.float32)
    H, _ = cv2.findHomography(src, dst)
    return H


def _flush_crossing(oid):
    with speed_lock:
        rec = speed_data.get(oid)
        if rec is None:
            return
        if rec.get("flushed"):
            return
        rec["flushed"] = True
        peak   = rec.get("peak")
        stable = rec.get("stable", 0)

    if peak is None or peak < 1.0 or stable < 3:
        return
    with state_lock:
        state["recent_logs"].appendleft({
            "id":        oid,
            "speed_kmh": round(peak, 1),
            "time":      time.strftime("%H:%M:%S"),
        })


def calc_speed(oid, centroid, H):
    now       = time.time()
    world_pos = pixel_to_world(centroid, H)

    with speed_lock:
        if oid not in speed_data:
            speed_data[oid] = {
                "prev_world": world_pos,
                "prev_t":     now,
                "speed":      None,
                "stable":     0,
                "peak":       None,
                "flushed":    False,
            }
            return None

        rec      = speed_data[oid]
        wx, wy   = world_pos
        pwx, pwy = rec["prev_world"]
        dist_m   = math.hypot(wx - pwx, wy - pwy)
        dt       = now - rec["prev_t"]

        rec["prev_world"] = world_pos
        rec["prev_t"]     = now

        if dt <= 1e-3 or dist_m < 0.005:
            return rec["speed"]

        raw_kmh = (dist_m / dt) * 3.6
        if raw_kmh > 220:
            return rec["speed"]

        if rec["speed"] is None:
            rec["speed"] = raw_kmh
        else:
            rec["speed"] = 0.75 * raw_kmh + 0.25 * rec["speed"]

        rec["stable"] += 1
        if rec["stable"] < 3:
            return None

        current = round(rec["speed"], 1)
        if rec["peak"] is None or current > rec["peak"]:
            rec["peak"] = current

        return current


def merge_overlapping_detections(dets):
    if len(dets) <= 1:
        return dets
    used   = [False] * len(dets)
    merged = []
    for i in range(len(dets)):
        if used[i]:
            continue
        group   = [dets[i]]
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j in range(len(dets)):
                if used[j]:
                    continue
                for member in group:
                    cx1, cy1 = member["centroid"]
                    cx2, cy2 = dets[j]["centroid"]
                    close   = math.hypot(cx1 - cx2, cy1 - cy2) < MERGE_DIST_PX
                    b1, b2  = member["bbox"], dets[j]["bbox"]
                    overlap = (b1[0] < b2[2] and b1[2] > b2[0] and
                               b1[1] < b2[3] and b1[3] > b2[1])
                    if close or overlap:
                        group.append(dets[j]); used[j] = True
                        changed = True; break
        x1 = min(g["bbox"][0] for g in group)
        y1 = min(g["bbox"][1] for g in group)
        x2 = max(g["bbox"][2] for g in group)
        y2 = max(g["bbox"][3] for g in group)
        if (x2 - x1) * (y2 - y1) < MIN_MERGED_AREA:
            continue
        merged.append({
            "centroid": ((x1 + x2) // 2, y2),
            "bbox":     [x1, y1, x2, y2],
            "class":    "moving_object",
        })
    return merged


def extract_motion(frame):
    with bg_lock:
        fg = bg_subtractor.apply(frame)
    _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg  = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  k3, iterations=1)
    fg  = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k5, iterations=2)
    fg  = cv2.dilate(fg, k5, iterations=2)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for c in contours:
        if cv2.contourArea(c) < MIN_CONTOUR_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 10 or h < 10:
            continue
        dets.append({
            "centroid": (x + w // 2, y + h),
            "bbox":     [x, y, x + w, y + h],
            "class":    "moving_object",
        })
    return merge_overlapping_detections(dets)


@app.route("/calibrate", methods=["POST"])
def calibrate():
    data = request.json or {}
    if not all(k in data for k in ("points", "real_width_m", "real_height_m")):
        return jsonify({"error": "missing fields"}), 400

    pts = data["points"]
    if len(pts) != 4:
        return jsonify({"error": "exactly 4 points required"}), 400

    real_w = float(data["real_width_m"])
    real_h = float(data["real_height_m"])
    if real_w <= 0 or real_h <= 0:
        return jsonify({"error": "invalid dimensions"}), 400

    image_pts = [(float(p[0]), float(p[1])) for p in pts]
    H = build_homography(image_pts, real_w, real_h)
    if H is None:
        return jsonify({"error": "homography failed — check points"}), 400

    with state_lock:
        state["calibration"] = {
            "points":        image_pts,
            "real_width_m":  real_w,
            "real_height_m": real_h,
            "homography":    H.tolist(),
        }
        state["recent_logs"].clear()
        state["frame_count"] = 0

    global tracker, speed_data, bg_subtractor
    tracker = SimpleTracker(max_lost=10, max_distance=200)
    with speed_lock:
        speed_data = {}
    with bg_lock:
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=16, detectShadows=False)

    return jsonify({"status": "ok", "calibration": state["calibration"]})


@app.route("/process_frame", methods=["POST"])
def process_frame():
    data = request.json or {}
    f = data.get("frame")
    if not f:
        return jsonify({"error": "frame missing"}), 400
    arr   = np.frombuffer(base64.b64decode(f), np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "decode failed"}), 400

    h, w   = frame.shape[:2]
    dets   = extract_motion(frame)
    tracked, removed_ids = tracker.update(dets)

    with state_lock:
        calib = state["calibration"]
        state["frame_count"] += 1
        fc = state["frame_count"]

    for oid in removed_ids:
        _flush_crossing(oid)

    H = np.array(calib["homography"], dtype=np.float64) if calib else None

    out = []
    for obj in tracked:
        spd = None
        if H is not None:
            spd = calc_speed(obj["id"], obj["centroid"], H)

        area = ((obj["bbox"][2] - obj["bbox"][0]) *
                (obj["bbox"][3] - obj["bbox"][1]))
        out.append({
            "id":        obj["id"],
            "bbox":      obj["bbox"],
            "centroid":  list(obj["centroid"]),
            "class":     obj["class"],
            "speed_kmh": spd,
            "area":      area,
        })

    out.sort(key=lambda x: x["area"], reverse=True)
    out = out[:MAX_OVERLAY_OBJECTS]

    with state_lock:
        logs = list(state["recent_logs"])

    return jsonify({
        "objects":     out,
        "frame_w":     w,
        "frame_h":     h,
        "frame_count": fc,
        "calibration": calib,
        "recent_logs": logs,
    })


@app.route("/reset", methods=["POST"])
def reset():
    global tracker, speed_data, bg_subtractor
    with state_lock:
        state["calibration"] = None
        state["frame_count"] = 0
        state["recent_logs"].clear()
    tracker = SimpleTracker(max_lost=10, max_distance=200)
    with speed_lock:
        speed_data = {}
    with bg_lock:
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=16, detectShadows=False)
    return jsonify({"status": "reset"})


@app.route("/ping")
def ping():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)