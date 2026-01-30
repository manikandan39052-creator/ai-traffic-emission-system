# (Full script — updated for two-wheeler detection + lower bike emission)

import threading
import time
import math
import os
from collections import OrderedDict, defaultdict
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import csv

# YOLO import
try:
    from ultralytics import YOLO
except Exception as e:
    raise ImportError("ultralytics package missing. Install: pip install ultralytics")

# -----------------------
# CONFIGURATION
# -----------------------
YOLO_MODEL = "yolov8n.pt"
YOLO_CONF = 0.35
YOLO_IOU = 0.45

# NOTE: include both 'motorcycle' and 'motorbike' names since different models/versions use different spellings
VEHICLE_CLASSES = {"car", "motorbike", "motorcycle", "bus", "truck", "bicycle"}
CLASS_MAP = {
    "car": "Car",
    "motorbike": "Bike",
    "motorcycle": "Bike",   # YOLOv8/COCO usually uses 'motorcycle'
    "bicycle": "Bike",
    "bus": "Bus",
    "truck": "Truck"
}

TRAFFIC_THRESHOLDS = {"LOW": 5, "MEDIUM": 15}
GREEN_DURATIONS = {"LOW": 20, "MEDIUM": 40, "HIGH": 70}

# Default emission fallback (g CO2 per second) - demo approximations
# Reduced Bike emission to reflect lower 2-wheeler idling emissions as requested
DEFAULT_EMISSION_G_PER_SEC = {"Car": 0.28, "Bike": 0.05, "Bus": 1.10, "Truck": 1.40}

BASELINE_RED = 60

MAX_DISAPPEARED = 8
DISTANCE_THRESHOLD = 80

YOLO_LOCK = threading.Lock()
YOLO_MODEL_OBJ = None

GUI_REFRESH_MS = 200

# Paths for optional model DB
MODEL_IMAGES_DIR = "model_db_images"        # folder with reference images named <model_name>.jpg
MODEL_CSV_PATH = "vehicle_model_db.csv"     # optional CSV to map model_name -> co2_idle_g_per_sec

# ORB matching parameters
ORB_MAX_FEATURES = 500
ORB_GOOD_MATCH_RATIO = 0.12   # demo threshold; adjust by testing

# -----------------------
# UTIL: YOLO loader
# -----------------------
def get_yolo_model():
    global YOLO_MODEL_OBJ
    if YOLO_MODEL_OBJ is None:
        print("[INFO] Loading YOLO model (may download weights)...")
        YOLO_MODEL_OBJ = YOLO(YOLO_MODEL)
    return YOLO_MODEL_OBJ

# -----------------------
# MODEL DB (image-based) LOADER
# -----------------------
class ModelImageDB:
    """
    Build ORB descriptors for reference model images.
    Reference images should be placed in MODEL_IMAGES_DIR with filename <model_name>.<ext>
    """
    def __init__(self, images_dir=MODEL_IMAGES_DIR):
        self.images_dir = images_dir
        self.orb = cv2.ORB_create(nfeatures=ORB_MAX_FEATURES)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.db = {}  # model_name -> {kp,des,image_path}
        if os.path.isdir(images_dir):
            self._build_db()
        else:
            print(f"[INFO] Model images folder '{images_dir}' not found. Skipping model-image DB.")

    def _build_db(self):
        for fname in os.listdir(self.images_dir):
            path = os.path.join(self.images_dir, fname)
            if not os.path.isfile(path):
                continue
            name, ext = os.path.splitext(fname)
            try:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                kp, des = self.orb.detectAndCompute(img, None)
                if des is None:
                    continue
                self.db[name] = {"kp": kp, "des": des, "path": path}
                print(f"[MODELDB] Loaded reference: {name}")
            except Exception as e:
                print(f"[MODELDB] Error loading {path}: {e}")

    def predict(self, crop_bgr):
        """
        Predict model name by ORB matching. Returns (model_name, score) or (None,0).
        Score is fraction of good matches relative to reference keypoints.
        """
        if len(self.db) == 0:
            return None, 0.0
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        kp2, des2 = self.orb.detectAndCompute(gray, None)
        if des2 is None:
            return None, 0.0
        best_name = None
        best_score = 0.0
        for name, entry in self.db.items():
            des1 = entry["des"]
            # knn match
            try:
                matches = self.matcher.knnMatch(des1, des2, k=2)
            except Exception:
                continue
            # ratio test
            good = []
            for m_n in matches:
                if len(m_n) < 2:
                    continue
                m, n = m_n
                if m.distance < 0.75 * n.distance:
                    good.append(m)
            # score: good matches / number of ref keypoints (or 1 to avoid div0)
            denom = max(1, len(entry["kp"]))
            score = len(good) / denom
            if score > best_score:
                best_score = score
                best_name = name
        if best_score >= ORB_GOOD_MATCH_RATIO:
            return best_name, best_score
        return None, best_score

# -----------------------
# CSV MODEL DB LOADER
# -----------------------
def load_model_csv(csv_path=MODEL_CSV_PATH):
    """
    CSV columns: model_name,vehicle_type,co2_idle_g_per_sec
    Returns dict model_name -> data
    """
    db = {}
    if not os.path.isfile(csv_path):
        print(f"[INFO] Model CSV '{csv_path}' not found. Skipping CSV DB.")
        return db
    try:
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("model_name") or row.get("model") or row.get("name")
                if not name:
                    continue
                typ = row.get("vehicle_type", "Car")
                val = row.get("co2_idle_g_per_sec")
                try:
                    valf = float(val)
                except:
                    valf = None
                db[name] = {"vehicle_type": typ, "co2_idle_g_per_sec": valf}
        print(f"[INFO] Loaded model CSV DB with {len(db)} entries from '{csv_path}'")
    except Exception as e:
        print(f"[ERROR] Loading model CSV: {e}")
    return db

# -----------------------
# SIMPLE CENTROID TRACKER (no change)
# -----------------------
class CentroidTracker:
    def __init__(self, max_disappeared=MAX_DISAPPEARED, dist_threshold=DISTANCE_THRESHOLD):
        self.nextObjectID = 0
        self.objects = OrderedDict()
        self.bboxes = OrderedDict()
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.dist_threshold = dist_threshold
        self.labels = {}
        self.idle_start = {}
        self.total_idle = defaultdict(float)

    def register(self, centroid, bbox, label):
        self.objects[self.nextObjectID] = centroid
        self.bboxes[self.nextObjectID] = bbox
        self.disappeared[self.nextObjectID] = 0
        self.labels[self.nextObjectID] = label
        self.nextObjectID += 1

    def deregister(self, objectID):
        if objectID in self.objects: del self.objects[objectID]
        if objectID in self.bboxes: del self.bboxes[objectID]
        if objectID in self.disappeared: del self.disappeared[objectID]
        if objectID in self.labels: del self.labels[objectID]
        if objectID in self.idle_start:
            start = self.idle_start.pop(objectID)
            self.total_idle[objectID] += time.time() - start

    def update(self, detections):
        if len(detections) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self._snapshot()

        input_centroids = []
        input_bboxes = []
        input_labels = []
        for d in detections:
            x1,y1,x2,y2 = d['bbox']
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            input_centroids.append((cX, cY))
            input_bboxes.append((x1,y1,x2,y2))
            input_labels.append(d['label'])

        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i], input_bboxes[i], input_labels[i])
        else:
            objectIDs = list(self.objects.keys())
            objectCentroids = list(self.objects.values())
            D = np.zeros((len(objectCentroids), len(input_centroids)), dtype=float)
            for i, oc in enumerate(objectCentroids):
                for j, ic in enumerate(input_centroids):
                    D[i, j] = math.hypot(oc[0] - ic[0], oc[1] - ic[1])

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            usedRows, usedCols = set(), set()
            for (row, col) in zip(rows, cols):
                if row in usedRows or col in usedCols:
                    continue
                if D[row, col] > self.dist_threshold:
                    continue
                objectID = objectIDs[row]
                self.objects[objectID] = input_centroids[col]
                self.bboxes[objectID] = input_bboxes[col]
                self.labels[objectID] = input_labels[col]
                self.disappeared[objectID] = 0
                usedRows.add(row)
                usedCols.add(col)

            unusedRows = set(range(0, D.shape[0])).difference(usedRows)
            for row in unusedRows:
                objectID = objectIDs[row]
                self.disappeared[objectID] += 1
                if self.disappeared[objectID] > self.max_disappeared:
                    self.deregister(objectID)

            unusedCols = set(range(0, D.shape[1])).difference(usedCols)
            for col in unusedCols:
                self.register(input_centroids[col], input_bboxes[col], input_labels[col])

        return self._snapshot()

    def _snapshot(self):
        out = {}
        for objectID in self.objects:
            out[objectID] = {
                "centroid": self.objects[objectID],
                "bbox": self.bboxes.get(objectID),
                "label": self.labels.get(objectID),
                "idle_start": self.idle_start.get(objectID, None),
                "total_idle": self.total_idle.get(objectID, 0.0)
            }
        return out

    def start_idling(self, objectID):
        if objectID not in self.idle_start:
            self.idle_start[objectID] = time.time()

    def stop_idling(self, objectID):
        if objectID in self.idle_start:
            start = self.idle_start.pop(objectID)
            self.total_idle[objectID] += time.time() - start

    def compute_and_collect_idle_cycle(self):
        per_label_seconds = defaultdict(float)
        now = time.time()
        for objectID in list(self.objects.keys()):
            if objectID in self.idle_start:
                start = self.idle_start.pop(objectID)
                elapsed = now - start
                self.total_idle[objectID] += elapsed
                label = self.labels.get(objectID, "Unknown")
                per_label_seconds[label] += elapsed
        return per_label_seconds

    def get_count(self):
        return len(self.objects)

# -----------------------
# CAMERA WORKER (modified for model prediction + emission accumulation)
# -----------------------
class CameraWorker(threading.Thread):
    def __init__(self, source, name="Camera", cam_id=None, model_img_db=None, model_csv_db=None):
        super().__init__(daemon=True)
        self.source = source
        self.name = name
        self.cam_id = cam_id if cam_id is not None else f"cam_{int(time.time()*1000)%10000}"
        self.vs = None
        self.running = True
        self.last_annotated = None
        self.lock = threading.Lock()
        self.detector = get_yolo_model()
        self.tracker = CentroidTracker()
        self.counts = defaultdict(int)
        self.total_unique = 0
        self.fps = 0.0
        self.cumulative_emission_g = 0.0  # grams CO2 accumulated by this camera
        self.model_img_db = model_img_db
        self.model_csv_db = model_csv_db or {}
        self.open_capture()
        self._last_time = time.time()

    def open_capture(self):
        try:
            src = int(self.source)
        except Exception:
            src = self.source
        self.vs = cv2.VideoCapture(src)
        if not self.vs.isOpened():
            print(f"[WARN] Camera {self.cam_id} cannot open source {self.source}")
            self.vs = None

    def _predict_model_for_crop(self, crop):
        """
        Try image-based model prediction first (ORB). If match, return model_name.
        """
        if self.model_img_db:
            try:
                name, score = self.model_img_db.predict(crop)
                if name:
                    return name, score
            except Exception as e:
                print(f"[MODEL PRED] Error ORB predict: {e}")
        return None, 0.0

    def _get_emission_rate_g_per_sec(self, vehicle_label, model_name=None):
        """
        Priority:
        1) If model_name and model_csv_db contains co2_idle_g_per_sec -> use it
        2) Else, use DEFAULT_EMISSION_G_PER_SEC based on vehicle_label
        """
        if model_name:
            entry = self.model_csv_db.get(model_name)
            if entry and entry.get("co2_idle_g_per_sec"):
                return float(entry["co2_idle_g_per_sec"])
        # fallback by vehicle_label
        return float(DEFAULT_EMISSION_G_PER_SEC.get(vehicle_label, 0.28))

    def run(self):
        while self.running:
            if self.vs is None or not self.vs.isOpened():
                self.open_capture()
                time.sleep(2)
                continue
            st = time.time()
            ret, frame = self.vs.read()
            if not ret or frame is None:
                if self.vs:
                    try: self.vs.release()
                    except: pass
                self.vs = None
                time.sleep(1)
                continue

            # dt for emission accumulation
            now = time.time()
            dt = max(1e-3, now - self._last_time)
            self._last_time = now

            # detection
            detections = []
            try:
                with YOLO_LOCK:
                    results = self.detector.predict(source=frame, conf=YOLO_CONF, iou=YOLO_IOU, imgsz=640, verbose=False)
                if results and len(results) > 0:
                    r = results[0]
                    boxes = getattr(r, 'boxes', None)
                    if boxes is not None and len(boxes) > 0:
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy()
                        cls_ids = boxes.cls.cpu().numpy().astype(int)
                        for b, c, cid in zip(xyxy, confs, cls_ids):
                            x1,y1,x2,y2 = map(int, b.tolist())
                            try:
                                model_names_map = self.detector.model.names
                                cls_name = model_names_map.get(cid, str(cid))
                            except Exception:
                                cls_name = str(cid)
                            # check against VEHICLE_CLASSES (now includes 'motorcycle')
                            if cls_name in VEHICLE_CLASSES:
                                label = CLASS_MAP.get(cls_name, cls_name)
                                detections.append({'bbox':(x1,y1,x2,y2), 'label':label, 'conf':float(c)})
            except Exception as e:
                print(f"[ERROR] Detection error on {self.cam_id}: {e}")

            # update tracker
            tracked = self.tracker.update(detections)
            self.counts = defaultdict(int)
            # for emission this frame sum
            frame_emission_g = 0.0

            for oid, info in tracked.items():
                lbl = info['label']
                self.counts[lbl] += 1
                # attempt model prediction only for Cars (limit compute)
                model_name = None
                if lbl == "Car":
                    bbox = info.get("bbox")
                    if bbox:
                        x1,y1,x2,y2 = bbox
                        # crop with margin and check bounds
                        h, w = frame.shape[:2]
                        pad = 5
                        x1c = max(0, x1-pad); y1c = max(0, y1-pad); x2c = min(w-1, x2+pad); y2c = min(h-1, y2+pad)
                        crop = frame[y1c:y2c, x1c:x2c]
                        if crop is not None and crop.size != 0:
                            mname, score = self._predict_model_for_crop(crop)
                            if mname:
                                model_name = mname
                # get emission rate (g/sec)
                erate = self._get_emission_rate_g_per_sec(lbl, model_name)
                # accumulate for this frame
                frame_emission_g += erate * dt

            # update cumulative emission
            self.cumulative_emission_g += frame_emission_g

            self.total_unique = self.tracker.get_count()

            # annotate frame with bbox, counts, and emission info
            annotated = frame.copy()
            for oid, info in tracked.items():
                bbox = info['bbox']
                lbl = info['label']
                if bbox is None:
                    continue
                x1,y1,x2,y2 = bbox
                cv2.rectangle(annotated, (x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(annotated, f"ID{oid} {lbl}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),1)
            cv2.putText(annotated, f"{self.name} ({self.cam_id})", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255),2)
            cv2.putText(annotated, f"Objs: {self.total_unique}", (10,45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200),1)
            y = 70
            for lbl, cnt in self.counts.items():
                cv2.putText(annotated, f"{lbl}: {cnt}", (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200),1)
                y += 18
            en = time.time()
            self.fps = 1.0 / (en - st + 1e-6)
            cv2.putText(annotated, f"FPS:{self.fps:.1f}", (10, y+4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200),1)
            # emission display (grams)
            cv2.putText(annotated, f"Emission(g): {self.cumulative_emission_g:.1f}", (10, y+24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,255),1)

            # store annotated frame
            with self.lock:
                self.last_annotated = annotated

            time.sleep(0.01)

    def get_image_for_gui(self, size=(480,270)):
        with self.lock:
            frame = None if self.last_annotated is None else self.last_annotated.copy()
        if frame is None:
            img = Image.new('RGB', size, (10,10,10))
            return ImageTk.PhotoImage(img)
        h, w = frame.shape[:2]
        target_w, target_h = size
        scale = min(target_w / w, target_h / h)
        nw, nh = int(w * scale), int(h * scale)
        frame_resized = cv2.resize(frame, (nw, nh))
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(frame_rgb)
        bg = Image.new('RGB', size, (18,18,20))
        bx = (target_w - nw) // 2
        by = (target_h - nh) // 2
        bg.paste(pil, (bx, by))
        return ImageTk.PhotoImage(bg)

    def stop(self):
        self.running = False
        if self.vs:
            try:
                self.vs.release()
            except:
                pass

# -----------------------
# SIGNAL CONTROLLER (unchanged)
# -----------------------
class SignalController:
    def __init__(self, roads):
        self.roads = list(roads)
        self.current_index = 0 if len(self.roads)>0 else None
        self.state = "GREEN"
        self.state_start = time.time()
        self.green_duration = GREEN_DURATIONS["LOW"]
        self.cumulative_emission = 0.0
        self.cumulative_baseline = 0.0

    def compute_level(self, count):
        if count <= TRAFFIC_THRESHOLDS["LOW"]:
            return "LOW"
        elif count <= TRAFFIC_THRESHOLDS["MEDIUM"]:
            return "MEDIUM"
        else:
            return "HIGH"

    def step(self, road_counts, tracker_by_road):
        now = time.time()
        if self.current_index is None or len(self.roads)==0:
            return None, "RED", 0, None
        current_road = self.roads[self.current_index]
        level = self.compute_level(road_counts.get(current_road, 0))
        self.green_duration = GREEN_DURATIONS[level]
        elapsed = now - self.state_start
        cycle_info = None
        if self.state == "GREEN":
            if elapsed >= self.green_duration:
                self.state = "RED"
                self.state_start = now
                cycle_info = {"transition":"GREEN->RED", "road":current_road, "level":level}
        else:
            next_index = (self.current_index + 1) % len(self.roads)
            next_road = self.roads[next_index]
            next_level = self.compute_level(road_counts.get(next_road, 0))
            next_green = GREEN_DURATIONS[next_level]
            if elapsed >= next_green:
                per_label_seconds = defaultdict(float)
                for trackers in tracker_by_road.get(current_road, []):
                    if trackers is None:
                        continue
                    per = trackers.compute_and_collect_idle_cycle()
                    for k,v in per.items():
                        per_label_seconds[k] += v
                emission_kg = 0.0
                baseline_kg = 0.0
                for label, sec in per_label_seconds.items():
                    rate = DEFAULT_EMISSION_G_PER_SEC.get(label, 0.28) / 1000.0  # convert g->kg/sec
                    emission_kg += rate * sec
                    baseline_kg += rate * (BASELINE_RED * (sec / max(sec,1e-6))) if sec>0 else 0.0
                self.cumulative_emission += emission_kg
                self.cumulative_baseline += baseline_kg
                reduction = max(0.0, baseline_kg - emission_kg)
                cycle_info = {"transition":"RED->GREEN", "road":current_road, "emission_kg":emission_kg, "baseline_kg":baseline_kg, "reduction_kg":reduction}
                self.current_index = next_index
                self.state = "GREEN"
                self.state_start = now
        if self.state == "GREEN":
            remaining = max(0.0, self.green_duration - (time.time() - self.state_start))
        else:
            next_index = (self.current_index + 1) % len(self.roads)
            next_road = self.roads[next_index]
            next_level = self.compute_level(road_counts.get(next_road, 0))
            opp_green = GREEN_DURATIONS[next_level]
            remaining = max(0.0, opp_green - (time.time() - self.state_start))
        return current_road, self.state, remaining, cycle_info

# -----------------------
# TRAFFIC MANAGER (modified to load model DBs and aggregate emissions)
# -----------------------
class TrafficManager:
    def __init__(self, model_images_dir=MODEL_IMAGES_DIR, model_csv_path=MODEL_CSV_PATH):
        self.intersections = OrderedDict()
        self.cameras = {}
        self.cam_map = {}
        self.lock = threading.Lock()
        # load model image DB (optional)
        self.model_img_db = ModelImageDB(model_images_dir) if os.path.isdir(model_images_dir) else None
        # load CSV model DB (optional)
        self.model_csv_db = load_model_csv(model_csv_path)

    def add_intersection(self, int_id, name, roads):
        with self.lock:
            if int_id in self.intersections:
                raise ValueError("Intersection exists")
            self.intersections[int_id] = {"name":name, "roads": {r: [] for r in roads}, "signal": SignalController(roads)}
            return int_id

    def remove_intersection(self, int_id):
        with self.lock:
            if int_id not in self.intersections:
                return
            roads = self.intersections[int_id]['roads']
            for road, cams in roads.items():
                for cam_id in cams:
                    self.remove_camera(cam_id)
            del self.intersections[int_id]

    def add_camera(self, int_id, road, source):
        with self.lock:
            if int_id not in self.intersections:
                raise ValueError("Intersection not found")
            cam_id = f"cam_{int(time.time()*1000)%100000}"
            cam_name = f"{self.intersections[int_id]['name']}-{road}"
            worker = CameraWorker(source=source, name=cam_name, cam_id=cam_id,
                                  model_img_db=self.model_img_db, model_csv_db=self.model_csv_db)
            worker.start()
            self.cameras[cam_id] = worker
            self.intersections[int_id]['roads'].setdefault(road, []).append(cam_id)
            self.cam_map[cam_id] = (int_id, road)
            return cam_id

    def remove_camera(self, cam_id):
        with self.lock:
            if cam_id in self.cameras:
                try:
                    self.cameras[cam_id].stop()
                except:
                    pass
                del self.cameras[cam_id]
            if cam_id in self.cam_map:
                int_id, road = self.cam_map.pop(cam_id)
                if int_id in self.intersections:
                    cams = self.intersections[int_id]['roads'].get(road, [])
                    if cam_id in cams:
                        cams.remove(cam_id)

    def get_dashboard_data(self):
        data = {"intersections": {}}
        with self.lock:
            for int_id, info in self.intersections.items():
                road_infos = {}
                busiest_road = None
                max_count = -1
                for road, cam_ids in info['roads'].items():
                    total_count = 0
                    label_counts = defaultdict(int)
                    total_emission_g = 0.0
                    for cid in cam_ids:
                        w = self.cameras.get(cid)
                        if not w:
                            continue
                        for lbl, cnt in w.counts.items():
                            label_counts[lbl] += cnt
                            total_count += cnt
                        # add camera cumulative emission
                        total_emission_g += getattr(w, "cumulative_emission_g", 0.0)
                    level = "LOW" if total_count <= TRAFFIC_THRESHOLDS["LOW"] else ("MEDIUM" if total_count <= TRAFFIC_THRESHOLDS["MEDIUM"] else "HIGH")
                    road_infos[road] = {"count": total_count, "labels": dict(label_counts), "level": level, "cams": list(cam_ids), "emission_g": total_emission_g}
                    if total_count > max_count:
                        max_count = total_count; busiest_road = road
                data["intersections"][int_id] = {"name": info['name'], "roads": road_infos, "busiest": busiest_road, "busiest_count": max_count}
        return data

# -----------------------
# TKINTER GUI (unchanged majorly, but shows emissions)
# -----------------------
class TrafficApp(tk.Tk):
    def __init__(self, manager: TrafficManager):
        super().__init__()
        self.title("Traffic Manager - Model-Aware (Sir)")
        self.geometry("1200x740")
        self.manager = manager

        self.bg = "#0f1720"
        self.panel = "#0b1220"
        self.accent = "#10b981"
        self.accent2 = "#7c3aed"
        self.text = "#d1d5db"
        self.warn = "#f59e0b"
        self.configure(bg=self.bg)

        self.left_frame = tk.Frame(self, bg=self.panel, width=360)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y)
        self.right_frame = tk.Frame(self, bg=self.bg)
        self.right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.bottom_frame = tk.Frame(self, bg=self.panel, height=140)
        self.bottom_frame.pack(side=tk.BOTTOM, fill=tk.X)

        self._build_left_controls()

        self.video_canvas = tk.Canvas(self.right_frame, bg=self.bg, highlightthickness=0)
        self.video_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.video_frame = tk.Frame(self.video_canvas, bg=self.bg)
        self.video_canvas.create_window((0,0), window=self.video_frame, anchor="nw")
        self.video_frame.bind("<Configure>", lambda e: self.video_canvas.configure(scrollregion=self.video_canvas.bbox("all")))

        self.log_text = tk.Text(self.bottom_frame, height=6, bg="#071029", fg=self.text)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.insert(tk.END, "Sir — App started. Use 'Add Intersection' to create a new intersection or use sample default.\n")
        self.log_text.configure(state=tk.DISABLED)

        self.video_widgets = {}
        self.after(GUI_REFRESH_MS, self._update_gui)

    def _build_left_controls(self):
        lbl = tk.Label(self.left_frame, text="Traffic Manager", bg=self.panel, fg=self.text, font=("Segoe UI", 14, "bold"))
        lbl.pack(pady=12)

        int_frame = tk.LabelFrame(self.left_frame, text="Intersections", bg=self.panel, fg=self.text)
        int_frame.pack(fill=tk.X, padx=10, pady=6)
        self.int_listbox = tk.Listbox(int_frame, bg="#041226", fg=self.text, height=5)
        self.int_listbox.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4, pady=4)
        self.int_listbox.bind("<<ListboxSelect>>", self._on_intersection_select)
        btns = tk.Frame(int_frame, bg=self.panel)
        btns.pack(side=tk.RIGHT, padx=4)
        add_int_btn = tk.Button(btns, text="Add", command=self._on_add_intersection, bg=self.accent, fg="#000")
        add_int_btn.pack(fill=tk.X, pady=2)
        rem_int_btn = tk.Button(btns, text="Remove", command=self._on_remove_intersection, bg=self.warn, fg="#000")
        rem_int_btn.pack(fill=tk.X, pady=2)

        rc_frame = tk.LabelFrame(self.left_frame, text="Road & Camera", bg=self.panel, fg=self.text)
        rc_frame.pack(fill=tk.X, padx=10, pady=6)
        self.selected_intersection_var = tk.StringVar(value="")
        tk.Label(rc_frame, text="Selected Intersection:", bg=self.panel, fg=self.text).pack(anchor="w", padx=6)
        tk.Label(rc_frame, textvariable=self.selected_intersection_var, bg=self.panel, fg=self.accent2).pack(anchor="w", padx=6)
        tk.Button(rc_frame, text="Add Road", command=self._on_add_road, bg=self.accent2, fg="#000").pack(fill=tk.X, padx=6, pady=4)
        cam_add_frame = tk.Frame(rc_frame, bg=self.panel)
        cam_add_frame.pack(fill=tk.X, padx=6, pady=4)
        tk.Label(cam_add_frame, text="Cam Source:", bg=self.panel, fg=self.text).grid(row=0, column=0, sticky="w")
        self.cam_source_entry = tk.Entry(cam_add_frame, width=18)
        self.cam_source_entry.grid(row=0, column=1, padx=4)
        tk.Label(cam_add_frame, text="(0 for webcam0 or video path)", bg=self.panel, fg="#888").grid(row=1, column=0, columnspan=2, sticky="w")
        tk.Button(rc_frame, text="Add Camera to Selected Road", command=self._on_add_camera, bg=self.accent, fg="#000").pack(fill=tk.X, padx=6, pady=4)
        tk.Label(rc_frame, text="Cameras:", bg=self.panel, fg=self.text).pack(anchor="w", padx=6)
        self.cam_listbox = tk.Listbox(rc_frame, bg="#041226", fg=self.text, height=6)
        self.cam_listbox.pack(fill=tk.BOTH, padx=6, pady=4)
        tk.Button(rc_frame, text="Remove Selected Camera", command=self._on_remove_camera, bg=self.warn, fg="#000").pack(fill=tk.X, padx=6, pady=2)

        ctrl_frame = tk.LabelFrame(self.left_frame, text="Controls", bg=self.panel, fg=self.text)
        ctrl_frame.pack(fill=tk.X, padx=10, pady=6)
        tk.Button(ctrl_frame, text="Refresh Dashboard", command=self._force_refresh, bg=self.accent2).pack(fill=tk.X, padx=6, pady=4)
        tk.Button(ctrl_frame, text="Stop All Cameras", command=self._stop_all, bg=self.warn).pack(fill=tk.X, padx=6, pady=4)
        tk.Button(ctrl_frame, text="Exit", command=self._on_exit, bg="#b91c1c", fg="#fff").pack(fill=tk.X, padx=6, pady=4)

    # Left panel callbacks (same logic as before)
    def _on_add_intersection(self):
        int_id = simpledialog.askstring("Intersection ID", "Enter ID (e.g., int_1):", parent=self)
        if not int_id:
            return
        name = simpledialog.askstring("Name", "Enter display name (e.g., Crossroad A):", parent=self)
        if not name:
            name = int_id
        roads_str = simpledialog.askstring("Roads", "Enter road names comma separated (e.g., North,East,South,West):", parent=self)
        if not roads_str:
            messagebox.showinfo("Info", "No roads provided. Intersection needs at least one road.")
            return
        roads = [r.strip() for r in roads_str.split(",") if r.strip()]
        try:
            self.manager.add_intersection(int_id, name, roads)
            self._log(f"Added intersection {int_id} with roads {roads}")
            self._refresh_intersection_list()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _on_remove_intersection(self):
        sel = self.int_listbox.curselection()
        if not sel:
            messagebox.showinfo("Select", "Choose an intersection in list")
            return
        idx = sel[0]
        int_id = self.int_listbox.get(idx).split(":")[0]
        self.manager.remove_intersection(int_id)
        self._log(f"Removed intersection {int_id}")
        self._refresh_intersection_list()
        self._refresh_camera_list()
        self._refresh_videos()

    def _on_intersection_select(self, evt=None):
        sel = self.int_listbox.curselection()
        if not sel:
            self.selected_intersection_var.set("")
            return
        idx = sel[0]
        int_id = self.int_listbox.get(idx).split(":")[0]
        info = self.manager.intersections.get(int_id, {})
        self.selected_intersection_var.set(f"{int_id} - {info.get('name','')}")
        self._refresh_camera_list()

    def _on_add_road(self):
        sel = self.int_listbox.curselection()
        if not sel:
            messagebox.showinfo("Select", "Select intersection to add road")
            return
        idx = sel[0]
        int_id = self.int_listbox.get(idx).split(":")[0]
        road = simpledialog.askstring("Road Name", "Enter road name (e.g., North):", parent=self)
        if not road:
            return
        if int_id in self.manager.intersections:
            with self.manager.lock:
                self.manager.intersections[int_id]['roads'].setdefault(road, [])
            self._log(f"Added road {road} to {int_id}")
            self._refresh_intersection_list()

    def _on_add_camera(self):
        sel = self.int_listbox.curselection()
        if not sel:
            messagebox.showinfo("Select", "Select intersection first")
            return
        idx = sel[0]
        int_id = self.int_listbox.get(idx).split(":")[0]
        roads = list(self.manager.intersections[int_id]['roads'].keys())
        if not roads:
            messagebox.showinfo("No roads", "Intersection has no roads. Add road first.")
            return
        road = simpledialog.askstring("Road", f"Enter road name (one of {roads}):", parent=self)
        if not road or road not in roads:
            messagebox.showinfo("Invalid", "Road invalid or missing.")
            return
        source = self.cam_source_entry.get().strip()
        if not source:
            messagebox.showinfo("Source", "Enter camera source (0 for webcam0 or video path)")
            return
        cam_id = self.manager.add_camera(int_id, road, source)
        self._log(f"Added camera {cam_id} -> {int_id}/{road} source={source}")
        self._refresh_camera_list()
        self._refresh_videos()

    def _on_remove_camera(self):
        sel = self.cam_listbox.curselection()
        if not sel:
            messagebox.showinfo("Select", "Select a camera to remove")
            return
        idx = sel[0]
        cam_id = self.cam_listbox.get(idx).split(":")[0]
        self.manager.remove_camera(cam_id)
        self._log(f"Removed camera {cam_id}")
        self._refresh_camera_list()
        self._refresh_videos()

    def _stop_all(self):
        for cam_id in list(self.manager.cameras.keys()):
            self.manager.remove_camera(cam_id)
        self._log("Stopped all cameras")
        self._refresh_camera_list()
        self._refresh_videos()

    def _on_exit(self):
        if messagebox.askyesno("Exit", "Stop all cameras and exit?"):
            self._stop_all()
            self.destroy()

    def _force_refresh(self):
        self._refresh_intersection_list()
        self._refresh_camera_list()
        self._refresh_videos()

    def _refresh_intersection_list(self):
        self.int_listbox.delete(0, tk.END)
        for int_id, info in self.manager.intersections.items():
            display = f"{int_id}: {info.get('name','')}"
            self.int_listbox.insert(tk.END, display)

    def _refresh_camera_list(self):
        self.cam_listbox.delete(0, tk.END)
        for cam_id, worker in self.manager.cameras.items():
            int_road = self.manager.cam_map.get(cam_id, ("-","-"))
            display = f"{cam_id}: {worker.name} -> {int_road[0]}/{int_road[1]}"
            self.cam_listbox.insert(tk.END, display)

    def _refresh_videos(self):
        for cw in list(self.video_widgets.values()):
            cw['frame'].destroy()
        self.video_widgets.clear()
        cams = list(self.manager.cameras.keys())
        if not cams:
            label = tk.Label(self.video_frame, text="No camera streams. Add cameras to view live feeds.", bg=self.bg, fg=self.text, font=("Segoe UI", 12))
            label.pack(padx=20, pady=20)
            self.video_widgets['placeholder'] = {'frame': label}
            return
        cols = 2
        r = c = 0
        w = 560
        h = 320
        for cam_id in cams:
            frame = tk.Frame(self.video_frame, bg="#071029", width=w, height=h, padx=6, pady=6)
            frame.grid(row=r, column=c, padx=10, pady=10)
            title = tk.Label(frame, text=cam_id, bg="#071029", fg=self.accent, font=("Segoe UI", 10, "bold"))
            title.pack(anchor="nw")
            img_label = tk.Label(frame, text="Loading...", bg="#071029")
            img_label.pack()
            info_label = tk.Label(frame, text="", bg="#071029", fg=self.text)
            info_label.pack(anchor="sw")
            self.video_widgets[cam_id] = {'frame': frame, 'title': title, 'img_label': img_label, 'info_label': info_label, 'size':(w-24, h-64)}
            c += 1
            if c >= cols:
                c = 0; r += 1

    def _log(self, msg):
        self.log_text.configure(state=tk.NORMAL)
        ts = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{ts}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _update_gui(self):
        self._refresh_intersection_list()
        self._refresh_camera_list()
        for cam_id, widget in self.video_widgets.items():
            if cam_id == 'placeholder':
                continue
            worker = self.manager.cameras.get(cam_id)
            if not worker:
                continue
            try:
                photo = worker.get_image_for_gui(size=widget['size'])
                widget['img_label'].configure(image=photo)
                widget['img_label'].image = photo
                info = f"{worker.name} | FPS:{worker.fps:.1f} | Objects:{worker.total_unique} | Emission(g):{worker.cumulative_emission_g:.1f}"
                widget['info_label'].configure(text=info)
            except Exception:
                pass

        dash = self.manager.get_dashboard_data()
        summary_lines = []
        for int_id, info in dash['intersections'].items():
            name = info['name']
            busiest = info['busiest'] or "-"
            bc = info['busiest_count'] or 0
            # summarize emissions per intersection
            total_em = sum([rinfo.get("emission_g",0.0) for rinfo in info['roads'].values()])
            summary_lines.append(f"{int_id}({name}) busiest:{busiest}({bc}) em_g:{total_em:.1f}")
        if summary_lines:
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.insert(tk.END, "[DASH] " + " | ".join(summary_lines) + "\n")
            self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)

        self.after(GUI_REFRESH_MS, self._update_gui)

# -----------------------
# MAIN bootstrap
# -----------------------
def create_demo_setup(manager: TrafficManager):
    try:
        manager.add_intersection("int_1", "Demo Intersection", ["North", "East", "South", "West"])
    except:
        pass
    if len(manager.cameras) == 0:
        try:
            manager.add_camera("int_1", "North", "0")
        except Exception as e:
            print("[WARN] Could not add webcam 0:", e)

def main():
    print("Starting Traffic Manager (Model-aware) - Sir ...")
    manager = TrafficManager()
    create_demo_setup(manager)
    app = TrafficApp(manager)
    app._refresh_intersection_list()
    app._refresh_camera_list()
    app._refresh_videos()
    app.mainloop()
    # cleanup
    for cam in list(manager.cameras.keys()):
        manager.remove_camera(cam)
    print("App closed. Bye Sir.")

if __name__ == "__main__":
    main()
