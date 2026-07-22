# restaurant_monitoring/apps/main.py
"""
Restaurant CCTV Analytics Pipeline — Main Orchestrator using Axelera Voyager SDK.
"""
import sys
import os
import shutil
import argparse
import time
import re
from pathlib import Path
import sqlite3
import datetime
import csv
import json
import psutil
import subprocess
import gc

import cv2
import numpy as np

# Add project root to python path
project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

# Add Voyager SDK paths if present in workspace
sdk_root = project_root.parent / "voyager-sdk-latest" / "voyager-sdk-latest"
if sdk_root.exists():
    sys.path.insert(0, str(sdk_root))


from runtime.config_loader import CONFIG
from analytics.roi_config import assign_to_table
from analytics.table_manager import TableManager
from restaurant.session_manager import SessionManager
from restaurant.occupancy_engine import OccupancyEngine
from restaurant.cleanliness_engine import CleanlinessEngine
from restaurant.table_fsm import TableFSMManager
from renderer.renderer import Renderer
from database.database_manager import DatabaseManager
from restaurant.serving_detector import detect_waiter_serving
from axelera.app import create_inference_stream


class Person:
    """Representation of tracked persons to feed into business logic modules."""
    def __init__(self, track_id: int, bbox: tuple, centroid: tuple, frame_time: float):
        self.track_id = track_id
        self.bbox = bbox                  # (x1, y1, x2, y2)
        self.centroid = centroid           # (cx, cy)
        self.bottom_center = (centroid[0], bbox[3]) # (cx, y_max)
        self.velocity = 0.0               # px/frame
        self.role = "customer"            # "waiter" | "customer"
        self.assigned_table = None        # table_id or None
        self.first_seen = frame_time      # timestamp
        self.last_seen = frame_time
        self.frame_count = 1              # total frames visible
        self.confirmed = False            # True after MIN_VISIBILITY frames
        self.visual_embedding = None      # torch.Tensor of shape (1, D)
        self.keypoints = None             # numpy array of shape (17, 3) or None
        self.session_id = None            # persistent session ID mapping
        self.yolo_conf = 1.0

    def update(self, bbox: tuple, centroid: tuple, frame_time: float):
        self.bbox = bbox
        dx = centroid[0] - self.centroid[0]
        dy = centroid[1] - self.centroid[1]
        self.velocity = (dx**2 + dy**2) ** 0.5
        self.centroid = centroid
        self.bottom_center = (centroid[0], bbox[3])
        self.last_seen = frame_time
        self.frame_count += 1


def has_waiter_uniform(crop, hsv_cfg) -> bool:
    if crop is None or crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_crop, w_crop = hsv.shape[:2]
    upper_body = hsv[int(h_crop * 0.15):int(h_crop * 0.45), :]
    lower_body = hsv[int(h_crop * 0.55):int(h_crop * 0.85), :]
    if upper_body.size == 0 or lower_body.size == 0:
        return False
    mean_upper = cv2.mean(upper_body)
    mean_lower = cv2.mean(lower_body)
    upper_s = mean_upper[1]
    upper_v = mean_upper[2]
    lower_v = mean_lower[2]
    
    upper_v_limit = hsv_cfg.get("upper_v", 175)
    upper_s_limit = hsv_cfg.get("upper_s", 65)
    lower_v_limit = hsv_cfg.get("lower_v", 85)
    return (upper_v > upper_v_limit) and (upper_s < upper_s_limit) and (lower_v < lower_v_limit)


def has_refined_waiter_uniform(crop, hsv_cfg) -> bool:
    if crop is None or crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_crop, w_crop = hsv.shape[:2]
    x_slice_start = int(w_crop * 0.25)
    x_slice_end = int(w_crop * 0.75)
    upper_body = hsv[int(h_crop * 0.15):int(h_crop * 0.45), x_slice_start:x_slice_end]
    lower_body = hsv[int(h_crop * 0.55):int(h_crop * 0.85), x_slice_start:x_slice_end]
    if upper_body.size == 0 or lower_body.size == 0:
        return False
    
    upper_v_limit = hsv_cfg.get("upper_v", 175)
    upper_s_limit = hsv_cfg.get("upper_s", 65)
    lower_v_limit = hsv_cfg.get("lower_v", 85)
    white_ratio_thresh = hsv_cfg.get("white_ratio_thresh", 0.20)
    black_ratio_thresh = hsv_cfg.get("black_ratio_thresh", 0.40)
    
    white_pixels = (upper_body[:, :, 2] > upper_v_limit) & (upper_body[:, :, 1] < upper_s_limit)
    white_ratio = np.mean(white_pixels)
    black_pixels = (lower_body[:, :, 2] < lower_v_limit)
    black_ratio = np.mean(black_pixels)
    return (white_ratio >= white_ratio_thresh) and (black_ratio >= black_ratio_thresh)


def main():
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Restaurant CCTV Table Monitoring Native Voyager SDK Application")
    parser.add_argument("--config", type=Path, default=project_root / "configs" / "app_config.yaml")
    parser.add_argument("--hardware", action="store_true", help="Run on Metis AIPU using GStreamer backend")
    parser.add_argument("--debug", action="store_true", help="Enable visual debug overlays")
    args = parser.parse_args()

    # Load configuration
    print(f"Loading application configuration from {args.config}...")
    cfg = CONFIG
    
    # ── Table ROI Management ───────────────────────────────────
    table_mgr = TableManager(
        config_path=Path(cfg["tables"]["config_path"]),
        video_path=Path(cfg["video"]["path"]),
        calibrate_frame=int(cfg["tables"].get("calibrate_frame", 0)),
        enable_auto_detect=cfg["tables"].get("calibrate", False) or not Path(cfg["tables"]["config_path"]).exists(),
        enable_dwell_learning=cfg["tables"].get("auto_roi", False),
        refresh_interval_sec=float(cfg["tables"].get("roi_refresh_interval", 300.0)),
        calibrate_method=cfg["tables"].get("calibrate_method", "aruco"),
        aruco_dict=cfg["tables"].get("aruco_dict", "DICT_4X4_50"),
        aruco_scale=float(cfg["tables"].get("aruco_scale", 5.0)),
    )

    tables = table_mgr.get_tables()
    table_ids = table_mgr.get_table_ids()

    if not tables:
        print("[WARNING] No tables detected. The pipeline will run but occupancy/cleanliness analytics require at least one table.")
    else:
        print(f"Active table ROIs: {table_ids}")

    # Initialize FSM, Occupancy, database loggers
    session_manager = SessionManager()
    occupancy = OccupancyEngine(table_ids, tables)
    fsm_manager = TableFSMManager(table_ids)
    cleanliness_detector = CleanlinessEngine(table_ids)
    renderer = Renderer(tables)

    db = DatabaseManager()
    db.initialize_db()

    # Trackers for database sessions
    last_occ_log_time = 0.0
    active_db_sessions = {}             # customer_track_id -> session_uuid
    lost_customer_timers = {}           # customer_track_id -> time_lost
    table_waiter_first_seen = {}        # table_id -> frame_time
    table_waiters_logged = {}           # table_id -> bool
    
    # Order taken / writing state
    writing_waiters = {}                # table_id -> waiter_id
    
    # Table occupancy locks
    table_is_locked_occupied = {}       # table_id -> bool
    active_customer_tables = {}         # customer_track_id -> table_id
    table_occupied_start_time = {}      # table_id -> float
    
    # Food serving state
    food_served_tables = {}             # table_id -> frame_time
    food_served_debug_info = {}         # table_id -> debug data
    waiter_last_serving_log_time = {}   # waiter_id -> timestamp
    
    completed_cleaning_durations = []
    table_cleaning_start = {}
    table_cleaning_accumulated = {}

    # Waiter Uniform Classification configuration
    w_class_cfg = cfg.get("waiter_classification", {})
    lock_threshold = w_class_cfg.get("waiter_lock_threshold", 6)
    hit_increment = w_class_cfg.get("waiter_hit_increment", 3)
    unlock_streak = w_class_cfg.get("waiter_unlock_streak", 8)

    locked_waiters = set()              # permanently locked waiter track IDs
    waiter_hits = {}                    # track_id -> score
    waiter_non_match_streak = {}        # track_id -> score

    # Tracked Persons
    person_directory = {}               # track_id -> Person

    # Start Inference Stream
    pipeline_yaml_path = (project_root / "pipelines" / "restaurant_full_pipeline.yaml").resolve()

    # Register pipeline YAML & compiler TOML into $AXELERA_FRAMEWORK/ax_models/restaurant/
    # so that deploy.py accepts it as a valid SDK network reference
    default_fw_path = str(sdk_root.resolve()) if sdk_root.exists() else str((project_root.parent / "voyager-sdk-latest" / "voyager-sdk-latest").resolve())
    axelera_fw = os.environ.get("AXELERA_FRAMEWORK", default_fw_path)
    os.environ["AXELERA_FRAMEWORK"] = axelera_fw

    (project_root / "weights").mkdir(parents=True, exist_ok=True)
    sdk_models_dir = Path(axelera_fw) / "ax_models" / "restaurant"
    sdk_models_dir.mkdir(parents=True, exist_ok=True)

    sdk_dest_yaml = sdk_models_dir / "restaurant_full_pipeline.yaml"
    shutil.copy(str(pipeline_yaml_path), str(sdk_dest_yaml))
    print(f"[SDK] Pipeline registered at: {sdk_dest_yaml}")

    toml_src = (project_root / "models" / "yolov8s.toml").resolve()
    if toml_src.exists():
        shutil.copy(str(toml_src), str(sdk_models_dir / "yolov8s.toml"))
        shutil.copy(str(toml_src), str((project_root / "pipelines" / "yolov8s.toml").resolve()))
        print(f"[SDK] Compiler TOML registered at: {sdk_models_dir / 'yolov8s.toml'}")

    video_setting = cfg["video"]["path"]
    video_file = Path(video_setting)
    if not video_file.exists():
        if (project_root / video_setting).exists():
            video_file = project_root / video_setting
        elif (project_root.parent / video_setting).exists():
            video_file = project_root.parent / video_setting
    video_source = str(video_file.resolve())

    network_ref = "restaurant/restaurant_full_pipeline.yaml"
    print(f"[SDK] InferenceStream network reference: {network_ref}")
    stream = create_inference_stream(
        network=network_ref,
        sources=[video_source],
        pipe_type='gst' if args.hardware else 'torch'
    )
    stream.timeout = 120.0

    cap_props = stream.sources[0] if hasattr(stream, 'sources') and len(stream.sources) > 0 else None
    
    # Set video writer
    out_video_path = str(Path(cfg["video"]["out_path"]).resolve())
    Path(out_video_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    
    fps = cfg["video"].get("fps", 25.0)
    out_w = cfg["video"].get("out_width", 1280)
    out_h = cfg["video"].get("out_height", 720)
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (out_w, out_h))

    cpu_usages = []
    processed_frames_count = 0
    start_processing_time = time.time()
    
    print("\nStarting video processing loop...")

    try:
        for frame_result in stream:
            t0 = time.time()
            frame = frame_result.image.asarray('BGR')
            h_f, w_f = frame.shape[:2]
            
            # Frame time and frame count
            processed_frames_count += 1
            frame_time = processed_frames_count / fps
            
            if processed_frames_count % 300 == 0:
                gc.collect()

            if processed_frames_count % 10 == 0:
                cpu_usages.append(psutil.cpu_percent())

            # ── Get Tracked Persons ──────────────────────────────
            active_ids = set()
            persons_list = []
            
            tracker_meta = getattr(frame_result, 'pedestrian_tracker', None)
            detections_meta = getattr(frame_result, 'detections', None)
            
            if tracker_meta is not None:
                for obj in tracker_meta:
                    track_id = obj.track_id
                    active_ids.add(track_id)
                    
                    bbox_arr = obj.history[-1]
                    x1, y1, x2, y2 = map(int, bbox_arr)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w_f, x2), min(h_f, y2)
                    
                    if x2 - x1 < 10 or y2 - y1 < 10:
                        continue
                        
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    centroid = (cx, cy)
                    bbox = (x1, y1, x2, y2)

                    if track_id not in person_directory:
                        person_directory[track_id] = Person(track_id, bbox, centroid, frame_time)
                    else:
                        person_directory[track_id].update(bbox, centroid, frame_time)

                    p_obj = person_directory[track_id]
                    p_obj.yolo_conf = 1.0

                    if p_obj.frame_count >= cfg["occupancy"].get("min_visibility_frames", 3):
                        p_obj.confirmed = True

                    # ── Extract Re-ID Embedding ──────────────────────
                    reid_meta = obj.get_object_meta("reid")
                    if reid_meta is not None and len(reid_meta.embedding) > 0:
                        p_obj.visual_embedding = torch.tensor(reid_meta.embedding[0]).unsqueeze(0)

                    # ── Extract Pose Keypoints ──────────────────────
                    pose_meta = obj.get_object_meta("pose")
                    if pose_meta is not None and len(pose_meta.keypoints) > 0:
                        p_obj.keypoints = pose_meta.keypoints[0]
                    else:
                        p_obj.keypoints = None

                    # ── Waiter Uniform Classifier ───────────────────
                    hsv_cfg = w_class_cfg.get("uniform_hsv", {})
                    if track_id in locked_waiters:
                        p_obj.role = "waiter"
                        if p_obj.frame_count % 60 == 0:
                            person_crop = frame[y1:y2, x1:x2]
                            is_match = has_waiter_uniform(person_crop, hsv_cfg) or has_refined_waiter_uniform(person_crop, hsv_cfg)
                            if not is_match:
                                waiter_non_match_streak[track_id] = waiter_non_match_streak.get(track_id, 0) + 1
                                if waiter_non_match_streak[track_id] >= unlock_streak:
                                    locked_waiters.discard(track_id)
                                    p_obj.role = "customer"
                                    waiter_non_match_streak[track_id] = 0
                                    print(f"[Tracker] Unlocked waiter track {track_id}")
                            else:
                                waiter_non_match_streak[track_id] = 0
                    else:
                        last_is_match = getattr(p_obj, "last_is_match", None)
                        if last_is_match is None or p_obj.frame_count < 30 or p_obj.frame_count % 15 == 0:
                            person_crop = frame[y1:y2, x1:x2]
                            is_match = has_waiter_uniform(person_crop, hsv_cfg) or has_refined_waiter_uniform(person_crop, hsv_cfg)
                            p_obj.last_is_match = is_match
                        else:
                            is_match = p_obj.last_is_match

                        if is_match:
                            waiter_hits[track_id] = min(30, waiter_hits.get(track_id, 0) + hit_increment)
                            waiter_non_match_streak[track_id] = 0
                        else:
                            waiter_hits[track_id] = max(0, waiter_hits.get(track_id, 0) - 1)

                        if waiter_hits.get(track_id, 0) >= lock_threshold:
                            locked_waiters.add(track_id)
                            p_obj.role = "waiter"
                            print(f"[Tracker] Locked track {track_id} as waiter")
                        else:
                            p_obj.role = "customer"

                    persons_list.append(p_obj)

            # Clean directory of disappeared tracks
            disappeared = set(person_directory.keys()) - active_ids
            to_delete = []
            for tid in disappeared:
                frames_missing = (frame_time - person_directory[tid].last_seen) * 25.0
                if frames_missing > 20: # timeout
                    to_delete.append(tid)
            for tid in to_delete:
                del person_directory[tid]
                waiter_hits.pop(tid, None)

            # Assign table ROIs
            for p in persons_list:
                if p.role == "waiter":
                    best_table = None
                    best_dist = -float('inf')
                    for tid, t_info in tables.items():
                        poly = np.array(t_info["polygon"], dtype=np.int32)
                        dist = cv2.pointPolygonTest(poly, p.bottom_center, measureDist=True)
                        if dist > best_dist:
                            best_dist = dist
                            best_table = tid
                    if best_table and best_dist >= -180.0:
                        p.assigned_table = best_table
                    else:
                        p.assigned_table = None
                else:
                    p.assigned_table = assign_to_table(p.bottom_center, tables)

            # ── serving/writing detection for waiters ─────────────────────
            waiters = [p for p in persons_list if p.role == "waiter"]
            table_plate_in_roi = {}

            # Detections list from the pipeline
            raw_detections = []
            if detections_meta is not None:
                raw_detections = detections_meta

            if waiters:
                active_waiters_for_mp = []
                for p in waiters:
                    p.is_serving = False
                    p.is_order_taking = False
                    p.serving_res = {}

                    min_center_dist = float('inf')
                    for tid, t_info in tables.items():
                        cx, cy = t_info["center"]
                        wx, wy = p.centroid
                        dist = ((wx - cx)**2 + (wy - cy)**2)**0.5
                        if dist < min_center_dist:
                            min_center_dist = dist
                    
                    if p.assigned_table is None and min_center_dist >= 600.0:
                        continue
                    active_waiters_for_mp.append(p)

                if active_waiters_for_mp:
                    # Check plate inside ROI for tables
                    for tid, t_info in tables.items():
                        poly = np.array(t_info["polygon"], dtype=np.int32)
                        plate_found = False
                        for det in raw_detections:
                            fx1, fy1, fx2, fy2 = det.bbox
                            fcx, fcy = (fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0
                            for pt in [(fcx, fcy), (fx1, fy1), (fx2, fy1), (fx1, fy2), (fx2, fy2)]:
                                if cv2.pointPolygonTest(poly, pt, measureDist=False) >= 0:
                                    plate_found = True
                                    break
                            if plate_found:
                                break
                        table_plate_in_roi[tid] = plate_found

                    for p in active_waiters_for_mp:
                        if p.keypoints is not None:
                            res = detect_waiter_serving(frame, p.bbox, raw_detections, p.keypoints)
                            p.is_serving = res.get('is_serving', False)
                            p.is_order_taking = res.get('is_order_taking', False)
                            p.serving_res = res
                            
                            wid = p.session_id if p.session_id else f"T{p.track_id}"
                            
                            if p.is_serving:
                                hand_pos = res.get('serving_hand_pos')
                                if hand_pos:
                                    hx, hy = hand_pos
                                else:
                                    x1b, y1b, x2b, y2b = p.bbox
                                    hx, hy = (x1b + x2b) / 2.0, float(y2b)

                                # Find nearest table
                                best_tid = None
                                best_dist = float('inf')
                                best_cx, best_cy = 0.0, 0.0
                                max_hand_dist = cfg["fsm"]["food_served_hand_to_table_max_px"]
                                for tid, t_info in tables.items():
                                    cx, cy = t_info["center"]
                                    dist = ((hx - cx)**2 + (hy - cy)**2)**0.5
                                    if dist < best_dist:
                                        best_dist = dist
                                        best_tid = tid
                                        best_cx, best_cy = cx, cy

                                if best_tid and best_dist < max_hand_dist:
                                    waiter_in_roi = (p.assigned_table == best_tid or p.assigned_table is None)
                                    fsm_state_now = fsm_manager.get_state(best_tid)["state"]
                                    state_ok = fsm_state_now == "WAITING_FOR_FOOD"
                                    food_fired = fsm_manager.tables[best_tid].food_served_fired

                                    if waiter_in_roi and state_ok and not food_fired:
                                        food_served_tables[best_tid] = frame_time
                                        food_served_debug_info[best_tid] = {
                                            "wrist": (hx, hy),
                                            "centroid": (best_cx, best_cy),
                                            "distance": best_dist
                                        }
                                        print(f"[PIPELINE] FOOD SERVED signal for {best_tid} by {wid} at {frame_time:.1f}s")

            # Feed dwell points
            for p in persons_list:
                table_mgr.record_customer(p, frame_time)

            # Periodic table re-calibration
            if table_mgr.maybe_refresh(frame_time):
                tables = table_mgr.get_tables()
                table_ids = table_mgr.get_table_ids()
                occupancy = OccupancyEngine(table_ids, tables)
                fsm_manager = TableFSMManager(table_ids)
                renderer = Renderer(tables)
                print(f"[PIPELINE] Dynamic Table ROIs hot-reloaded: {table_ids}")

            # ── Session Management (Re-ID) ──────────────────────────────
            resumed_sessions = session_manager.update(persons_list, frame_time, frame_shape=frame.shape, tables=tables)

            # Sync session roles back to locked waiters
            for p in persons_list:
                if p.session_id:
                    sid = p.session_id
                    sess_role = session_manager.active_sessions[sid]["role"]
                    is_established_customer = (
                        sess_role == "customer"
                        and session_manager.active_sessions[sid].get("last_table") is not None
                        and (frame_time - session_manager.active_sessions[sid]["start_time"] > 5.0)
                    )
                    
                    if is_established_customer:
                        p.role = "customer"
                        locked_waiters.discard(p.track_id)
                        waiter_hits[p.track_id] = 0
                        continue

                    tracker_locked = p.track_id in locked_waiters
                    if tracker_locked:
                        p.role = "waiter"
                        if sess_role == "customer":
                            session_manager.active_sessions[sid]["role"] = "waiter"
                    elif sess_role == "waiter":
                        p.role = "waiter"
                        locked_waiters.add(p.track_id)
                    elif sess_role == "customer":
                        p.role = "customer"
                        locked_waiters.discard(p.track_id)

            # ── Update Occupancy ────────────────────────────────────────
            occupancy.update(persons_list, frame_time)
            occupancy_data = occupancy.get_all_status(frame_time)

            # Apply occupancy locks
            for occ in occupancy_data:
                tid = occ["table_id"]
                if occ["is_occupied"]:
                    table_is_locked_occupied[tid] = True
                elif table_is_locked_occupied.get(tid, False):
                    has_active = any(active_customer_tables.get(cid) == tid for cid in active_db_sessions)
                    if not has_active:
                        table_is_locked_occupied[tid] = False

            for occ in occupancy_data:
                tid = occ["table_id"]
                is_occupied_effective = table_is_locked_occupied.get(tid, False)
                occ["is_occupied"] = is_occupied_effective
                occupancy.tables[tid].is_occupied = is_occupied_effective
                
                if is_occupied_effective:
                    if tid not in table_occupied_start_time:
                        table_occupied_start_time[tid] = frame_time
                    occupancy.tables[tid].occupied_start_time = table_occupied_start_time[tid]
                else:
                    table_occupied_start_time.pop(tid, None)
                    table_waiters_logged.pop(tid, None)
                    occupancy.tables[tid].occupied_start_time = None

            # Periodic occupancy DB logging
            if frame_time - last_occ_log_time >= 3.0:
                for occ in occupancy_data:
                    db.log_occupancy(
                        timestamp=frame_time,
                        table_id=occ["table_id"],
                        occupancy_count=occ["customer_count"],
                        waiter_count=1 if occ["waiter_present"] else 0,
                        is_occupied=occ["is_occupied"]
                    )
                last_occ_log_time = frame_time

            # ── Update Cleanliness & DB Sessions ────────────────────────
            current_active_customers = set()

            for occ in occupancy_data:
                tid = occ["table_id"]
                table_obj = occupancy.tables[tid]
                for cid in table_obj.current_customers:
                    current_active_customers.add(cid)
                    if cid not in active_db_sessions:
                        try:
                            numeric_cid = int("".join(c for c in str(cid) if c.isdigit()))
                        except ValueError:
                            numeric_cid = 999
                        suuid = db.create_customer_session(customer_track_id=numeric_cid, table_id=tid, entry_time=frame_time)
                        active_db_sessions[cid] = suuid
                        active_customer_tables[cid] = tid

                # Waiter DB Metrics
                if occ["waiter_present"]:
                    if tid not in table_waiter_first_seen:
                        table_waiter_first_seen[tid] = frame_time
                        if occ["is_occupied"] and table_obj.occupied_start_time:
                            if not table_waiters_logged.get(tid, False):
                                db.log_waiter_metric(tid, table_obj.occupied_start_time, frame_time)
                                table_waiters_logged[tid] = True
                else:
                    table_waiter_first_seen.pop(tid, None)

                # FSM Dirty Table Scanning
                t_state = fsm_manager.get_state(tid)["state"]
                live_obj_count = 0
                if t_state == "DIRTY" and processed_frames_count % 5 == 0:
                    pts = occupancy.table_polygons.get(tid)
                    if pts is not None:
                        live_obj_count = cleanliness_detector.detect_dirty_objects(pts, detections_meta)

                # Get active customer session UUID
                active_session_uuid = None
                for cid in table_obj.current_customers:
                    if cid in active_db_sessions:
                        active_session_uuid = active_db_sessions[cid]
                        break

                # Get writing state
                is_writing = False
                writing_waiter_id = None
                for p in persons_list:
                    if p.role == "waiter" and getattr(p, "is_order_taking", False):
                        cx, cy = tables[tid]["center"]
                        wx, wy = p.centroid
                        dist = ((wx - cx)**2 + (wy - cy)**2)**0.5
                        if dist < cfg["fsm"].get("waiter_max_table_distance_px", 600.0):
                            is_writing = True
                            writing_waiter_id = p.session_id if p.session_id else f"T{p.track_id}"
                            break

                is_serving_for_fsm = (food_served_tables.get(tid) == frame_time)
                serving_waiter_id_for_fsm = None
                serving_confidence_for_fsm = 0.0
                if is_serving_for_fsm:
                    for p in persons_list:
                        if p.role == "waiter" and getattr(p, "is_serving", False):
                            wid_check = p.session_id if p.session_id else f"T{p.track_id}"
                            if p.assigned_table == tid or p.assigned_table is None:
                                serving_waiter_id_for_fsm = wid_check
                                serving_confidence_for_fsm = p.serving_res.get("confidence", 0.0)
                                break

                raw_customer_present = getattr(table_obj, "raw_customer_present", False)
                has_verified_customer = len(table_obj.current_customers) > 0
                customer_present_stable = raw_customer_present or has_verified_customer

                # Update table FSM
                fsm_manager.update(
                    table_id=tid,
                    customer_present=customer_present_stable,
                    waiter_present=occ["waiter_present"],
                    is_writing=is_writing,
                    is_serving=is_serving_for_fsm,
                    dirty_object_count=live_obj_count,
                    frame_time=frame_time,
                    db_manager=db,
                    session_uuid=active_session_uuid,
                    serving_waiter_id=serving_waiter_id_for_fsm,
                    plate_in_roi=table_plate_in_roi.get(tid, False) or is_serving_for_fsm,
                    serving_confidence=serving_confidence_for_fsm,
                )

                # Log waiter visit order-taking
                fsm_table = fsm_manager.tables[tid]
                if fsm_table.state == "WAITING_FOR_FOOD" and not getattr(fsm_table, "order_logged", False):
                    logging_wid = writing_waiter_id
                    if not logging_wid:
                        for p in persons_list:
                            if p.role == "waiter":
                                cx, cy = tables[tid]["center"]
                                wx, wy = p.centroid
                                dist = ((wx - cx)**2 + (wy - cy)**2)**0.5
                                if dist < cfg["fsm"].get("waiter_max_table_distance_px", 600.0):
                                    logging_wid = p.session_id if p.session_id else f"T{p.track_id}"
                                    break
                    if logging_wid:
                        db.log_waiter_visit(logging_wid, tid, frame_time)
                        print(f"[PIPELINE FSM] Logged waiter {logging_wid} order taken at {tid}")
                        fsm_table.order_logged = True

                # Log food serving
                if fsm_table.food_served_fired and fsm_table.state in ("FOOD_SERVED", "DINING"):
                    serving_wid = serving_waiter_id_for_fsm or (
                        list(table_obj.current_waiters)[0] if table_obj.current_waiters else "unknown"
                    )
                    if (serving_wid not in waiter_last_serving_log_time or
                            frame_time - waiter_last_serving_log_time.get(serving_wid, 0) > 30.0):
                        prev_log_key = f"{tid}_{fsm_table.dining_time_start}"
                        if prev_log_key not in waiter_last_serving_log_time:
                            db.log_serving_event(
                                waiter_id=serving_wid,
                                table_id=tid,
                                food_type="food",
                                frame_number=processed_frames_count,
                                confidence=serving_confidence_for_fsm or 1.0
                            )
                            waiter_last_serving_log_time[serving_wid] = frame_time
                            waiter_last_serving_log_time[prev_log_key] = frame_time
                            print(f"[PIPELINE] DB: Serving event logged for {tid} by {serving_wid} at {frame_time:.1f}s")

                current_state = fsm_table.state
                
                # Cleaning duration tracking
                if current_state == "DIRTY":
                    if occ["waiter_present"]:
                        if tid not in table_cleaning_start:
                            table_cleaning_start[tid] = frame_time
                    else:
                        if tid in table_cleaning_start:
                            dur = frame_time - table_cleaning_start.pop(tid)
                            table_cleaning_accumulated[tid] = table_cleaning_accumulated.get(tid, 0.0) + dur
                
                if current_state == "CLEAN":
                    dur = table_cleaning_accumulated.pop(tid, 0.0)
                    if tid in table_cleaning_start:
                        dur += (frame_time - table_cleaning_start.pop(tid))
                    if dur > 0.0:
                        completed_cleaning_durations.append(dur)
                        print(f"[METRIC] Cleaned table {tid} in {dur:.1f} seconds.")

            # Close lost customer sessions with grace period
            missing_customers = set(active_db_sessions.keys()) - current_active_customers
            for cid in missing_customers:
                if cid not in lost_customer_timers:
                    lost_customer_timers[cid] = frame_time
                    print(f"[PIPELINE] Customer {cid} went missing (grace timer started)")
                    
            for cid in list(lost_customer_timers.keys()):
                if cid in current_active_customers:
                    lost_customer_timers.pop(cid, None)
                    print(f"[PIPELINE] Customer {cid} returned within grace period")

            grace_period = float(cfg["reid"].get("grace_period", 300.0))
            to_close = []
            for cid, lost_time in list(lost_customer_timers.items()):
                if frame_time - lost_time > grace_period:
                    to_close.append(cid)

            for cid in to_close:
                lost_time = lost_customer_timers.pop(cid)
                db.close_customer_session(active_db_sessions[cid], lost_time)
                del active_db_sessions[cid]
                active_customer_tables.pop(cid, None)
                print(f"[PIPELINE] Grace period expired for customer {cid}. Closed session in DB.")

            for stid in list(food_served_tables.keys()):
                if frame_time - food_served_tables[stid] > 10.0:
                    food_served_tables.pop(stid)
                    food_served_debug_info.pop(stid, None)

            # ── Rendering Overlays ──────────────────────────────────────
            elapsed_time = time.time() - t0
            current_fps = 1.0 / elapsed_time if elapsed_time > 0 else 25.0
            fsm_states = fsm_manager.get_all_states()
            
            annotated = renderer.render(
                frame,
                persons_list,
                occupancy_data,
                fsm_states,
                current_fps,
                frame_time,
                food_served_debug_info,
                debug=args.debug
            )
            resized_annotated = cv2.resize(annotated, (1280, 720))
            writer.write(resized_annotated)

            if processed_frames_count % 50 == 0:
                print(f"Processed frame {processed_frames_count} | Active Persons: {len(persons_list)} | FPS: {current_fps:.1f}")

    except KeyboardInterrupt:
        print("\n[INFO] Pipeline interrupted by user. Finalizing and saving...")
    finally:
        # Close remaining customer sessions
        for cid, suuid in active_db_sessions.items():
            exit_time = lost_customer_timers.get(cid, processed_frames_count / 25.0)
            db.close_customer_session(suuid, exit_time)
        active_db_sessions.clear()
        active_customer_tables.clear()

        final_occ = occupancy.get_all_status(processed_frames_count / 25.0)
        final_states = fsm_manager.get_all_states()

        writer.release()
        stream.stop()

    print(f"\n{'='*60}")
    print("Pipeline Complete!")
    print(f"{'='*60}")
    print(f"Output video: {out_video_path}")

    # Print final table summary
    print(f"\n{'='*60}")
    print("Table Summary")
    print(f"{'='*60}")
    for occ in final_occ:
        tid = occ["table_id"]
        state = final_states.get(tid, {}).get("state", "?")
        print(f"  {tid}: {state} | Visits: {occ['total_visits']} | Peak: {occ['peak_occupancy']} | Waiter visits: {occ['waiter_visits']}")

    # Export CSV logs
    print(f"\n{'='*60}")
    print("Exporting Database Logs to CSV")
    print(f"{'='*60}")
    
    analytics_db_path = str(Path(cfg["database"]["analytics_db"]).resolve())
    serving_db_path = analytics_db_path
    waiter_logs_db_path = analytics_db_path

    # Create directories for reports if they don't exist
    for r_key in ["occupancy_csv", "waiter_csv", "serving_csv", "cleanliness_csv"]:
        try:
            Path(cfg["reports"][r_key]).resolve().parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    # 1a. Export occupancy_log.csv
    try:
        conn = sqlite3.connect(analytics_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT timestamp, table_id, occupancy_count, waiter_count, is_occupied FROM occupancy_logs")
        rows = cursor.fetchall()
        with open(Path(cfg["reports"]["occupancy_csv"]).resolve(), "w", newline="") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["timestamp", "table_id", "occupancy_count", "waiter_count", "is_occupied"])
            csv_writer.writerows(rows)
        print("✓ Exported occupancy_log.csv successfully.")
        conn.close()
    except Exception as e:
        print(f"✗ Failed to export occupancy_log.csv: {e}")

    # 1b. Export waiter_metrics.csv
    try:
        conn = sqlite3.connect(analytics_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT table_id, customer_arrival_time, waiter_first_seen_time, response_time_seconds FROM waiter_service_metrics")
        rows = cursor.fetchall()
        with open(Path(cfg["reports"]["waiter_csv"]).resolve(), "w", newline="") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["table_id", "customer_arrival_time", "waiter_first_seen_time", "response_time_seconds"])
            csv_writer.writerows(rows)
        print("✓ Exported waiter_metrics.csv successfully.")
        conn.close()
    except Exception as e:
        print(f"✗ Failed to export waiter_metrics.csv: {e}")

    # 1c. Export serving_events.csv
    try:
        conn = sqlite3.connect(serving_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id, waiter_id, table_id, food_type, timestamp, frame_number, confidence FROM serving_events")
        rows = cursor.fetchall()
        with open(Path(cfg["reports"]["serving_csv"]).resolve(), "w", newline="") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["id", "waiter_id", "table_id", "food_type", "timestamp", "frame_number", "confidence"])
            csv_writer.writerows(rows)
        print("✓ Exported serving_events.csv successfully.")
        conn.close()
    except Exception as e:
        print(f"✗ Failed to export serving_events.csv: {e}")

    # 1d. Export cleanliness_log.csv
    try:
        conn = sqlite3.connect(analytics_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT table_id, state, start_time, end_time, duration_seconds FROM table_state_history")
        rows = cursor.fetchall()
        with open(Path(cfg["reports"]["cleanliness_csv"]).resolve(), "w", newline="") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["table_id", "state", "start_time", "end_time", "duration_seconds"])
            csv_writer.writerows(rows)
        print("✓ Exported cleanliness_log.csv successfully.")
        conn.close()
    except Exception as e:
        print(f"✗ Failed to export cleanliness_log.csv: {e}")

    # 2. Compile summary.json report
    print(f"\n{'='*60}")
    print("Compiling Summary JSON Report")
    print(f"{'='*60}")
    
    summary = {
        "total_frames_processed": processed_frames_count,
        "total_customers": 0,
        "total_waiters": 0,
        "occupied_tables_count": 0,
        "average_occupancy_duration_seconds": 0.0,
        "order_taking_events_count": 0,
        "food_serving_events_count": 0,
        "average_waiter_response_time_seconds": 0.0,
        "average_dirty_table_duration_seconds": 0.0,
        "dirty_table_durations_by_table": {},
        "average_cleaning_duration_seconds": 0.0,
        "peak_occupancy_periods": []
    }

    try:
        conn_ra = sqlite3.connect(analytics_db_path)
        cursor_ra = conn_ra.cursor()

        cursor_ra.execute("SELECT COUNT(DISTINCT customer_track_id) FROM customer_sessions")
        summary["total_customers"] = cursor_ra.fetchone()[0] or 0

        cursor_ra.execute("SELECT COUNT(DISTINCT table_id) FROM occupancy_logs WHERE is_occupied = 1")
        summary["occupied_tables_count"] = cursor_ra.fetchone()[0] or 0

        cursor_ra.execute("SELECT AVG(duration_seconds) FROM customer_sessions WHERE duration_seconds IS NOT NULL")
        val = cursor_ra.fetchone()[0]
        summary["average_occupancy_duration_seconds"] = round(val, 2) if val else 0.0

        cursor_ra.execute("SELECT AVG(response_time_seconds) FROM waiter_service_metrics")
        val = cursor_ra.fetchone()[0]
        summary["average_waiter_response_time_seconds"] = round(val, 2) if val else 0.0

        cursor_ra.execute("SELECT AVG(duration_seconds) FROM table_state_history WHERE state = 'DIRTY' AND duration_seconds IS NOT NULL")
        val = cursor_ra.fetchone()[0]
        summary["average_dirty_table_duration_seconds"] = round(val, 2) if val else 0.0

        cursor_ra.execute("SELECT table_id, AVG(duration_seconds) FROM table_state_history WHERE state = 'DIRTY' AND duration_seconds IS NOT NULL GROUP BY table_id")
        for tid, avg_dur in cursor_ra.fetchall():
            summary["dirty_table_durations_by_table"][tid] = round(avg_dur, 2)

        # Peak occupancy
        cursor_ra.execute("""
            SELECT timestamp, SUM(occupancy_count) as total_cust
            FROM occupancy_logs
            GROUP BY timestamp
            ORDER BY total_cust DESC, timestamp ASC
        """)
        occ_rows = cursor_ra.fetchall()
        if occ_rows:
            max_cust = occ_rows[0][1]
            if max_cust > 0:
                peak_times = [r[0] for r in occ_rows if r[1] == max_cust]
                periods = []
                if peak_times:
                    start_p = peak_times[0]
                    prev_p = peak_times[0]
                    for pt in peak_times[1:]:
                        if pt - prev_p > 5.0:
                            periods.append(f"{start_p:.1f}s - {prev_p:.1f}s (Peak: {max_cust} customers)")
                            start_p = pt
                        prev_p = pt
                    periods.append(f"{start_p:.1f}s - {prev_p:.1f}s (Peak: {max_cust} customers)")
                summary["peak_occupancy_periods"] = periods
            else:
                summary["peak_occupancy_periods"] = ["None (0 customers)"]
        else:
            summary["peak_occupancy_periods"] = ["No data"]

        conn_ra.close()
    except Exception as e:
        print(f"✗ Failed to query restaurant_analytics.db: {e}")

    # Unique waiter count
    waiters_set = set()
    for sid, data in session_manager.active_sessions.items():
        if data.get("role") == "waiter":
            waiters_set.add(sid)
    try:
        conn_wl = sqlite3.connect(waiter_logs_db_path)
        cursor_wl = conn_wl.cursor()
        cursor_wl.execute("SELECT DISTINCT waiter_id FROM waiter_visits")
        for (w_id,) in cursor_wl.fetchall():
            waiters_set.add(str(w_id))
        conn_wl.close()
    except Exception:
        pass
    try:
        conn_sl = sqlite3.connect(serving_db_path)
        cursor_sl = conn_sl.cursor()
        cursor_sl.execute("SELECT DISTINCT waiter_id FROM serving_events")
        for (w_id,) in cursor_sl.fetchall():
            waiters_set.add(str(w_id))
        conn_sl.close()
    except Exception:
        pass
    summary["total_waiters"] = len(waiters_set)

    # Order taking count
    try:
        conn_wl = sqlite3.connect(waiter_logs_db_path)
        cursor_wl = conn_wl.cursor()
        cursor_wl.execute("SELECT COUNT(*) FROM waiter_visits")
        summary["order_taking_events_count"] = cursor_wl.fetchone()[0] or 0
        conn_wl.close()
    except Exception:
        pass
        
    # Food serving count
    try:
        conn_sl = sqlite3.connect(serving_db_path)
        cursor_sl = conn_sl.cursor()
        cursor_sl.execute("SELECT COUNT(*) FROM serving_events")
        summary["food_serving_events_count"] = cursor_sl.fetchone()[0] or 0
        conn_sl.close()
    except Exception:
        pass

    if completed_cleaning_durations:
        summary["average_cleaning_duration_seconds"] = round(sum(completed_cleaning_durations) / len(completed_cleaning_durations), 2)
    else:
        summary["average_cleaning_duration_seconds"] = 0.0

    total_processing_time = time.time() - start_processing_time
    avg_fps = processed_frames_count / total_processing_time if total_processing_time > 0 else 0
    summary["processing_time_seconds"] = round(total_processing_time, 2)
    summary["average_fps"] = round(avg_fps, 2)

    try:
        summary_path = Path(cfg["reports"]["summary_json"]).resolve()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=4)
        print("✓ Generated summary.json successfully.")
    except Exception as e:
        print(f"✗ Failed to write summary.json: {e}")

    print(f"\nProcessed Frames      : {processed_frames_count}")
    print(f"Total Processing Time : {total_processing_time:.2f} seconds")
    print(f"Average FPS           : {avg_fps:.2f}")


if __name__ == "__main__":
    main()
