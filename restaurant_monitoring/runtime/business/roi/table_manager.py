# restaurant_monitoring/runtime/business/roi/table_manager.py
"""
Table Manager — Coordinates auto-detection + dwell-clustering + hot-reload.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

import sys
_roi_dir = str(Path(__file__).resolve().parent)
if _roi_dir not in sys.path:
    sys.path.insert(0, _roi_dir)

from .roi_config import load_tables, save_tables, polygon_center
from .auto_roi import AutoTableDetector
from .dwell_cluster import DwellClusterManager


class TableManager:
    def __init__(
        self,
        config_path: Path,
        video_path: Path | None = None,
        calibrate_frame: int = 0,
        enable_auto_detect: bool = True,
        enable_dwell_learning: bool = True,
        refresh_interval_sec: float = 300.0,
        velocity_threshold: float = 3.0,
        min_dwell_frames: int = 75,
        calibrate_method: str = "aruco",
        aruco_dict: str = "DICT_4X4_50",
        aruco_scale: float = 5.0,
    ):
        self.config_path = Path(config_path)
        self.video_path = video_path
        self.calibrate_frame = calibrate_frame
        self.enable_auto_detect = enable_auto_detect
        self.enable_dwell_learning = enable_dwell_learning
        self.refresh_interval_sec = refresh_interval_sec
        self.velocity_threshold = velocity_threshold
        self.min_dwell_frames = min_dwell_frames
        self.calibrate_method = calibrate_method
        self.aruco_dict = aruco_dict
        self.aruco_scale = aruco_scale

        self._tables: dict = {}
        self._last_refresh_time: float = 0.0
        self._dwell_manager = None
        self._refresh_count: int = 0

        self._initialise()

    def _initialise(self):
        if self.config_path.exists():
            self._tables = load_tables(self.config_path)
            print(f"[TABLE-MGR] Loaded {len(self._tables)} table(s) from {self.config_path}")
        elif self.enable_auto_detect and self.video_path is not None:
            print(f"[TABLE-MGR] No tables.json found — running auto-detection via method={self.calibrate_method} …")
            self._run_auto_detect()
        else:
            print("[TABLE-MGR] No tables.json and auto-detect is disabled. Starting with zero tables.")

        if self.enable_dwell_learning:
            eps = 120.0
            if self._tables:
                diagonals = []
                for t_info in self._tables.values():
                    poly = np.array(t_info["polygon"])
                    if len(poly) >= 3:
                        diag = np.linalg.norm(np.max(poly, axis=0) - np.min(poly, axis=0))
                        diagonals.append(diag)
                if diagonals:
                    eps = float(np.mean(diagonals) * 0.35)
                    eps = max(40.0, min(250.0, eps))
                    print(f"[TABLE-MGR] Adaptive DBSCAN eps calculated: {eps:.1f}px (35% of avg table diagonal)")

            self._dwell_manager = DwellClusterManager(eps=eps)
            dwell_path = self.config_path.parent / "dwell_points.json"
            self._dwell_manager.load_points(dwell_path)
            print(f"[TABLE-MGR] Dwell-learning enabled with eps={eps:.1f}px.")

    def _run_auto_detect(self):
        try:
            detector = AutoTableDetector(
                aruco_dict_name=self.aruco_dict,
                aruco_scale_x=self.aruco_scale,
                aruco_scale_y=self.aruco_scale,
            )
            tables = detector.detect_from_video(
                self.video_path,
                self.calibrate_frame,
                method=self.calibrate_method,
            )

            if tables:
                self._tables = tables
                save_tables(tables, self.config_path)
                print(f"[TABLE-MGR] Auto-detected {len(tables)} table(s) → {self.config_path}")
            else:
                print("[TABLE-MGR] Auto-detection found no tables. The pipeline will rely on dwell-learning.")
        except Exception as e:
            print(f"[TABLE-MGR] Auto-detection failed: {e}")

    def get_tables(self) -> dict:
        return self._tables

    def get_table_ids(self) -> list[str]:
        return sorted(self._tables.keys())

    def record_customer(self, person, frame_time: float):
        if self._dwell_manager is None:
            return

        if not person.confirmed:
            return
        if person.role != "customer":
            return
        if person.velocity > self.velocity_threshold:
            return
        if person.frame_count < self.min_dwell_frames:
            return

        self._dwell_manager.record_dwell_point(
            person.bottom_center, frame_time
        )

    def maybe_refresh(self, frame_time: float) -> bool:
        if self._dwell_manager is None:
            return False

        elapsed = frame_time - self._last_refresh_time
        if elapsed < self.refresh_interval_sec:
            return False

        self._last_refresh_time = frame_time
        return self._refresh_from_dwell(frame_time)

    def force_refresh(self, frame_time: float) -> bool:
        if self._dwell_manager is None:
            return False
        return self._refresh_from_dwell(frame_time)

    def _refresh_from_dwell(self, frame_time: float) -> bool:
        discovered = self._dwell_manager.run_clustering()
        if not discovered:
            return False

        merged = self._merge_tables(self._tables, discovered)

        if merged != self._tables:
            self._refresh_count += 1
            backup = self.config_path.with_suffix(f".backup_{self._refresh_count}.json")
            if self.config_path.exists():
                shutil.copy2(self.config_path, backup)

            self._tables = merged
            save_tables(merged, self.config_path)

            dwell_path = self.config_path.parent / "dwell_points.json"
            self._dwell_manager.save_points(dwell_path)

            print(f"[TABLE-MGR] Tables updated: {len(merged)} table(s) (backup → {backup.name})")
            return True

        return False

    @staticmethod
    def _merge_tables(existing: dict, discovered: dict) -> dict:
        MERGE_RADIUS = 150.0  # pixels

        merged = dict(existing)
        used_existing = set()

        for disc_id, disc_info in discovered.items():
            dcx, dcy = disc_info["center"]

            best_match = None
            best_dist = float("inf")

            for ex_id, ex_info in existing.items():
                if ex_id in used_existing:
                    continue
                ecx, ecy = ex_info["center"]
                dist = ((dcx - ecx) ** 2 + (dcy - ecy) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_match = ex_id

            if best_match is not None and best_dist < MERGE_RADIUS:
                merged[best_match] = disc_info
                used_existing.add(best_match)
                print(f"  [MERGE] {disc_id} → updated {best_match} (Δ={best_dist:.0f}px)")
            else:
                max_num = 0
                for tid in merged:
                    try:
                        num = int(tid.split("_")[-1])
                        max_num = max(max_num, num)
                    except ValueError:
                        pass
                new_id = f"table_{max_num + 1}"
                merged[new_id] = disc_info
                print(f"  [MERGE] {disc_id} → new {new_id}")

        return merged
