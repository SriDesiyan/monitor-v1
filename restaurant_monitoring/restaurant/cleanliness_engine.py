# restaurant_monitoring/runtime/business/cleanliness/cleanliness_engine.py
"""
Cleanliness Engine — Tracks table cleanliness cycles.
"""

import cv2

class TableCleanlinessState:
    VALID_STATES = {"CLEAN", "OCCUPIED", "TEMPORARY_ABSENCE", "DIRTY"}

    def __init__(self, table_id: str):
        self.table_id = table_id
        self.state = "CLEAN"
        self.absent_since = None


class CleanlinessEngine:
    def __init__(self, table_ids: list):
        self.tables = {tid: TableCleanlinessState(tid) for tid in table_ids}

    def detect_dirty_objects(self, pts, raw_detections) -> int:
        if pts is None or len(pts) == 0 or raw_detections is None:
            return 0
        count = 0
        tableware_classes = {
            'bottle', 'cup', 'fork', 'knife', 'spoon', 'bowl',
            'banana', 'apple', 'sandwich', 'orange', 'broccoli',
            'carrot', 'hot_dog', 'pizza', 'donut', 'cake'
        }
        for det in raw_detections:
            label = ""
            if hasattr(det, 'label'):
                if hasattr(det.label, 'name'):
                    label = det.label.name
                else:
                    label = str(det.label)
            if label in tableware_classes:
                if hasattr(det, 'box'):
                    box = det.box
                elif hasattr(det, 'bbox'):
                    box = det.bbox
                else:
                    continue
                cx = (box[0] + box[2]) / 2.0
                cy = (box[1] + box[3]) / 2.0
                if cv2.pointPolygonTest(pts, (cx, cy), False) >= 0:
                    count += 1
        return count

    def get_state(self, table_id: str) -> dict:
        if table_id in self.tables:
            return {"state": self.tables[table_id].state}
        return {"state": "CLEAN"}

    def update(self, table_id: str, is_occupied: bool, waiter_present: bool,
               dirty_object_count: int, frame_time: float) -> bool:
        if table_id not in self.tables:
            self.tables[table_id] = TableCleanlinessState(table_id)

        t = self.tables[table_id]
        old_state = t.state

        if t.state == "CLEAN":
            if is_occupied:
                t.state = "OCCUPIED"

        elif t.state == "OCCUPIED":
            if not is_occupied:
                t.state = "TEMPORARY_ABSENCE"
                t.absent_since = frame_time

        elif t.state == "TEMPORARY_ABSENCE":
            if is_occupied:
                t.state = "OCCUPIED"
                t.absent_since = None
            else:
                if t.absent_since is not None and (frame_time - t.absent_since > 5.0):
                    t.state = "DIRTY"
                    t.absent_since = None

        elif t.state == "DIRTY":
            if is_occupied:
                t.state = "OCCUPIED"
            elif dirty_object_count == 0:
                t.state = "CLEAN"

        return t.state != old_state
