# restaurant_monitoring/tests/test_pipeline.py
"""
Unit tests for the Restaurant Table Monitoring SDK pipeline.
"""
import unittest
import sys
from pathlib import Path
import numpy as np

# Add project root to python path
project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

from runtime.config_loader import CONFIG, load_config
from restaurant.table_fsm import TableStateFSM, TableFSMManager
from restaurant.serving_detector import detect_waiter_serving
from database.database_manager import DatabaseManager
from restaurant.cleanliness_engine import CleanlinessEngine
from restaurant.occupancy_engine import OccupancyEngine


class TestPipelineComponents(unittest.TestCase):
    def setUp(self):
        # Force reload config
        self.cfg = load_config(project_root / "configs" / "app_config.yaml")

    def test_config_loader(self):
        """Verify that the configuration loader resolves YAML structures correctly."""
        self.assertIn("video", self.cfg)
        self.assertIn("path", self.cfg["video"])
        self.assertIn("tables", self.cfg)
        self.assertIn("fsm", self.cfg)
        self.assertIn("database", self.cfg)

    def test_table_fsm_transitions(self):
        """Verify that TableStateFSM enforces the linear table state machine lifecycle."""
        fsm = TableStateFSM(table_id="table_1")
        fsm.warm_up_complete = True
        fsm.state = "EMPTY"

        # EMPTY -> OCCUPIED
        success = fsm.transition_to("OCCUPIED", frame_time=1.0, trigger="TEST_SEAT")
        self.assertTrue(success)
        self.assertEqual(fsm.state, "OCCUPIED")

        # OCCUPIED -> ORDER_TAKEN
        success = fsm.transition_to("ORDER_TAKEN", frame_time=2.0, trigger="TEST_ORDER")
        self.assertTrue(success)
        self.assertEqual(fsm.state, "ORDER_TAKEN")

        # ORDER_TAKEN -> WAITING_FOR_FOOD
        success = fsm.transition_to("WAITING_FOR_FOOD", frame_time=3.0, trigger="TEST_WAIT")
        self.assertTrue(success)
        self.assertEqual(fsm.state, "WAITING_FOR_FOOD")

        # WAITING_FOR_FOOD -> FOOD_SERVED
        success = fsm.transition_to("FOOD_SERVED", frame_time=4.0, trigger="TEST_SERVE")
        self.assertTrue(success)
        self.assertEqual(fsm.state, "FOOD_SERVED")

        # FOOD_SERVED -> DINING
        success = fsm.transition_to("DINING", frame_time=5.0, trigger="TEST_DINING")
        self.assertTrue(success)
        self.assertEqual(fsm.state, "DINING")

        # DINING -> CUSTOMER_LEFT
        success = fsm.transition_to("CUSTOMER_LEFT", frame_time=6.0, trigger="TEST_LEFT")
        self.assertTrue(success)
        self.assertEqual(fsm.state, "CUSTOMER_LEFT")

    def test_serving_detector_logic(self):
        """Verify that serving_detector successfully classifies waiter serving and order-taking activities."""
        # Mock frame and detections
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        
        # Mock class structure for detections
        class LabelMock:
            def __init__(self, name):
                self.name = name

        class DetectionMock:
            def __init__(self, bbox, label_name):
                self.bbox = bbox
                self.label = LabelMock(label_name)
                self.score = 0.90

        # Waiter bounding box and keypoints (17 points, each [x, y, conf])
        waiter_bbox = (100, 100, 300, 500)
        
        # Scenario 1: Wrists far apart (no order-taking), no food detection
        keypoints = np.zeros((17, 3))
        # Left wrist at (120, 300), Right wrist at (280, 300) -> far apart
        keypoints[9] = [120, 300, 0.9]
        keypoints[10] = [280, 300, 0.9]
        
        res = detect_waiter_serving(frame, waiter_bbox, [], keypoints)
        self.assertFalse(res["is_serving"])
        self.assertFalse(res["is_order_taking"])

        # Scenario 2: Wrists close together -> order-taking
        keypoints[9] = [180, 300, 0.9]
        keypoints[10] = [185, 302, 0.9]
        res = detect_waiter_serving(frame, waiter_bbox, [], keypoints)
        self.assertFalse(res["is_serving"])
        self.assertTrue(res["is_order_taking"])

        # Scenario 3: Wrist near a plate -> food serving
        # Set wrist position and overlap plate box
        keypoints[9] = [500, 400, 0.9] # Wrist near plate at (520, 405)
        plate_det = DetectionMock(bbox=[500, 380, 540, 430], label_name="plate")
        
        res = detect_waiter_serving(frame, waiter_bbox, [plate_det], keypoints)
        self.assertTrue(res["is_serving"])
        self.assertEqual(res["food_type"], "plate")

    def test_database_logging(self):
        """Verify that DatabaseManager initializes and logs visits using connection pool."""
        db = DatabaseManager()
        db.initialize_db()
        db.log_waiter_visit("waiter_1", "table_1", timestamp=10.0, log_type="order taken")
        # Just ensure execution completes without SQLite exceptions

    def test_cleanliness_yolo_check(self):
        """Verify CleanlinessEngine detect_dirty_objects maps YOLO detections correctly."""
        class MockDet:
            def __init__(self, label, box):
                self.label = label
                self.box = box

        engine = CleanlinessEngine(["table_1"])
        pts = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.int32)
        
        # Object inside polygon (cup is a cleanliness class)
        inside_det = MockDet("cup", [10, 10, 30, 30])
        # Object outside polygon
        outside_det = MockDet("cup", [200, 200, 230, 230])
        # Object inside but not tableware (e.g. person)
        person_det = MockDet("person", [15, 15, 45, 45])

        count = engine.detect_dirty_objects(pts, [inside_det, outside_det, person_det])
        self.assertEqual(count, 1)

    def test_occupancy_calculations(self):
        """Verify OccupancyEngine matches table polygon bounds correctly."""
        tables_def = {
            "table_1": {
                "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
                "center": [50, 50]
            }
        }
        engine = OccupancyEngine(["table_1"], tables_def)
        
        # Test coordinates query
        table = engine._get_table_for_point((50, 50))
        self.assertEqual(table, "table_1")
        
        table_outside = engine._get_table_for_point((300, 300))
        self.assertIsNone(table_outside)


if __name__ == "__main__":
    unittest.main()
