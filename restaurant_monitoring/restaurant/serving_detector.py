# restaurant_monitoring/runtime/business/tracking/serving_detector.py
"""
Serving Detector — Waiter writing (order-taking) and food-serving detection using YOLOv8 Pose.
"""
import cv2
import numpy as np


def detect_food_in_frame(frame, yolo_detections):
    """
    Extract food detections from the frame detections.
    """
    food_detections = []
    for det in yolo_detections:
        if hasattr(det, 'bbox'):
            box = det.bbox
        elif hasattr(det, 'box'):
            box = det.box
        else:
            box = det
        x1, y1, x2, y2 = box

        label_name = ""
        if hasattr(det, 'label'):
            if hasattr(det.label, 'name'):
                label_name = det.label.name
            else:
                label_name = str(det.label)

        food_detections.append({
            'class': label_name,
            'bbox': [x1, y1, x2, y2],
            'confidence': getattr(det, 'score', 1.0)
        })
    return food_detections


def detect_waiter_serving(frame, waiter_bbox, yolo_detections, keypoints):
    """
    YOLOv8-Pose keypoint-based detection for food serving.
    keypoints is a numpy array of shape (17, 3) or (17, 2) in global coordinates.
    """
    food_detections = detect_food_in_frame(frame, yolo_detections)
    waiter_x1, waiter_y1, waiter_x2, waiter_y2 = waiter_bbox

    # ── Method 1: YOLO food inside / near waiter bounding box ─────────
    waiter_food_detections = []
    for food in food_detections:
        fx1, fy1, fx2, fy2 = food['bbox']
        waiter_mid_y = waiter_y1 + (waiter_y2 - waiter_y1) * 0.5
        x_overlap = (waiter_x1 - 30 <= fx1 <= waiter_x2 + 30
                     or waiter_x1 - 30 <= fx2 <= waiter_x2 + 30)
        y_overlap = waiter_y1 - 10 <= fy1 <= waiter_mid_y + 30
        if x_overlap and y_overlap:
            waiter_food_detections.append(food)

    method1_serving = len(waiter_food_detections) > 0
    method1_food_type = waiter_food_detections[0]['class'] if method1_serving else None

    method2_serving = False
    method2_food = None
    method3_serving = False
    method4_serving = False
    is_order_taking = False
    serving_hand_pos = None

    if keypoints is not None and len(keypoints) >= 17:
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        left_elbow = keypoints[7]
        right_elbow = keypoints[8]
        left_wrist = keypoints[9]
        right_wrist = keypoints[10]

        ls_v = left_shoulder[2] if len(left_shoulder) > 2 else 1.0
        rs_v = right_shoulder[2] if len(right_shoulder) > 2 else 1.0
        le_v = left_elbow[2] if len(left_elbow) > 2 else 1.0
        re_v = right_elbow[2] if len(right_elbow) > 2 else 1.0
        lw_v = left_wrist[2] if len(left_wrist) > 2 else 1.0
        rw_v = right_wrist[2] if len(right_wrist) > 2 else 1.0

        kpt_conf = 0.25

        # Order-taking: wrists close together
        if lw_v > kpt_conf and rw_v > kpt_conf:
            dx = left_wrist[0] - right_wrist[0]
            dy = left_wrist[1] - right_wrist[1]
            wrist_dist = (dx**2 + dy**2)**0.5
            if wrist_dist < 80.0:
                is_order_taking = True

        # Pose serving: wrist above shoulder/elbow
        left_serving = False
        if lw_v > kpt_conf and ls_v > kpt_conf:
            left_serving = (left_wrist[1] < left_shoulder[1]) or (
                le_v > kpt_conf and left_wrist[1] < left_elbow[1] and left_elbow[1] < left_shoulder[1] + 50.0
            )

        right_serving = False
        if rw_v > kpt_conf and rs_v > kpt_conf:
            right_serving = (right_wrist[1] < right_shoulder[1]) or (
                re_v > kpt_conf and right_wrist[1] < right_elbow[1] and right_elbow[1] < right_shoulder[1] + 50.0
            )

        if left_serving or right_serving:
            method3_serving = True

        # Colour check near wrist
        h, w = frame.shape[:2]
        for wrist, visibility in [(left_wrist, lw_v), (right_wrist, rw_v)]:
            if visibility <= kpt_conf:
                continue

            wx, wy = int(wrist[0]), int(wrist[1])
            r = 45
            x1_crop = max(0, wx - r)
            x2_crop = min(w, wx + r)
            y1_crop = max(0, wy - r)
            y2_crop = min(h, wy + r)

            if x2_crop - x1_crop >= 10 and y2_crop - y1_crop >= 10:
                wrist_crop = frame[y1_crop:y2_crop, x1_crop:x2_crop]
                hsv_crop = cv2.cvtColor(wrist_crop, cv2.COLOR_BGR2HSV)

                white_pixels = (hsv_crop[:, :, 2] > 170) & (hsv_crop[:, :, 1] < 60)
                white_ratio = np.mean(white_pixels)

                dark_pixels = (hsv_crop[:, :, 2] < 60)
                dark_ratio = np.mean(dark_pixels)

                if white_ratio > 0.18 or dark_ratio > 0.18:
                    method4_serving = True
                    serving_hand_pos = (wx, wy)
                    break

        # Proximity to food boxes
        for wrist, visibility in [(left_wrist, lw_v), (right_wrist, rw_v)]:
            if visibility <= kpt_conf:
                continue

            wx, wy = wrist[0], wrist[1]

            for food in food_detections:
                fx1, fy1, fx2, fy2 = food['bbox']
                fcx = (fx1 + fx2) / 2.0
                fcy = (fy1 + fy2) / 2.0
                distance = ((wx - fcx) ** 2 + (wy - fcy) ** 2) ** 0.5
                if distance < 80.0:
                    method2_serving = True
                    method2_food = food['class']
                    if serving_hand_pos is None:
                        serving_hand_pos = (int(wx), int(wy))
                    break
            if method2_serving:
                break

    confidence = 0.0
    if method1_serving:
        confidence += 0.40
    if method2_serving:
        confidence += 0.50
    if method4_serving:
        confidence += 0.35
    if method3_serving:
        confidence += 0.15

    is_serving = confidence >= 0.50
    if is_order_taking and not method2_serving:
        is_serving = False

    if serving_hand_pos is None and (method3_serving or method2_serving) and keypoints is not None and len(keypoints) >= 17:
        left_wrist = keypoints[9]
        right_wrist = keypoints[10]
        lw_v = left_wrist[2] if len(left_wrist) > 2 else 1.0
        rw_v = right_wrist[2] if len(right_wrist) > 2 else 1.0
        
        if lw_v > 0.25 and rw_v > 0.25:
            chosen = left_wrist if left_wrist[1] > right_wrist[1] else right_wrist
            serving_hand_pos = (int(chosen[0]), int(chosen[1]))

    food_type = (
        method2_food
        or method1_food_type
        or ("plate" if method4_serving else "food")
    )

    return {
        'is_serving': is_serving,
        'is_order_taking': is_order_taking,
        'confidence': confidence,
        'serving_hand_pos': serving_hand_pos,
        'food_type': food_type,
        'methods': {
            'food_detection': method1_serving,
            'hand_detection': method2_serving,
            'pose_detection': method3_serving,
            'colour_near_wrist': method4_serving,
        }
    }
