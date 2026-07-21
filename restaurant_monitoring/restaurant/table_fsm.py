# restaurant_monitoring/runtime/business/fsm/table_fsm.py
"""
Deterministic Table State Machine — Production Restaurant Analytics.
"""
import uuid
from runtime.config_loader import CONFIG


class TableStateFSM:
    # Linear lifecycle — no skipping, no backward transitions.
    LIFECYCLE = [
        "EMPTY",
        "OCCUPIED",
        "ORDER_TAKEN",        # transient checkpoint
        "WAITING_FOR_FOOD",
        "FOOD_SERVED",        # transient confirmation (auto-advance to DINING)
        "DINING",
        "CUSTOMER_LEFT",
        "DIRTY",
        "CLEAN",
    ]

    VALID_TRANSITIONS = {
        "UNKNOWN":         {"EMPTY", "WAITING_FOR_FOOD", "DIRTY"},  # warm-up bootstrap
        "EMPTY":           {"OCCUPIED"},
        "OCCUPIED":        {"ORDER_TAKEN", "CUSTOMER_LEFT"},
        "ORDER_TAKEN":     {"WAITING_FOR_FOOD", "CUSTOMER_LEFT"},                    # transient
        "WAITING_FOR_FOOD": {"FOOD_SERVED", "CUSTOMER_LEFT"},
        "FOOD_SERVED":     {"DINING"},                              # transient
        "DINING":          {"CUSTOMER_LEFT"},
        "CUSTOMER_LEFT":   {"DIRTY"},
        "DIRTY":           {"CLEAN"},
        "CLEAN":           {"EMPTY"},
    }

    def __init__(self, table_id: str):
        self.table_id = table_id
        self.state = "UNKNOWN"
        self.previous_state = None
        self.state_start_time = 0.0
        self.session_start_times = {}

        # ── Warm-up tracking ────────────────────────────────────────────
        self.warm_up_complete = False
        self.first_frame_time = None
        self.warm_up_occupancy_frames = 0
        self.warm_up_dirty_frames = 0
        self.warm_up_total_frames = 0

        # ── Business Timers ─────────────────────────────────────────────
        self.customer_time_start = None
        self.customer_time_stop = None
        self.waiting_time_start = None
        self.waiting_time_stop = None
        self.dining_time_start = None
        self.dining_time_stop = None

        self.occupancy_start_time = None
        self.order_confirmed_time = None
        self.food_wait_start_time = None
        self.food_served_time = None
        self.customer_left_time = None
        self.dirty_start_time = None
        self.clean_time = None

        # ── Waiter ownership ────────────────────────────────────────────
        self.order_taken_waiter_id = None

        # ── Session / logging state ─────────────────────────────────────
        self.session_uuid = None
        self._last_known_session_uuid = None
        self.order_logged = False

        # ── Presence tracking for guard evaluation ──────────────────────
        self.customer_present_start_time = None
        self.customer_absent_start_time = None

        # ── Gesture / order-taking accumulator ──────────────────────────
        self.gesture_window = []
        self.last_active_gesture_time = None

        # ── FOOD_SERVED confirmation buffer ─────────────────────────────
        self.food_served_confirmation_start = None
        self.food_served_fired = False

        # ── FOOD_SERVED auto-advance ─────────────────────────────────────
        self._food_served_advance_pending = False

    def can_transition(self, current: str, new_state: str) -> bool:
        if current == new_state:
            return False
        return new_state in self.VALID_TRANSITIONS.get(current, set())

    def transition_to(self, new_state: str, frame_time: float, trigger: str,
                      db_manager=None, session_uuid=None) -> bool:
        if not self.can_transition(self.state, new_state):
            print(
                f"[FSM WARNING] Invalid transition: {self.state} -> {new_state} "
                f"for table {self.table_id} at {frame_time:.1f}s. Rejected."
            )
            return False

        old_state = self.state
        self.previous_state = old_state
        self.state = new_state
        self.state_start_time = frame_time

        if session_uuid is not None:
            self.session_uuid = session_uuid
            self._last_known_session_uuid = session_uuid
        elif new_state in ("OCCUPIED", "EMPTY"):
            self.session_uuid = None
            self._last_known_session_uuid = None
        else:
            self.session_uuid = self._last_known_session_uuid

        if new_state == "OCCUPIED":
            if session_uuid and session_uuid in self.session_start_times:
                self.customer_time_start = self.session_start_times[session_uuid]
            else:
                self.customer_time_start = frame_time
                if session_uuid:
                    self.session_start_times[session_uuid] = frame_time
            self.customer_time_stop = None
            self.waiting_time_start = None
            self.waiting_time_stop = None
            self.dining_time_start = None
            self.dining_time_stop = None
            self.occupancy_start_time = self.customer_time_start
            self.order_confirmed_time = None
            self.food_wait_start_time = None
            self.food_served_time = None
            self.customer_left_time = None
            self.dirty_start_time = None
            self.clean_time = None
            self.order_logged = False
            self.food_served_fired = False
            self.order_taken_waiter_id = None
            self.food_served_confirmation_start = None

        elif new_state == "ORDER_TAKEN":
            self.waiting_time_start = frame_time
            self.order_confirmed_time = frame_time
            self.food_wait_start_time = frame_time

        elif new_state == "WAITING_FOR_FOOD":
            pass

        elif new_state == "FOOD_SERVED":
            self.waiting_time_stop = frame_time
            self.dining_time_start = frame_time
            self.food_served_time = frame_time
            self._food_served_advance_pending = True

        elif new_state == "DINING":
            pass

        elif new_state == "CUSTOMER_LEFT":
            self.customer_time_stop = frame_time
            self.dining_time_stop = frame_time
            self.customer_left_time = frame_time

        elif new_state == "DIRTY":
            self.dirty_start_time = frame_time

        elif new_state == "CLEAN":
            self.clean_time = frame_time

        elif new_state == "EMPTY":
            self.customer_time_start = None
            self.customer_time_stop = None
            self.waiting_time_start = None
            self.waiting_time_stop = None
            self.dining_time_start = None
            self.dining_time_stop = None
            self.occupancy_start_time = None
            self.order_confirmed_time = None
            self.food_wait_start_time = None
            self.food_served_time = None
            self.customer_left_time = None
            self.dirty_start_time = None
            self.clean_time = None
            self.order_logged = False
            self.food_served_fired = False
            self.order_taken_waiter_id = None
            self.food_served_confirmation_start = None

        print(
            f"[FSM] Table {self.table_id}: {old_state} -> {new_state} "
            f"at {frame_time:.1f}s  trigger={trigger}"
        )

        if db_manager and old_state != "UNKNOWN":
            db_manager.log_table_state(
                table_id=self.table_id,
                new_state=new_state,
                start_time=frame_time,
                previous_state=old_state,
                trigger=trigger,
                event_id=str(uuid.uuid4()),
                confidence=1.0,
                session_uuid=session_uuid
            )
            if new_state == "DINING":
                db_manager.update_waiter_food_served(self.table_id, frame_time)

        return True

    def force_sequence_to(self, target_state: str, frame_time: float,
                          trigger_suffix: str, db_manager=None,
                          session_uuid=None):
        seq = self.LIFECYCLE
        try:
            start_idx = seq.index(self.state)
            target_idx = seq.index(target_state, start_idx)
        except ValueError:
            return

        for i in range(start_idx, target_idx):
            next_state = seq[i + 1]
            trigger = f"AUTO_{next_state}_{trigger_suffix}"
            self.transition_to(next_state, frame_time, trigger, db_manager, session_uuid)

    def update(self,
               customer_present: bool,
               waiter_present: bool,
               is_writing: bool,
               is_serving: bool,
               dirty_object_count: int,
               frame_time: float,
               db_manager=None,
               session_uuid=None,
               serving_waiter_id: str = None,
               plate_in_roi: bool = False,
               serving_confidence: float = 0.0):

        config = CONFIG.get("fsm", {})

        # ── Phase 1: Warm-Up ────────────────────────────────────────────
        if not self.warm_up_complete:
            if self.first_frame_time is None:
                self.first_frame_time = frame_time
            self.warm_up_total_frames += 1
            if customer_present:
                self.warm_up_occupancy_frames += 1
            if dirty_object_count >= 1:
                self.warm_up_dirty_frames += 1

            if frame_time - self.first_frame_time >= config.get("warm_up_period_seconds", 5.0):
                self.warm_up_complete = True
                occ_ratio = self.warm_up_occupancy_frames / self.warm_up_total_frames
                dirty_ratio = self.warm_up_dirty_frames / self.warm_up_total_frames

                if occ_ratio >= 0.5:
                    initial_state = "WAITING_FOR_FOOD"
                    self.customer_time_start = self.first_frame_time
                    self.occupancy_start_time = self.first_frame_time
                    self.waiting_time_start = self.first_frame_time
                    self.order_confirmed_time = self.first_frame_time
                    self.food_wait_start_time = self.first_frame_time
                elif dirty_ratio >= 0.5:
                    initial_state = "DIRTY"
                    self.dirty_start_time = self.first_frame_time
                else:
                    initial_state = "EMPTY"

                self.state = initial_state
                self.state_start_time = frame_time
                self.session_uuid = session_uuid
                print(f"[FSM INIT] Table {self.table_id} warm-up complete -> {self.state}")
            return

        # ── Phase 2: Transient auto-advances ───────────────────────────
        if self.state == "ORDER_TAKEN":
            self.transition_to(
                "WAITING_FOR_FOOD", frame_time,
                "ORDER_TAKEN_AUTO_ADVANCE", db_manager, session_uuid
            )
            return

        if self.state == "FOOD_SERVED" and self._food_served_advance_pending:
            self._food_served_advance_pending = False
            self.transition_to(
                "DINING", frame_time,
                "FOOD_SERVED_AUTO_ADVANCE", db_manager, session_uuid
            )
            return

        # ── Phase 3: Normal state transitions ───────────────────────────

        # ── EMPTY ────────────────────────────────────────────────────────
        if self.state == "EMPTY":
            if customer_present:
                if self.customer_present_start_time is None:
                    self.customer_present_start_time = frame_time
                elif (frame_time - self.customer_present_start_time
                        >= config.get("occupancy_validation_seconds", 1.0)):
                    if self.transition_to(
                            "OCCUPIED", frame_time, "CUSTOMER_SEATED",
                            db_manager, session_uuid):
                        self.customer_present_start_time = None
            else:
                self.customer_present_start_time = None

        # ── OCCUPIED ─────────────────────────────────────────────────────
        elif self.state == "OCCUPIED":
            if customer_present:
                self.customer_absent_start_time = None
                is_valid_gesture = waiter_present and is_writing
                if is_valid_gesture:
                    self.last_active_gesture_time = frame_time
                self.gesture_window.append((frame_time, is_valid_gesture))

                self.gesture_window = [
                    (t, v) for t, v in self.gesture_window
                    if t >= frame_time - config.get("gesture_validation_window_seconds", 3.0)
                ]
                if (self.last_active_gesture_time is not None
                        and frame_time - self.last_active_gesture_time
                        > config.get("gesture_dropout_tolerance_seconds", 1.5)):
                    self.gesture_window = []
                    self.last_active_gesture_time = None

                if len(self.gesture_window) > 0:
                    ratio = sum(1 for _, v in self.gesture_window if v) / len(self.gesture_window)
                    if ratio >= config.get("gesture_acceptance_ratio", 0.65):
                        self.order_taken_waiter_id = serving_waiter_id
                        if self.transition_to(
                                "ORDER_TAKEN", frame_time, "ORDER_CONFIRMED",
                                db_manager, session_uuid):
                            self.gesture_window = []
                            self.last_active_gesture_time = None
            else:
                if self.customer_absent_start_time is None:
                    self.customer_absent_start_time = frame_time
                elif (frame_time - self.customer_absent_start_time
                        >= config.get("customer_exit_timeout_seconds", 8.0)):
                    self.transition_to(
                        "CUSTOMER_LEFT", frame_time, "CUSTOMER_LEFT_BEFORE_ORDER",
                        db_manager, session_uuid
                    )
                    self.customer_absent_start_time = None

        # ── WAITING_FOR_FOOD ─────────────────────────────────────────────
        elif self.state == "WAITING_FOR_FOOD":
            if not self.food_served_fired and is_serving:
                waiter_ok = (
                    self.order_taken_waiter_id is None
                    or serving_waiter_id is None
                    or serving_waiter_id == self.order_taken_waiter_id
                )
                plate_ok = plate_in_roi
                conf_ok = serving_confidence >= config.get("food_served_min_confidence", 0.45)

                if waiter_ok and plate_ok and conf_ok:
                    if self.food_served_confirmation_start is None:
                        self.food_served_confirmation_start = frame_time
                        print(f"[FSM] Table {self.table_id}: FOOD_SERVED confirmation started at {frame_time:.1f}s")
                    elif (frame_time - self.food_served_confirmation_start
                            >= config.get("food_served_confirmation_seconds", 0.5)):
                        self.food_served_fired = True
                        self.transition_to(
                            "FOOD_SERVED", frame_time, "FOOD_SERVED_CONFIRMED",
                            db_manager, session_uuid
                        )
                else:
                    if self.food_served_confirmation_start is not None:
                        print(
                            f"[FSM] Table {self.table_id}: FOOD_SERVED confirmation reset "
                            f"(waiter_ok={waiter_ok}, plate_ok={plate_ok}, conf_ok={conf_ok})"
                        )
                    self.food_served_confirmation_start = None
            else:
                if not is_serving:
                    self.food_served_confirmation_start = None

            if customer_present:
                self.customer_absent_start_time = None
            else:
                if self.customer_absent_start_time is None:
                    self.customer_absent_start_time = frame_time
                elif (frame_time - self.customer_absent_start_time
                        >= config.get("customer_exit_timeout_seconds", 8.0)):
                    if not self.food_served_fired:
                        self.transition_to(
                            "CUSTOMER_LEFT", frame_time, "CUSTOMER_LEFT_WHILE_WAITING",
                            db_manager, session_uuid
                        )
                        self.customer_absent_start_time = None

        # ── DINING ───────────────────────────────────────────────────────
        elif self.state == "DINING":
            if not customer_present:
                if self.customer_absent_start_time is None:
                    self.customer_absent_start_time = frame_time
                elif (frame_time - self.customer_absent_start_time
                        >= config.get("customer_exit_timeout_seconds", 8.0)):
                    if self.transition_to(
                            "CUSTOMER_LEFT", frame_time, "CUSTOMER_LEFT",
                            db_manager, session_uuid):
                        self.customer_absent_start_time = None
            else:
                self.customer_absent_start_time = None

        # ── CUSTOMER_LEFT ─────────────────────────────────────────────────
        elif self.state == "CUSTOMER_LEFT":
            self.transition_to(
                "DIRTY", frame_time, "TABLE_NOW_DIRTY",
                db_manager, self._last_known_session_uuid
            )

        # ── DIRTY ────────────────────────────────────────────────────────
        elif self.state == "DIRTY":
            time_in_dirty = frame_time - self.state_start_time
            min_dirty = config.get("dirty_table_min_seconds", 10.0)
            timeout_secs = config.get("dirty_table_timeout_minutes", 30.0) * 60
            if (dirty_object_count == 0 and time_in_dirty >= min_dirty) \
                    or time_in_dirty >= timeout_secs:
                self.transition_to(
                    "CLEAN", frame_time, "TABLE_CLEANED",
                    db_manager, self._last_known_session_uuid
                )

        # ── CLEAN ────────────────────────────────────────────────────────
        elif self.state == "CLEAN":
            clean_validation = config.get("clean_validation_seconds", 5.0)
            if frame_time - self.state_start_time >= clean_validation:
                self.transition_to(
                    "EMPTY", frame_time, "VACANT",
                    db_manager, self._last_known_session_uuid
                )


class TableFSMManager:
    def __init__(self, table_ids: list):
        self.tables = {tid: TableStateFSM(tid) for tid in table_ids}

    def update(self, table_id: str, customer_present: bool, waiter_present: bool,
               is_writing: bool, is_serving: bool, dirty_object_count: int,
               frame_time: float, db_manager=None, session_uuid=None,
               serving_waiter_id: str = None, plate_in_roi: bool = False,
               serving_confidence: float = 0.0):
        if table_id not in self.tables:
            self.tables[table_id] = TableStateFSM(table_id)
        self.tables[table_id].update(
            customer_present=customer_present,
            waiter_present=waiter_present,
            is_writing=is_writing,
            is_serving=is_serving,
            dirty_object_count=dirty_object_count,
            frame_time=frame_time,
            db_manager=db_manager,
            session_uuid=session_uuid,
            serving_waiter_id=serving_waiter_id,
            plate_in_roi=plate_in_roi,
            serving_confidence=serving_confidence,
        )

    def get_state(self, table_id: str) -> dict:
        if table_id in self.tables:
            t = self.tables[table_id]
            return {"state": t.state, "occupied_start_time": t.occupancy_start_time}
        return {"state": "UNKNOWN", "occupied_start_time": None}

    def get_all_states(self) -> dict:
        result = {}
        for tid, t in self.tables.items():
            result[tid] = {
                "state": t.state,
                "previous_state": t.previous_state,
                "state_start_time": t.state_start_time,
                "warm_up_complete": t.warm_up_complete,
                "customer_time_start": t.customer_time_start,
                "customer_time_stop": t.customer_time_stop,
                "waiting_time_start": t.waiting_time_start,
                "waiting_time_stop": t.waiting_time_stop,
                "dining_time_start": t.dining_time_start,
                "dining_time_stop": t.dining_time_stop,
                "occupancy_start_time": t.occupancy_start_time,
                "order_confirmed_time": t.order_confirmed_time,
                "food_wait_start_time": t.food_wait_start_time,
                "food_served_time": t.food_served_time,
                "customer_left_time": t.customer_left_time,
                "dirty_start_time": t.dirty_start_time,
                "clean_time": t.clean_time,
                "session_uuid": t.session_uuid,
                "food_served_fired": t.food_served_fired,
            }
        return result
