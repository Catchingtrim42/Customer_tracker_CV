import argparse
import csv
from datetime import datetime, timedelta
import math
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


CUSTOMER_COLOR = (40, 220, 40)
STAFF_COLOR = (0, 165, 255)
LINE_COLOR = (0, 0, 255)
TRAIL_COLOR = (255, 190, 0)
LINE_HYSTERESIS_PX = 12


def signed_line_distance(point, line):
    (x1, y1), (x2, y2) = line
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length == 0:
        raise ValueError("The entrance line endpoints must be different.")
    return (dx * (point[1] - y1) - dy * (point[0] - x1)) / length


def crosses_segment(start, end, line):
    (x1, y1), (x2, y2) = line
    rx, ry = end[0] - start[0], end[1] - start[1]
    sx, sy = x2 - x1, y2 - y1
    denominator = rx * sy - ry * sx
    if abs(denominator) < 1e-8:
        return False
    qx, qy = x1 - start[0], y1 - start[1]
    along_track = (qx * sy - qy * sx) / denominator
    along_line = (qx * ry - qy * rx) / denominator
    return 0 <= along_track <= 1 and 0 <= along_line <= 1


def detect_crossing(previous_side, current_side, start, end, line):
    if (
        previous_side is None
        or current_side == 0
        or current_side == previous_side
        or not crosses_segment(start, end, line)
    ):
        return None
    return "IN" if current_side == 1 else "OUT"


def format_clock_timestamp(elapsed_seconds, start_clock):
    start_time = datetime.strptime(start_clock, "%H:%M:%S")
    event_time = start_time + timedelta(seconds=int(elapsed_seconds + 0.5))
    return event_time.strftime("%H:%M:%S")


def point_in_staff_zone(point, zone):
    x, y = point
    x1, y1, x2, y2 = zone
    return x1 <= x <= x2 and y1 <= y <= y2


def staff_clothing_hint(frame, box, zone):
    x1, y1, x2, y2 = box
    frame_height, frame_width = frame.shape[:2]
    center_x = (x1 + x2) / 2
    foot_y = y2
    if not point_in_staff_zone((center_x, foot_y), zone):
        return None

    box_width, box_height = x2 - x1, y2 - y1
    left = max(0, int(x1 + box_width * 0.25))
    right = min(frame_width, int(x1 + box_width * 0.75))
    top = max(0, int(y1 + box_height * 0.18))
    bottom = min(frame_height, int(y1 + box_height * 0.58))
    torso = frame[top:bottom, left:right]
    if torso.size == 0:
        return None

    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    red = (((hue <= 8) | (hue >= 172)) & (saturation >= 100) & (value >= 45))
    navy = (
        (hue >= 95)
        & (hue <= 130)
        & (saturation >= 55)
        & (value <= 135)
    )
    if float(np.mean(red)) >= 0.10:
        return "SHOPKEEPER-RED"
    if float(np.mean(navy)) >= 0.35:
        return "SHOPKEEPER-NAVY"
    return None


def staff_role_location(frame, box, role):
    x1, y1, x2, y2 = box
    frame_height, frame_width = frame.shape[:2]
    center_x = (x1 + x2) / 2
    foot_y = y2
    if role == "SHOPKEEPER-RED":
        return center_x <= frame_width * 0.12 and foot_y <= frame_height * 0.40
    if role == "SHOPKEEPER-NAVY":
        return center_x <= frame_width * 0.13 and foot_y >= frame_height * 0.38
    return False


def appearance_signature(frame, box):
    x1, y1, x2, y2 = box
    frame_height, frame_width = frame.shape[:2]
    box_width, box_height = x2 - x1, y2 - y1
    left = max(0, int(x1 + box_width * 0.2))
    right = min(frame_width, int(x1 + box_width * 0.8))
    top = max(0, int(y1 + box_height * 0.18))
    bottom = min(frame_height, int(y1 + box_height * 0.68))
    torso = frame[top:bottom, left:right]
    if torso.size == 0:
        return None

    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    signature = cv2.calcHist(
        [hsv], [0, 1, 2], None, [12, 5, 4], [0, 180, 0, 256, 0, 256]
    )
    cv2.normalize(signature, signature, norm_type=cv2.NORM_L1)
    return signature


def assign_person_ids(
    detections, frame, tracks, frame_number, max_age_frames, next_person_id
):
    signatures = []
    for raw_box, tracker_id in detections:
        box = tuple(map(int, raw_box))
        signatures.append((box, tracker_id, appearance_signature(frame, box)))

    candidates = []
    frame_height, frame_width = frame.shape[:2]
    frame_diagonal = math.hypot(frame_width, frame_height)
    same_tracker_distances = {}
    for detection_index, (_, tracker_id, signature) in enumerate(signatures):
        matching_tracks = [
            state
            for state in tracks.values()
            if state.get("last_tracker_id") == tracker_id
            and state.get("last_seen_frame") is not None
            and 0 < frame_number - state["last_seen_frame"] <= max_age_frames
        ]
        if matching_tracks and signature is None:
            same_tracker_distances[detection_index] = 0.0
        elif signature is not None:
            previous_signatures = [
                state["appearance"]
                for state in matching_tracks
                if state.get("appearance") is not None
            ]
            if previous_signatures:
                same_tracker_distances[detection_index] = min(
                    cv2.compareHist(
                        previous_signature,
                        signature,
                        cv2.HISTCMP_BHATTACHARYYA,
                    )
                    for previous_signature in previous_signatures
                )
    for detection_index, (box, tracker_id, signature) in enumerate(signatures):
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        for person_id, state in tracks.items():
            previous_frame = state.get("last_seen_frame")
            previous_signature = state.get("appearance")
            if previous_frame is None:
                continue
            age = frame_number - previous_frame
            if age <= 0 or age > max_age_frames:
                continue
            same_tracker = tracker_id == state.get("last_tracker_id")
            if signature is None:
                if not same_tracker or previous_signature is None:
                    continue
                appearance_distance = 0.0
            else:
                if previous_signature is None:
                    continue
                appearance_distance = cv2.compareHist(
                    previous_signature, signature, cv2.HISTCMP_BHATTACHARYYA
                )
            if appearance_distance > (0.85 if same_tracker else 0.45):
                continue
            same_tracker_distance = same_tracker_distances.get(detection_index)
            if (
                not same_tracker
                and same_tracker_distance is not None
                and appearance_distance + 0.18 >= same_tracker_distance
            ):
                continue

            previous_center = state.get("last_center", center)
            movement = math.dist(center, previous_center) / frame_diagonal
            cost = (
                appearance_distance * 0.80
                + min(movement, 1.0) * 0.17
                + age / max_age_frames * 0.03
                - (0.03 if same_tracker else 0.0)
            )
            candidates.append((cost, detection_index, person_id))

    assigned = {}
    used_person_ids = set()
    for _, detection_index, person_id in sorted(candidates):
        if detection_index not in assigned and person_id not in used_person_ids:
            assigned[detection_index] = person_id
            used_person_ids.add(person_id)

    results = []
    for index, (box, tracker_id, signature) in enumerate(signatures):
        person_id = assigned.get(index)
        if person_id is None:
            person_id = next_person_id
            next_person_id += 1
        results.append((box, tracker_id, person_id, signature))
    return results, next_person_id


def draw_label(frame, text, origin, color):
    x, y = origin
    y = max(y, 22)
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
    )
    cv2.rectangle(
        frame,
        (x, y - text_height - baseline - 5),
        (x + text_width + 6, y + 2),
        color,
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x + 3, y - baseline - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_counter_overlay(frame, entered, exited, headcount):
    panel_width, panel_height = 300, 72
    x, y = max(12, frame.shape[1] - panel_width - 12), 12
    panel = frame[y : y + panel_height, x : x + panel_width]
    overlay = panel.copy()
    cv2.rectangle(
        overlay, (0, 0), (panel_width - 1, panel_height - 1), (25, 25, 25), -1
    )
    cv2.addWeighted(overlay, 0.68, panel, 0.32, 0, panel)
    cv2.rectangle(
        frame,
        (x, y),
        (x + panel_width - 1, y + panel_height - 1),
        (200, 200, 200),
        1,
    )
    cv2.putText(
        frame,
        f"IN: {entered}",
        (x + 12, y + 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (40, 220, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"OUT: {exited}",
        (x + 152, y + 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (80, 120, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"LIVE CUSTOMERS: {headcount}",
        (x + 12, y + 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def build_parser():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Track anonymous people and count store entrance crossings."
    )
    parser.add_argument("--video", type=Path, default=project_dir / "cctv_hd.mp4")
    parser.add_argument("--model", type=Path, default=project_dir / "yolov8n.pt")
    parser.add_argument("--output-vid", type=Path, default=project_dir / "output.mp4")
    parser.add_argument("--output-csv", type=Path, default=project_dir / "events.csv")
    parser.add_argument(
        "--clock-start",
        default="11:12:43",
        metavar="HH:MM:SS",
        help="On-screen clock at the first video frame, used for CSV timestamps.",
    )
    parser.add_argument(
        "--line",
        nargs=4,
        type=float,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Entrance line endpoints in pixels; defaults to a diagonal across this clip's door.",
    )
    parser.add_argument(
        "--store-side",
        choices=("positive", "negative"),
        default="positive",
        help="Which side of the directed entrance line is inside the store.",
    )
    parser.add_argument(
        "--staff-zone",
        nargs=4,
        type=float,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Checkout region for staff clothing hints, in pixels.",
    )
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument(
        "--max-seconds",
        type=float,
        help="Optional processing limit for a quick test run.",
    )
    parser.add_argument(
        "--include-staff",
        action="store_true",
        help="Count staff detections too (staff boxes remain separately colored).",
    )
    return parser


def main():
    args = build_parser().parse_args()
    if not args.video.is_file():
        raise FileNotFoundError(f"Input video was not found: {args.video}")
    if not args.model.is_file():
        raise FileNotFoundError(f"YOLO model was not found: {args.model}")
    if not 0 < args.confidence < 1:
        raise ValueError("--confidence must be between 0 and 1.")
    if args.max_seconds is not None and args.max_seconds <= 0:
        raise ValueError("--max-seconds must be greater than zero.")
    try:
        datetime.strptime(args.clock_start, "%H:%M:%S")
    except ValueError as error:
        raise ValueError("--clock-start must use HH:MM:SS (24-hour) format.") from error

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("The input video has invalid dimensions.")
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError("The input video has no valid frame rate.")

    if args.line:
        line = ((args.line[0], args.line[1]), (args.line[2], args.line[3]))
    else:
        center_x = width * 0.8525
        center_y = height * 0.885
        angle = math.radians(52)
        line_extent = math.hypot(width, height)
        clipped, start, end = cv2.clipLine(
            (0, 0, width, height),
            (
                round(center_x + math.cos(angle) * line_extent),
                round(center_y - math.sin(angle) * line_extent),
            ),
            (
                round(center_x - math.cos(angle) * line_extent),
                round(center_y + math.sin(angle) * line_extent),
            ),
        )
        if not clipped:
            cap.release()
            raise RuntimeError("The default entrance line does not intersect the frame.")
        line = (start, end)
    if math.dist(line[0], line[1]) == 0:
        cap.release()
        raise ValueError("The entrance line endpoints must be different.")
    staff_zone = (
        tuple(args.staff_zone)
        if args.staff_zone
        else (0, height * 0.10, width * 0.13, height * 0.68)
    )

    args.output_vid.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output_vid),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {args.output_vid}")

    tracker_config = Path(__file__).resolve().parent / "botsort_reid.yaml"
    model = YOLO(str(args.model))
    tracks = {}
    staff_tracks = {}
    next_person_id = 1
    entered = 0
    exited = 0
    headcount = 0
    baseline_headcount = 0
    event_log = []
    frame_number = 0
    trail_length = max(2, round(fps * 1.5))

    try:
        with args.output_csv.open("w", newline="", encoding="utf-8") as csv_file:
            event_writer = csv.writer(csv_file)
            event_writer.writerow(["timestamp", "person_id", "event", "headcount"])

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp = frame_number / fps
                if args.max_seconds is not None and timestamp >= args.max_seconds:
                    break
                result = model.track(
                    frame,
                    persist=True,
                    classes=[0],
                    conf=args.confidence,
                    imgsz=args.imgsz,
                    tracker=str(tracker_config),
                    verbose=False,
                )[0]
                detections = []
                if result.boxes is not None and result.boxes.id is not None:
                    detections = list(
                        zip(
                            result.boxes.xyxy.cpu().numpy(),
                            result.boxes.id.int().cpu().tolist(),
                        )
                    )
                identified_detections, next_person_id = assign_person_ids(
                    detections,
                    frame,
                    tracks,
                    frame_number,
                    max(1, round(fps * 3)),
                    next_person_id,
                )
                staff_assignments = {}
                for staff_role in ("SHOPKEEPER-RED", "SHOPKEEPER-NAVY"):
                    candidates = []
                    target = (
                        (width * 0.07, height * 0.28)
                        if staff_role == "SHOPKEEPER-RED"
                        else (width * 0.09, height * 0.60)
                    )
                    for detection_index, (box, _, person_id, _) in enumerate(
                        identified_detections
                    ):
                        if (
                            staff_clothing_hint(frame, box, staff_zone) == staff_role
                            and staff_role_location(frame, box, staff_role)
                        ):
                            center = ((box[0] + box[2]) / 2, box[3])
                            candidates.append(
                                (math.dist(center, target), detection_index, person_id)
                            )
                    if candidates:
                        _, _, person_id = min(candidates)
                        staff_assignments[person_id] = staff_role

                for box, tracker_id, person_id, signature in identified_detections:
                    x1, y1, x2, y2 = box
                    box = (x1, y1, x2, y2)
                    footpoint = ((x1 + x2) / 2, float(y2))
                    distance = signed_line_distance(footpoint, line)
                    if args.store_side == "negative":
                        distance = -distance
                    reliable_side = (
                        1
                        if distance >= LINE_HYSTERESIS_PX
                        else -1
                        if distance <= -LINE_HYSTERESIS_PX
                        else 0
                    )
                    role = staff_assignments.get(
                        person_id, staff_tracks.get(person_id)
                    )
                    newly_identified_staff = role is not None and person_id not in staff_tracks
                    if role is not None:
                        staff_tracks[person_id] = role

                    state = tracks.get(person_id)
                    if state is None:
                        state = {
                            "point": footpoint,
                            "side_point": footpoint,
                            "side": None,
                            "trail": [],
                            "headcount_contribution": 0,
                            "baseline_inside": False,
                            "counted_inside": False,
                            "entry_events": 0,
                            "exit_events": 0,
                        }
                        tracks[person_id] = state
                    if signature is not None:
                        previous_signature = state.get("appearance")
                        if previous_signature is None:
                            state["appearance"] = signature
                        else:
                            cv2.addWeighted(
                                previous_signature,
                                0.85,
                                signature,
                                0.15,
                                0,
                                previous_signature,
                            )
                    state["last_seen_frame"] = frame_number
                    state["last_tracker_id"] = tracker_id
                    state["last_center"] = (
                        (x1 + x2) / 2,
                        (y1 + y2) / 2,
                    )
                    if newly_identified_staff and not args.include_staff:
                        headcount = max(
                            0, headcount - state["headcount_contribution"]
                        )
                        if state["baseline_inside"]:
                            baseline_headcount = max(0, baseline_headcount - 1)
                        entered = max(0, entered - state["entry_events"])
                        exited = max(0, exited - state["exit_events"])
                        state["headcount_contribution"] = 0
                        state["baseline_inside"] = False
                        state["counted_inside"] = False
                    previous_side = state["side"]
                    event = None

                    if reliable_side and previous_side is None:
                        state["side"] = reliable_side
                        state["side_point"] = footpoint
                        if (
                            reliable_side == 1
                            and frame_number == 0
                            and (role is None or args.include_staff)
                        ):
                            headcount += 1
                            baseline_headcount += 1
                            state["headcount_contribution"] += 1
                            state["baseline_inside"] = True
                            state["counted_inside"] = True
                    elif reliable_side and reliable_side != previous_side:
                        crossing_event = detect_crossing(
                            previous_side,
                            reliable_side,
                            state["side_point"],
                            footpoint,
                            line,
                        )
                        if crossing_event is not None and (
                            role is None or args.include_staff
                        ):
                            if crossing_event == "IN":
                                entered += 1
                                headcount += 1
                                state["headcount_contribution"] += 1
                                state["entry_events"] += 1
                                state["counted_inside"] = True
                            else:
                                exited += 1
                                previous_headcount = headcount
                                headcount = max(0, headcount - 1)
                                state["headcount_contribution"] += (
                                    headcount - previous_headcount
                                )
                                state["exit_events"] += 1
                                state["counted_inside"] = False
                            event = crossing_event
                        state["side"] = reliable_side
                        state["side_point"] = footpoint
                    elif reliable_side == previous_side:
                        state["side_point"] = footpoint

                    state["point"] = footpoint
                    state["trail"].append((int(footpoint[0]), int(footpoint[1])))
                    if len(state["trail"]) > trail_length:
                        state["trail"].pop(0)
                    color = STAFF_COLOR if role is not None else CUSTOMER_COLOR
                    label = f"{role or 'CUSTOMER'} ID:{person_id}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    draw_label(frame, label, (x1, y1), color)
                    cv2.circle(frame, (int(footpoint[0]), int(footpoint[1])), 4, color, -1)
                    if event:
                        event_log.append((timestamp, person_id, event))
                    if len(state["trail"]) > 1:
                        cv2.polylines(
                            frame,
                            [np.asarray(state["trail"], dtype=np.int32)],
                            False,
                            TRAIL_COLOR,
                            2,
                        )

                start = tuple(map(int, line[0]))
                end = tuple(map(int, line[1]))
                cv2.line(frame, start, end, LINE_COLOR, 3)
                midpoint = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
                line_label = (max(0, midpoint[0] - 140), max(24, midpoint[1] - 12))
                draw_label(frame, "ENTRY / EXIT LINE", line_label, LINE_COLOR)
                draw_counter_overlay(frame, entered, exited, headcount)
                writer.write(frame)
                frame_number += 1
                if frame_number % 250 == 0:
                    print(f"Processed {frame_number} frames ({timestamp:.1f}s).")

            csv_headcount = baseline_headcount
            for event_timestamp, track_id, event in event_log:
                if track_id in staff_tracks and not args.include_staff:
                    continue
                if event == "IN":
                    csv_headcount += 1
                else:
                    csv_headcount = max(0, csv_headcount - 1)
                event_writer.writerow(
                        [
                            format_clock_timestamp(event_timestamp, args.clock_start),
                            track_id,
                            event,
                            csv_headcount,
                        ]
                    )

    finally:
        cap.release()
        writer.release()

    print(f"Processed {frame_number} frames.")
    print(f"Entries: {entered}; exits: {exited}; live headcount: {headcount}.")
    print(f"Annotated video: {args.output_vid}")
    print(f"Event CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
