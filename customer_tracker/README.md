# Store Entry and Headcount Pipeline

This project processes the supplied CCTV video, draws anonymous person tracks and a door-specific counting line, and writes an annotated MP4 plus an event CSV.

## Setup

Use Python 3.10 or later. From this folder, install dependencies:

```powershell
python -m pip install -r requirements.txt
```

The supplied `yolov8n.pt` model is used locally. BoT-SORT uses the detector's appearance features for anonymous short-term re-identification; no face recognition or named identity is used.

## Run *******************

STEP 01 -> python -m pip install -r requirements.txt

STEP 02 -> python customer_tracker.py --video cctv_hd.mp4 --model yolov8n.pt --output-vid output.mp4 --output-csv events.csv

"""*Just run the above two commands in the Visual Studio Code at New terminal.*"""

**************************
## powershell
The defaults use `cctv_hd.mp4` and write `output.mp4` and `events.csv` in this folder:

```powershell
python customer_tracker.py
```

To select paths explicitly:

```powershell
STEP 02 -> python customer_tracker.py --video cctv_hd.mp4 --model yolov8n.pt --output-vid output.mp4 --output-csv events.csv
```

CSV event timestamps use the camera's `HH:MM:SS` clock, anchored to the first frame (`11:12:43` for the supplied clip). If processing another video, pass its first-frame clock with `--clock-start HH:MM:SS`.

The default entrance line follows the same 52-degree doorway path and is extended to the visible frame edges. The checkout search region is limited to the left billing counter. For another camera or a different door position, set line endpoints and the staff region in pixels:

```powershell
python customer_tracker.py --line 1269 399 1019 719 --store-side positive --staff-zone 0 72 165 490
```

The side of the directed line that represents the store is `positive` by default; use `--store-side negative` if the camera/line orientation differs. Increase `--imgsz` or adjust `--confidence` if small or partially hidden people are consistently missed. Staff are excluded from customer counts by default; `--include-staff` adds them to the count while keeping their boxes orange.

Use `--max-seconds 20` to make a short test render before processing the complete clip.

## Outputs

- `output.mp4`: original-size video with track IDs, short trails, a red door line, customer boxes in green, staff boxes in orange, and running IN/OUT/customer-headcount overlays.
- `events.csv`: `timestamp,person_id,event,headcount`; one row is written for each accepted IN/OUT crossing.

The first-frame customer occupancy seeds the live count; detections that first appear inside later are not counted as new entries unless their track crosses the line. Every confirmed crossing of the finite line updates the cumulative IN/OUT totals, including a legitimate reversal; the live headcount is clamped at zero when its starting estimate is low. CSV timestamps are clock time in `HH:MM:SS`, derived from the first-frame clock plus video elapsed time.

## Staff and accuracy notes

At most one red-shirt and one dark navy-jacket shopkeeper are labeled per frame, selected by clothing color and their left billing-counter positions. Hair color, age, and beard are not reliably inferable from this generic person detector, so review the rendered video for role mistakes.

Displayed person IDs are stabilized across short tracker-ID swaps using torso appearance and recent position. This cannot guarantee identity through long occlusion, similar clothing, crowded overlaps, or a full tracker reset. Closely packed groups may still be merged or missed by the detector. This is a camera-based estimate; verify the rendered line and event CSV before using counts operationally.
