# Store Headcount Pipeline — Design Note

## Approach

The pipeline uses the supplied YOLOv8 person detector and BoT-SORT with appearance-feature matching. Displayed person IDs are reconciled against torso-color histograms and recent position to reduce ID switches when tracker IDs change during close encounters. Each identity is represented by its footpoint; the 52-degree doorway line follows the previous path and is extended to the visible frame edges. A crossing must pass a spatial dead band and intersect the finite segment before it changes the count. Each confirmed crossing, including a legitimate reversal, increments its cumulative direction total; the live customer count is clamped at zero if the initial occupancy estimate is low. The first frame's visible customer occupancy seeds the live count. Later first sightings already inside are not treated as entry events, which avoids counting tracker ID fragments as new customers. Valid crossings generate the `IN`/`OUT` CSV rows, including OUT events when the live count is already zero.

## Edge cases and staff

- **Occlusion/bending:** BoT-SORT and the displayed-ID appearance matching can recover some short occlusions; a longer loss or a similar-looking person can still cause an ID switch.
- **Groups:** each detected person is tracked independently, but overlapping bodies can be merged or missed by the detector.
- **Re-entry:** a track crossing out and later crossing back in creates another event. Appearance matching is short-term, not a permanent person identity.
- **Staff:** at most one red-shirt and one dark navy-jacket candidate is labeled per frame, chosen by clothing color and position within the left billing-counter region. Detected shopkeeper identities are excluded from customer counts by default. The heuristic cannot reliably recognize hair, age, or beard, and similar clothing or occlusion may still cause mistakes.

## What failed / limitations

The original horizontal line used the centroid and raw tracker IDs, producing false reversals, event bursts, and poor recovery after missed detections. No detector/tracker can guarantee correct counts from every crowded, low-resolution CCTV frame. Staff roles cannot be inferred with certainty from a generic person model. The first-frame baseline is an estimate of people visible when this clip begins, not a count of the day's earlier arrivals.

## With more time

I would manually review a representative set of crossings, tune the line and staff region with the store operator, and compare against a frame-by-frame ground-truth count. If staff must be identified reliably, I would use an operator-maintained staff roster/zone rather than infer employment from clothing. A higher-resolution person detector and a separately validated ReID model could improve small-person detection and crowded occlusion recovery.
