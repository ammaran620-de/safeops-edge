# SafeOps Edge — Engineering Notes

## System boundary

This release contains a product-facing operator prototype, a local persistence API and testable rule-engine primitives. It does not contain an integrated detector, tracker, action-recognition model, RTSP pipeline or Jetson runtime. The separation is deliberate: a product demo must not imply that generated scene graphics are real camera evidence.

## Reference data path

```text
RTSP cameras
   │
   ▼
GStreamer / DeepStream ingest ── stream watchdog / reconnect / timestamps
   │
   ▼
Detector (YOLO-family) ── class + confidence + image-space boxes
   │
   ▼
Tracker (ByteTrack / NvDCF) ── stable track IDs + lifecycle
   │
   ├── calibrated image-to-ground transform ── metric position / velocity
   │
   └── clip sampler ── temporal action-recognition model
                   │
                   ▼
       Spatiotemporal rule engine
       ├── safety-envelope intersection / TTC estimate
       ├── zone occupancy and dwell state
       ├── behaviour cue persistence / debounce
       └── explainable weighted review score
                   │
                   ▼
       Event correlation + evidence ring buffer
                   │
                   ▼
       Operator API / audit / evidence storage / dashboard
```

## Safety-envelope calculation

For subject and equipment positions in a calibrated ground plane, define relative position `r = p_subject - p_equipment` and relative velocity `v = v_subject - v_equipment`. For a circular envelope with radius `R`, solve:

`|r + v t|² = R²`

or:

`(v·v)t² + 2(r·v)t + (r·r - R²) = 0`.

The earliest non-negative real root inside the configured prediction horizon is the estimated time until the pair enters the envelope. If the pair is already inside, the result is zero. If there is no non-negative root, no future entry is predicted within the horizon. This is a kinematic estimate, not a collision guarantee or injury probability. It assumes locally constant velocity and depends on accurate calibration and track quality.

## Risk score

`score_interaction` combines normalised factor strengths using fixed weights:

| Factor | Weight |
|---|---:|
| Proximity | 0.28 |
| Closing velocity | 0.24 |
| Zone context | 0.18 |
| Temporal persistence | 0.14 |
| Visual confidence | 0.16 |

This weighted sum is a triage heuristic. It is not trained, calibrated or interpretable as a probability. A production system should validate weights against labelled events and monitor per-site drift.

## Temporal controls

- `EventDebouncer` requires a condition to remain active for a confirmation window before emitting a single event.
- A clear window resets the emitted state, preventing frame-by-frame alert spam while allowing a later independent event.
- `ZoneDwellTracker` tracks entry times by object ID and emits once per dwell episode; an exit resets that object's dwell state.
- The local primitives reject out-of-order timestamps. A production tracker also needs explicit stream-discontinuity resets, track expiry, ID-switch handling and recovery rules.

## Coordinate and calibration discipline

- A bounding-box centre in pixels is not a ground-plane position.
- A homography is only appropriate under a valid planar-ground assumption and stable camera geometry.
- Camera movement, zoom changes, lens distortion and non-planar terrain invalidate or reduce the reliability of a fixed mapping.
- Physical separation / velocity / TTC must be withheld when calibration confidence is low.
- For multi-camera hand-off, synchronisation and cross-camera identity association are separate problems and are not implied by this prototype.

## Evaluation plan

### Perception
- Detection: class-wise precision/recall, mAP at stated IoU thresholds, small-object sensitivity.
- Tracking: HOTA / IDF1, ID switches, fragmentation, track continuity under occlusion.
- Action recognition: macro-F1, per-class recall, clip-level calibration and temporal boundary tolerance.

### Event quality
- Event precision / recall / F1 at event level.
- False alerts per camera-hour.
- Time-to-alert from first qualifying frame.
- Duplicate-event rate and event merge quality.
- Operator acknowledgement time and disposition distribution.

### Runtime
- Hardware SKU, power mode, thermals, memory and software versions.
- Input resolution, codec, FPS, stream count and camera/network profile.
- Warm-up and steady-state duration.
- p50/p95/p99 end-to-end latency, throughput, dropped frames and recovery after stream interruption.
- FP32 / FP16 / INT8 quality-performance trade-off; INT8 requires calibration data and accuracy validation.

No benchmark is published by this prototype. Every reported number must come from a repeatable run on the declared hardware and dataset split.

## Privacy and human oversight

- Use event-centric crops and short rolling buffers where operationally suitable.
- Apply purpose limitation, lawful basis, retention limits and access control appropriate to the deployment jurisdiction.
- Avoid biometric identification and face recognition unless separately justified, approved and legally reviewed.
- Keep raw evidence access auditable.
- Treat model output as a review cue; authorised people confirm context and disposition.
