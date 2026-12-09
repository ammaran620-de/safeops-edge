# Technical demonstration walkthrough

A concise review sequence for a Computer Vision engineering interview.

## 1. Command center

Start with the site workload and event distribution. Explain that the scene panels are generated illustrations and that the camera wall is a product-flow simulation, not a live RTSP connection.

## 2. Controlled scenario

Run the forklift–pedestrian near-miss scenario. Show how a synthetic event enters the incident register with track IDs, context, timeline and review factors. Explain the event lifecycle and why temporal confirmation is used to suppress frame-level alert spam.

## 3. Incident investigation

Open the new event, inspect its evidence context, assign an owner, add an operator note and change its disposition. Explain why the model output is treated as a review cue and not an autonomous safety decision.

## 4. Risk intelligence

Change the local rule thresholds. Explain the distinction between image-space geometry and calibrated ground-plane metres. Only call a value physical TTC when camera calibration and tracking quality support that interpretation.

## 5. Camera fleet

Register a camera metadata record and export the registry. RTSP credentials are deliberately not stored in this prototype.

## 6. Analytics and governance

Export the incident register and audit log. Clarify that browser audit entries are locally editable and are not an immutable compliance record.

## 7. Models and runtime

Walk through the proposed ingest → detection → tracking → spatial/temporal reasoning → event correlation → evidence workflow. The benchmark panel deliberately reports "not measured" until a model is run on a named hardware and input profile.

## Questions to invite

- How would the team handle variable camera geometry and calibration drift?
- What event-level metrics matter more than frame-level mAP for this use case?
- How should track loss, ID switches and stream reconnects affect event state?
- Which Jetson or GPU SKU and stream profile should be the deployment baseline?
- What are the site-specific privacy, retention and review requirements?
