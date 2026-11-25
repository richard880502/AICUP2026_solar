# opus_track_20261124 - physical-panel tracks (2026-11-24)
Verdict: Task 1 geometric alignment works, but the "same physical panel" hypothesis is NOT supported -> Task 2 candidates withdrawn (T1/T2 JSONs were generated, then deleted from candidates/; none remain).
Pipeline: curves2.py (half-res masked NCC + silhouette IoU maps) -> glob2d.py (global X,Y per image) -> tracks.py/tracks2.py/tracks3.py (panel matching, IoU>=0.5 union-find) -> final1.py (tracks.pkl, check_*.jpg).
Evidence against physical identity: images co-registered within 0.6 px (test_083 vs test_151) show identical silhouettes but different hot spots; raw-gray NCC of 150 nearest pairs 0.66 aligned vs 0.64 one-row shift; P(blob>=70 in j | in i) lift 3.02 matched vs 3.01 one-row shift; B lift 1.07 vs 1.06.
Intermediates (curves, C2) were in /dev/shm and deleted; rerun curves2.py to regenerate. task2.py = diagnostics + candidate builder (reads c_tracks.pkl).
