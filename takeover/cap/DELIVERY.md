# CAP takeovers

Each task directory is a self-contained LeRobot v3 dataset. `CAP_REPLAY_OUTCOMES.jsonl` records the accepted cases. `CAP_EPISODES.json` media and terminal image paths are relative to each task directory. `replay_receipt`, `state_source`, `source_base` and paths in source provenance describe the original inputs and executions.

At 25 Hz, LeRobot row k and video frame k show the state before action k. The terminal PNG shows native step N. A restore before step k appears on row k, and the transition into that row has a false `cap.physical_transition_valid` flag.

Run `sha256sum -c SHA256SUMS` from this directory to verify the packaged tree.
