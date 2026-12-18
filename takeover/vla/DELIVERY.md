# VLA takeovers

Read `INDEX.jsonl` or `INDEX.tsv` from this directory. File and evidence links are relative to this VLA root. Each replay contains three camera clips, the applied expert actions and realized robot states in the suffix, the takeover snapshot, and the realized rigid-body trace through the terminal step. Each clip has H frames for H actions and begins after the first suffix action.

The original outer and inner `rerender.json` receipts retain their source SHA256. The outer `result` is relative to the outer receipt. The inner clip, suffix, snapshot, and trace links are relative to the inner receipt. Its `cell`, `npz`, `objstate`, and runtime paths record inputs and locations at execution time. See `evidence/source-provenance.jsonl` for historical paths and hashes used for audit. The released full-decode evidence in `evidence/qa.jsonl` is bound to the shipped camera hashes.

Run `sha256sum -c SHA256SUMS` from this directory to verify the packaged tree.
