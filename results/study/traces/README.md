# Timeline files

Nine gzip-compressed Chrome trace JSON files cover the first 12 steps of seed 107, including the first streaming launch and delayed receive. Time is in **simulated microseconds**. Each file has model, codec and link tracks. Header payload, framing and the active coordinate count are available in event arguments where applicable. Byte counts in the full [score table](../scores.csv) cover the entire run to the respective target or cap.

For example, decompress `campus5-carrier.json.gz` and open its JSON file in a local Chrome trace-compatible viewer. Open `campus5-dense_scheduled.json.gz` for the dense-only scheduled control. The model track is shared by the two replicas at the slower sampled duration. No file was collected from a physical GPU profiler.
