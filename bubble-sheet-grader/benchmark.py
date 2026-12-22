"""
omr/benchmark.py

Measures real per-stage latency for the grading pipeline (marker detection,
rectification, bubble reading, end-to-end) instead of leaving speed
unmeasured. Useful for deciding whether this can run live during an exam
session on a laptop, or needs to be a batch job run overnight.

ASSUMED INTEGRATION POINTS (adjust to your real function names/signatures —
these are inferred from the pipeline description in README.md, not read from
your actual source):
  - omr.rectify.find_markers(image) -> marker quad centres
  - omr.rectify.rectify(image, markers) -> flat 1000x1414 image
  - omr.bubbles.read_bubbles(rectified_image) -> per-question fill readings
  - omr.pipeline.grade_sheet(image_path, key_path) -> full result object
      (this is the one used for the "end-to-end" timing pass)

Only the lines marked "# ADAPT" need to change if your real signatures differ;
the timing/reporting logic does not depend on your internals.

Usage:
    python -m omr.benchmark --key keys/quiz1_key.json --images samples/*.jpg --runs 20

Outputs to stdout:
    - per-stage mean / median / p95 latency in ms
    - end-to-end throughput (sheets/sec, single-threaded)
    - optional CSV of raw per-run timings with --csv
"""
import argparse
import csv
import glob
import statistics
import time


def _stats(times_ms):
    return {
        "mean": statistics.mean(times_ms),
        "median": statistics.median(times_ms),
        "p95": sorted(times_ms)[int(len(times_ms) * 0.95) - 1] if len(times_ms) > 1 else times_ms[0],
        "min": min(times_ms),
        "max": max(times_ms),
    }


def time_stage(fn, *args, runs=20, warmup=3):
    """Runs fn(*args) `warmup` times unmeasured, then `runs` times measured.
    Returns a list of per-call durations in milliseconds."""
    for _ in range(warmup):
        fn(*args)
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        fn(*args)
        timings.append((time.perf_counter() - start) * 1000.0)
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True, help="path to the answer key JSON")
    parser.add_argument("--images", required=True, help="glob pattern, e.g. samples/*.jpg")
    parser.add_argument("--runs", type=int, default=20, help="measured runs per sheet")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--csv", help="optional path to dump raw per-run timings")
    args = parser.parse_args()

    image_paths = sorted(glob.glob(args.images))
    if not image_paths:
        raise SystemExit(f"no images matched pattern: {args.images}")

    # ADAPT: swap for your real module paths if different
    from omr.rectify import find_markers, rectify
    from omr.bubbles import read_bubbles
    from omr.pipeline import grade_sheet
    from PIL import Image
    import numpy as np

    marker_timings = []
    rectify_timings = []
    bubble_timings = []
    end_to_end_timings = []
    csv_rows = []

    for path in image_paths:
        image = np.array(Image.open(path).convert("RGB"))

        m_times = time_stage(find_markers, image, runs=args.runs, warmup=args.warmup)
        marker_timings.extend(m_times)

        markers = find_markers(image)

        r_times = time_stage(rectify, image, markers, runs=args.runs, warmup=args.warmup)
        rectify_timings.extend(r_times)

        rectified = rectify(image, markers)

        b_times = time_stage(read_bubbles, rectified, runs=args.runs, warmup=args.warmup)
        bubble_timings.extend(b_times)

        e2e_times = time_stage(grade_sheet, path, args.key, runs=args.runs, warmup=args.warmup)
        end_to_end_timings.extend(e2e_times)

        for t in e2e_times:
            csv_rows.append({"sheet": path, "stage": "end_to_end", "ms": t})

    def report(name, timings):
        if not timings:
            print(f"{name}: no data")
            return
        s = _stats(timings)
        print(
            f"{name:>22}: mean {s['mean']:7.2f} ms  median {s['median']:7.2f} ms  "
            f"p95 {s['p95']:7.2f} ms  min {s['min']:7.2f}  max {s['max']:7.2f}"
        )

    print(f"Benchmarked {len(image_paths)} sheet(s), {args.runs} runs each (+{args.warmup} warmup)\n")
    report("find markers", marker_timings)
    report("rectify", rectify_timings)
    report("read bubbles", bubble_timings)
    report("end-to-end", end_to_end_timings)

    if end_to_end_timings:
        mean_s = statistics.mean(end_to_end_timings) / 1000.0
        print(f"\nThroughput: {1.0 / mean_s:.2f} sheets/sec (end-to-end, single-threaded)")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["sheet", "stage", "ms"])
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nRaw timings written to {args.csv}")


if __name__ == "__main__":
    main()
