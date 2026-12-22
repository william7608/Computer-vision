"""
ocr/benchmark.py

Measures real per-image latency and throughput for the pipeline, split out by
stage (binarise+segment vs. classify), rather than quoting a single "10 minutes
to train" number and leaving inference speed unmeasured. Handy for deciding
whether this could run on a phone, a low-end classroom PC, or needs a server.

ASSUMED INTEGRATION POINTS (adjust to your real function names):
  - ocr.segment.segment_image(image) -> list of letter crops
  - ocr.model.load_model(path) -> model with .predict(crop) -> label
  - ocr.reader.read_image(path, model, word_list=None) -> full end-to-end call,
      used for the "end-to-end" timing pass

Usage:
    python -m ocr.benchmark --model models/joint.pt --images samples/*.png --runs 20

Outputs to stdout:
    - per-stage mean / median / p95 latency in ms
    - end-to-end throughput (images/sec)
    - a CSV of raw per-run timings, if --csv is given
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
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", required=True, help="glob pattern, e.g. samples/*.png")
    parser.add_argument("--runs", type=int, default=20, help="measured runs per image")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--csv", help="optional path to dump raw per-run timings")
    args = parser.parse_args()

    image_paths = sorted(glob.glob(args.images))
    if not image_paths:
        raise SystemExit(f"no images matched pattern: {args.images}")

    # ADAPT: swap for your real module paths if different
    from ocr.model import load_model
    from ocr.segment import segment_image
    from ocr.reader import read_image
    from PIL import Image

    model = load_model(args.model)

    segment_timings = []
    classify_timings = []
    end_to_end_timings = []
    csv_rows = []

    for path in image_paths:
        image = Image.open(path)

        seg_times = time_stage(segment_image, image, runs=args.runs, warmup=args.warmup)
        segment_timings.extend(seg_times)

        crops = segment_image(image)
        if crops:
            # time classifying the first crop as a representative single-letter cost
            clf_times = time_stage(model.predict, crops[0], runs=args.runs, warmup=args.warmup)
            classify_timings.extend(clf_times)

        e2e_times = time_stage(read_image, path, model, runs=args.runs, warmup=args.warmup)
        end_to_end_timings.extend(e2e_times)

        for t in e2e_times:
            csv_rows.append({"image": path, "stage": "end_to_end", "ms": t})

    def report(name, timings):
        if not timings:
            print(f"{name}: no data")
            return
        s = _stats(timings)
        print(
            f"{name:>20}: mean {s['mean']:7.2f} ms  median {s['median']:7.2f} ms  "
            f"p95 {s['p95']:7.2f} ms  min {s['min']:7.2f}  max {s['max']:7.2f}"
        )

    print(f"Benchmarked {len(image_paths)} image(s), {args.runs} runs each (+{args.warmup} warmup)\n")
    report("segment", segment_timings)
    report("classify (1 letter)", classify_timings)
    report("end-to-end", end_to_end_timings)

    if end_to_end_timings:
        mean_s = statistics.mean(end_to_end_timings) / 1000.0
        print(f"\nThroughput: {1.0 / mean_s:.2f} images/sec (end-to-end, single-threaded)")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "stage", "ms"])
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nRaw timings written to {args.csv}")


if __name__ == "__main__":
    main()
