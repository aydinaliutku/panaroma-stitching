"""Compare the NumPy and OpenCV homography estimators on identical correspondences."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from panorama import load_images, match_features, matched_points, project_points, ransac_homography

RATIO = 0.75
THRESHOLD_PX = 3.0
ITERATIONS = 2000
SEED = 42


def benchmark(folder: Path, repeats: int) -> dict:
    cv2.setNumThreads(1)
    images, paths = load_images(folder)
    results = []
    for feature in ("orb", "sift"):
        for index, (left, right) in enumerate(zip(images, images[1:])):
            start = perf_counter()
            src, dst = matched_points(*match_features(left, right, feature, RATIO))
            matching_ms = (perf_counter() - start) * 1000
            for estimator in ("numpy", "opencv"):
                durations = []
                for _ in range(repeats):
                    start = perf_counter()
                    if estimator == "numpy":
                        transform, _ = ransac_homography(src, dst, ITERATIONS, THRESHOLD_PX, SEED)
                    else:
                        cv2.setRNGSeed(SEED)
                        transform, _ = cv2.findHomography(
                            src, dst, cv2.RANSAC, THRESHOLD_PX, maxIters=ITERATIONS, confidence=0.995,
                        )
                    durations.append((perf_counter() - start) * 1000)
                if transform is None:
                    raise RuntimeError(f"{estimator} could not fit pair {index + 1} with {feature}")
                errors = np.linalg.norm(project_points(src, transform) - dst, axis=1)
                inliers = errors[errors < THRESHOLD_PX]
                results.append({
                    "feature": feature,
                    "pair": [paths[index].name, paths[index + 1].name],
                    "estimator": estimator,
                    "matches": len(src),
                    "inliers": len(inliers),
                    "inlier_ratio": len(inliers) / len(src),
                    "median_inlier_error_px": float(np.median(inliers)) if len(inliers) else None,
                    "matching_ms": round(matching_ms, 3),
                    "median_estimation_ms": round(median(durations), 3),
                })
    return {
        "input": [path.name for path in paths],
        "image_sizes": [list(image.shape[1::-1]) for image in images],
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "settings": {"ratio": RATIO, "threshold_px": THRESHOLD_PX, "max_iterations": ITERATIONS,
                     "seed": SEED, "estimator_repeats": repeats, "opencv_threads": 1},
        "pairs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    try:
        print(json.dumps(benchmark(args.input, args.repeats), indent=2))
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
