
import argparse
import json
from itertools import combinations
from pathlib import Path


def patient_ids(ids):
    """Treat both knees of a patient as the same group."""
    return {knee_id.split("_", 1)[0] for knee_id in ids}


def check_leaks(protocol):
    """Report every patient overlap and return whether any were found."""
    test = patient_ids(protocol["test_ids"])
    validation_sets = []
    comparisons = []

    for fold in protocol["folds"]:
        label = f"fold {fold['fold']}"
        train = patient_ids(fold["train"])
        val = patient_ids(fold["val"])
        validation_sets.append((f"{label} val", val))
        comparisons.extend([
            (f"{label} train", train, f"{label} val", val),
            (f"{label} train", train, "test_ids", test),
            (f"{label} val", val, "test_ids", test),
        ])

    for (left_name, left), (right_name, right) in combinations(validation_sets, 2):
        comparisons.append((left_name, left, right_name, right))

    found_leak = False
    for left_name, left, right_name, right in comparisons:
        for patient in sorted(left & right):
            print(f"LEAK: {patient} is in {left_name} AND {right_name}")
            found_leak = True

    if not found_leak:
        print(f"No patient leakage found across {len(validation_sets)} folds and test_ids.")
    return found_leak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", nargs="?", type=Path,
        default=Path(__file__).resolve().with_name("cv_folds.json"),
        help="Path to cv_folds.json (default: alongside this script)",
    )
    args = parser.parse_args()
    with args.path.open() as handle:
        protocol = json.load(handle)
    return int(check_leaks(protocol))


if __name__ == "__main__":
    main()
