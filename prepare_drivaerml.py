"""Prepare a split manifest and drag table from downloaded public DrivAerML files."""

import argparse
import csv
import json
import math
import re
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory


def load_partitions(source: Path, regime: str) -> dict[str, dict[str, list[int]]]:
    published = json.loads(source.read_text(encoding="utf-8"))
    partitions = {}
    seen = set()
    for split in ("train", "val", "test"):
        key = f"{regime}_{split}"
        cases = published.get(key)
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"{source} must contain a nonempty list for '{key}'")

        run_ids = []
        for case in cases:
            if not isinstance(case, str) or not re.fullmatch(r"run_[1-9][0-9]*", case):
                raise ValueError(f"Invalid DrivAerML case in '{key}': {case!r}")
            run_id = int(case.removeprefix("run_"))
            if run_id in seen:
                raise ValueError(f"Case {case} appears more than once in the '{regime}' splits")
            seen.add(run_id)
            run_ids.append(run_id)
        partitions[split] = {"index": run_ids}
    return partitions


def read_drag(path: Path) -> float:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        row = next(reader, {})
        if "Cd" not in row or next(reader, None) is not None:
            raise ValueError(f"Expected one data row with a Cd column in {path}")
        drag = float(row["Cd"])
        if not math.isfinite(drag):
            raise ValueError(f"Expected a finite Cd value in {path}")
        return drag


def write_output(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        staged = Path(staging_dir) / path.name
        staged.write_text(contents, encoding="utf-8")
        staged.replace(path)


def prepare(data_dir: Path, source: Path, regime: str, manifest_path: Path) -> int:
    partitions = load_partitions(source, regime)
    run_ids = sorted(run_id for split in partitions.values() for run_id in split["index"])
    drag_rows = []
    for run_id in run_ids:
        run_dir = data_dir / f"run_{run_id}"
        boundary = run_dir / f"boundary_{run_id}.vtp"
        if not boundary.is_file():
            raise FileNotFoundError(f"Download the boundary file for run {run_id}: {boundary}")
        drag = read_drag(run_dir / f"force_mom_constref_{run_id}.csv")
        drag_rows.append((run_id, drag))

    drag_path = data_dir.parent / "driv_drag" / "combined_runs.csv"
    if manifest_path.resolve() in (source.resolve(), drag_path.resolve()):
        raise ValueError("Choose a separate output path for the split manifest")

    drag_file = StringIO()
    writer = csv.writer(drag_file, lineterminator="\n")
    writer.writerow(("run_id", "Cd"))
    writer.writerows(drag_rows)

    write_output(drag_path, drag_file.getvalue())
    write_output(manifest_path, json.dumps(partitions, indent=2) + "\n")
    return len(run_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/drivaerml"))
    parser.add_argument("--source-manifest", type=Path, help="Defaults to DATA_DIR/splits/manifest.json")
    parser.add_argument("--regime", default="full", help="Prefix of the split keys in the public manifest")
    parser.add_argument("--manifest-path", type=Path, default=Path("data/split_manifest.json"))
    args = parser.parse_args()
    source = args.source_manifest or args.data_dir / "splits" / "manifest.json"
    try:
        count = prepare(args.data_dir, source, args.regime, args.manifest_path)
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Prepared {count} cases. Split manifest: {args.manifest_path}")


if __name__ == "__main__":
    main()
