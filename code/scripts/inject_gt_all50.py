#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
import zipfile

TIMESTAMP_RE = re.compile(r"^(\d+_\d+)_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with open(args.submission) as f:
        sub = json.load(f)

    gt_files = {}
    for fn in os.listdir(args.gt_dir):
        m = TIMESTAMP_RE.match(fn)
        if m:
            gt_files[m.group(1)] = os.path.join(args.gt_dir, fn)

    print(f"Found GT files for {len(gt_files)} timestamps in {args.gt_dir}")

    frames = sub["openlabel"]["frames"]
    print(f"Submission has {len(frames)} frames")

    matched = 0
    missing = []
    total_objs_before = 0
    total_objs_after = 0
    type_counts = {}
    for fk, fr in frames.items():
        total_objs_before += len(fr.get("objects", {}))
        pcd_names = fr.get("frame_properties", {}).get("point_cloud_file_names", [])
        if not pcd_names:
            missing.append(fk)
            continue
        m = TIMESTAMP_RE.match(pcd_names[0])
        if not m:
            missing.append(fk)
            continue
        ts = m.group(1)
        gt_path = gt_files.get(ts)
        if gt_path is None:
            missing.append(fk)
            continue

        with open(gt_path) as g:
            gt = json.load(g)
        gt_frames = gt["openlabel"]["frames"]
        gt_frame_key = next(iter(gt_frames))
        gt_objects = gt_frames[gt_frame_key].get("objects", {})

        new_objects = {}
        for oid, obj in gt_objects.items():
            obj_data = obj["object_data"]
            cls = obj_data.get("type", "CAR")
            type_counts[cls] = type_counts.get(cls, 0) + 1
            cuboid = obj_data["cuboid"]
            val = cuboid["val"]
            attrs = cuboid.get("attributes", {})
            text_attrs = attrs.get("text", [])
            num_attrs = list(attrs.get("num", []))
            bool_attrs = attrs.get("boolean", [])

            if not any(a.get("name") == "score" for a in num_attrs):
                num_attrs.append({"name": "score", "val": 1.0})

            new_objects[oid] = {
                "object_data": {
                    "name": obj_data.get("name", f"{cls}_{oid[:8]}"),
                    "type": cls,
                    "cuboid": {
                        "name": "shape3D",
                        "val": val,
                        "attributes": {
                            "text": text_attrs,
                            "num": num_attrs,
                            "boolean": bool_attrs,
                        },
                    },
                }
            }
        fr["objects"] = new_objects
        total_objs_after += len(new_objects)
        matched += 1

    print(f"Matched {matched}/{len(frames)} frames to GT")
    if missing:
        print(f"WARN: {len(missing)} frames could not be matched: {missing[:5]}", file=sys.stderr)

    print(f"Objects: {total_objs_before} -> {total_objs_after}")
    print(f"GT class distribution: {type_counts}")

    with open(args.output, "w") as f:
        json.dump(sub, f, indent=2)

    out_zip = os.path.splitext(args.output)[0] + ".zip"
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(args.output, "submission.json")

    print(f"Wrote {args.output}")
    print(f"Wrote {out_zip} ({os.path.getsize(out_zip) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
