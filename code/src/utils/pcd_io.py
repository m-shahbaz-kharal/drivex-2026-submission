import numpy as np
import struct


def read_pcd(filepath: str) -> np.ndarray:
    """
    Read a PCD file and return point cloud as numpy array [N, 4] (x, y, z, intensity).
    Handles both ASCII and binary formats.
    Filters NaN values automatically.
    """
    with open(filepath, "rb") as f:
        header = {}
        header_lines = 0

        while True:
            line = f.readline().decode("utf-8", errors="ignore").strip()
            header_lines += 1

            if line.startswith("VERSION"):
                header["version"] = line.split()[1]
            elif line.startswith("FIELDS"):
                header["fields"] = line.split()[1:]
            elif line.startswith("SIZE"):
                header["size"] = [int(x) for x in line.split()[1:]]
            elif line.startswith("TYPE"):
                header["type"] = line.split()[1:]
            elif line.startswith("COUNT"):
                header["count"] = [int(x) for x in line.split()[1:]]
            elif line.startswith("WIDTH"):
                header["width"] = int(line.split()[1])
            elif line.startswith("HEIGHT"):
                header["height"] = int(line.split()[1])
            elif line.startswith("POINTS"):
                header["points"] = int(line.split()[1])
            elif line.startswith("DATA"):
                header["data"] = line.split()[1]
                break

        num_points = header.get("points", header.get("width", 0) * header.get("height", 1))
        data_type = header.get("data", "ascii")
        fields = header.get("fields", ["x", "y", "z", "intensity"])
        types = header.get("type", ["F", "F", "F", "F"])
        sizes = header.get("size", [4, 4, 4, 4])

        if data_type == "ascii":
            points = []
            for _ in range(num_points):
                line = f.readline().decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                vals = line.split()
                try:
                    row = [float(v) for v in vals[:4]]
                    if any(np.isnan(v) for v in row[:3]):
                        continue
                    points.append(row)
                except (ValueError, IndexError):
                    continue
            if not points:
                return np.zeros((0, 4), dtype=np.float32)
            pts = np.array(points, dtype=np.float32)

        elif data_type in ("binary", "binary_compressed"):
            # Build struct format
            fmt_map = {"F": {4: "f", 8: "d"}, "I": {4: "i"}, "U": {4: "I", 1: "B"}}
            fmt = ""
            for t, s in zip(types, sizes):
                fmt += fmt_map.get(t, {}).get(s, "f")

            struct_size = struct.calcsize(fmt)
            raw = f.read(num_points * struct_size)
            arr = np.frombuffer(raw, dtype=np.float32).reshape(-1, len(fields))

            # Extract x, y, z, intensity
            field_map = {name: i for i, name in enumerate(fields)}
            x_idx = field_map.get("x", 0)
            y_idx = field_map.get("y", 1)
            z_idx = field_map.get("z", 2)
            i_idx = field_map.get("intensity", field_map.get("i", 3))

            pts = np.column_stack([
                arr[:, x_idx], arr[:, y_idx], arr[:, z_idx], arr[:, i_idx]
            ]).astype(np.float32)

            # Filter NaN
            valid = ~np.any(np.isnan(pts[:, :3]), axis=1)
            pts = pts[valid]
        else:
            raise ValueError(f"Unknown PCD data type: {data_type}")

    return pts
