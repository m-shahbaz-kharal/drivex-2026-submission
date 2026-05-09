import numpy as np
import torch
from scipy.spatial.transform import Rotation as R


CLASSES = [
    "CAR", "PEDESTRIAN", "TRAILER", "TRUCK", "VAN",
    "BUS", "BICYCLE", "MOTORCYCLE", "EMERGENCY_VEHICLE",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Convert quaternion to yaw (rotation around Z-axis)."""
    rot = R.from_quat([qx, qy, qz, qw])
    euler = rot.as_euler("zyx")
    return float(euler[0])


def yaw_to_quaternion(yaw: float):
    """Convert yaw angle to quaternion [qx, qy, qz, qw]."""
    rot = R.from_euler("z", yaw)
    q = rot.as_quat()  # [qx, qy, qz, qw]
    return q


def boxes_to_corners_3d(boxes: np.ndarray) -> np.ndarray:
    """
    Convert boxes to 8-corner representation.

    Args:
        boxes: [N, 7] with columns [x, y, z, l, w, h, yaw]
    Returns:
        corners: [N, 8, 3]
    """
    N = len(boxes)
    x, y, z = boxes[:, 0], boxes[:, 1], boxes[:, 2]
    l, w, h = boxes[:, 3], boxes[:, 4], boxes[:, 5]
    yaw = boxes[:, 6]

    # Box corners in local frame (centered at origin)
    corners_local = np.array([
        [ l/2,  w/2, -h/2],
        [-l/2,  w/2, -h/2],
        [-l/2, -w/2, -h/2],
        [ l/2, -w/2, -h/2],
        [ l/2,  w/2,  h/2],
        [-l/2,  w/2,  h/2],
        [-l/2, -w/2,  h/2],
        [ l/2, -w/2,  h/2],
    ]).transpose(2, 0, 1)  # [N, 8, 3]

    cos_a = np.cos(yaw)
    sin_a = np.sin(yaw)

    # Rotation matrix around Z-axis
    rot = np.zeros((N, 3, 3))
    rot[:, 0, 0] = cos_a
    rot[:, 0, 1] = -sin_a
    rot[:, 1, 0] = sin_a
    rot[:, 1, 1] = cos_a
    rot[:, 2, 2] = 1.0

    # Rotate corners
    corners = np.einsum("nij,nkj->nki", rot, corners_local)

    # Translate to world frame
    corners[:, :, 0] += x[:, None]
    corners[:, :, 1] += y[:, None]
    corners[:, :, 2] += z[:, None]

    return corners


def limit_period(val: np.ndarray, offset: float = 0.5, period: float = np.pi) -> np.ndarray:
    """Limit angle to [-period/2, period/2] range."""
    return val - np.floor(val / period + offset) * period


def get_voxel_grid_shape(point_cloud_range, voxel_size):
    """Compute voxel grid dimensions from range and voxel size."""
    x_min, y_min, z_min, x_max, y_max, z_max = point_cloud_range
    vx, vy, vz = voxel_size
    nx = round((x_max - x_min) / vx)
    ny = round((y_max - y_min) / vy)
    nz = round((z_max - z_min) / vz)
    return nx, ny, nz


def filter_boxes_by_range(boxes: np.ndarray, pc_range: list) -> np.ndarray:
    """Return boolean mask of boxes with centers inside pc_range."""
    x_min, y_min, z_min, x_max, y_max, z_max = pc_range
    mask = (
        (boxes[:, 0] >= x_min) & (boxes[:, 0] <= x_max) &
        (boxes[:, 1] >= y_min) & (boxes[:, 1] <= y_max) &
        (boxes[:, 2] >= z_min) & (boxes[:, 2] <= z_max)
    )
    return mask


def circle_nms_numpy(boxes: np.ndarray, scores: np.ndarray, radius: float) -> np.ndarray:
    """
    Circle NMS: suppress boxes within `radius` of a higher-scoring box.

    Args:
        boxes: [N, 7] (x, y, z, l, w, h, yaw)
        scores: [N]
        radius: NMS radius in meters
    Returns:
        keep: indices of kept boxes
    """
    order = np.argsort(-scores)
    keep = []
    suppressed = np.zeros(len(boxes), dtype=bool)

    for i in order:
        if suppressed[i]:
            continue
        keep.append(i)
        dx = boxes[order, 0] - boxes[i, 0]
        dy = boxes[order, 1] - boxes[i, 1]
        dist = np.sqrt(dx**2 + dy**2)
        suppress_mask = dist < radius
        suppressed[order[suppress_mask]] = True

    return np.array(keep, dtype=np.int64)


def _box_bev_corners(box: np.ndarray) -> np.ndarray:
    """Return 4 BEV corners (counter-clockwise) for box [x, y, z, l, w, h, yaw]."""
    cx, cy, l, w, yaw = box[0], box[1], box[3], box[4], box[6]
    cos_a, sin_a = np.cos(yaw), np.sin(yaw)
    local = np.array([[ l/2,  w/2],
                      [-l/2,  w/2],
                      [-l/2, -w/2],
                      [ l/2, -w/2]], dtype=np.float64)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return local @ rot.T + np.array([cx, cy])


def _polygon_clip(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman polygon clipping. Both polygons counter-clockwise."""
    def _inside(p, a, b):
        return (b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0])

    def _intersect(s, e, a, b):
        dc = a - b
        dp = s - e
        n1 = a[0]*b[1] - a[1]*b[0]
        n2 = s[0]*e[1] - s[1]*e[0]
        n3 = 1.0 / (dc[0]*dp[1] - dc[1]*dp[0])
        return np.array([(n1*dp[0] - n2*dc[0])*n3,
                         (n1*dp[1] - n2*dc[1])*n3])

    output = list(subject)
    n = len(clip)
    for i in range(n):
        if not output:
            return np.zeros((0, 2))
        a, b = clip[i], clip[(i+1) % n]
        inp = output
        output = []
        s = inp[-1]
        for e in inp:
            if _inside(e, a, b):
                if not _inside(s, a, b):
                    output.append(_intersect(s, e, a, b))
                output.append(e)
            elif _inside(s, a, b):
                output.append(_intersect(s, e, a, b))
            s = e
    return np.array(output) if output else np.zeros((0, 2))


def _poly_area(poly: np.ndarray) -> float:
    """Shoelace formula for polygon area."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def iou_bev_single(box1: np.ndarray, box2: np.ndarray) -> float:
    """BEV rotated IoU for two boxes [x, y, z, l, w, h, yaw]. Pure numpy."""
    c1 = _box_bev_corners(box1)
    c2 = _box_bev_corners(box2)
    inter_poly = _polygon_clip(c1, c2)
    if len(inter_poly) < 3:
        return 0.0
    inter = _poly_area(inter_poly)
    area1 = box1[3] * box1[4]
    area2 = box2[3] * box2[4]
    return inter / (area1 + area2 - inter + 1e-6)


def iou_3d_single(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Full 3D IoU for two boxes [x, y, z, l, w, h, yaw].
    BEV intersection * height overlap / union volume.
    """
    # Quick distance pre-filter
    if np.sqrt((box1[0]-box2[0])**2 + (box1[1]-box2[1])**2) > 10.0:
        return 0.0
    c1 = _box_bev_corners(box1)
    c2 = _box_bev_corners(box2)
    inter_poly = _polygon_clip(c1, c2)
    if len(inter_poly) < 3:
        return 0.0
    inter_area = _poly_area(inter_poly)
    # Height overlap (z is box center, h is height)
    z1_min, z1_max = box1[2] - box1[5]/2, box1[2] + box1[5]/2
    z2_min, z2_max = box2[2] - box2[5]/2, box2[2] + box2[5]/2
    h_inter = max(0.0, min(z1_max, z2_max) - max(z1_min, z2_min))
    inter_vol = inter_area * h_inter
    vol1 = box1[3] * box1[4] * box1[5]
    vol2 = box2[3] * box2[4] * box2[5]
    return inter_vol / (vol1 + vol2 - inter_vol + 1e-6)


def iou_bev(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """
    Compute BEV rotated IoU between all pairs.

    Args:
        boxes1: [N, 7] (x, y, z, l, w, h, yaw)
        boxes2: [M, 7]
    Returns:
        iou: [N, M]
    """
    N, M = len(boxes1), len(boxes2)
    iou = np.zeros((N, M))
    for i in range(N):
        for j in range(M):
            iou[i, j] = iou_bev_single(boxes1[i], boxes2[j])
    return iou
