import math
import random
import numpy as np


class PathOptimizer:
    def optimize(self, contours, offset_x=0, offset_y=0, keep_order=False, order_mode="normal"):
        paths = []
        for contour in contours:
            if len(contour) < 3:
                continue
            points = contour.squeeze()
            if points.ndim == 1:
                points = [points.tolist()]
            else:
                points = points.tolist()
            points = [(int(p[0] + offset_x), int(p[1] + offset_y)) for p in points]
            if len(points) < 2:
                continue
            paths.append(points)

        if not paths:
            return []

        if not keep_order:
            paths = self._order_paths(paths, order_mode)
        return paths

    def _order_paths(self, paths, mode="normal"):
        if len(paths) <= 1:
            return paths
        if mode == "printer":
            return self._order_printer(paths)
        if mode == "rtol":
            return self._order_rtol(paths)
        if mode == "mixed":
            return self._order_mixed(paths)
        return self._order_nearest(paths)

    def _order_nearest(self, paths):
        ordered = [paths[0]]
        remaining = list(range(1, len(paths)))
        path_map = dict(zip(remaining, paths[1:]))
        while remaining:
            last_pt = np.array(ordered[-1][-1])
            best_idx = None
            best_dist = float("inf")
            rev = False
            for i in remaining:
                p = path_map[i]
                d_forward = np.linalg.norm(np.array(p[0]) - last_pt)
                d_reverse = np.linalg.norm(np.array(p[-1]) - last_pt)
                if d_forward < best_dist:
                    best_dist = d_forward
                    best_idx = i
                    rev = False
                if d_reverse < best_dist:
                    best_dist = d_reverse
                    best_idx = i
                    rev = True
            chosen = path_map[best_idx]
            if rev:
                chosen = chosen[::-1]
            ordered.append(chosen)
            remaining.remove(best_idx)
        return ordered

    def _order_printer(self, paths):
        return sorted(paths, key=lambda p: min(y for _, y in p))

    def _order_rtol(self, paths):
        return sorted(paths, key=lambda p: -max(x for x, _ in p))

    def _order_mixed(self, paths):
        shuffled = list(paths)
        random.shuffle(shuffled)
        return shuffled

    def simplify_path(self, paths, step=1):
        if step <= 1:
            return paths
        simplified = []
        for path in paths:
            simplified.append(path[::step])
        return simplified

    def smooth_paths(self, paths, iterations=1):
        iterations = min(iterations, 5)
        if iterations <= 0:
            return paths
        smoothed = []
        for path in paths:
            if len(path) < 3:
                smoothed.append(path)
                continue
            pts = np.array(path, dtype=np.float64)
            for _ in range(iterations):
                n = len(pts)
                if n < 3:
                    break
                q = pts[:-1] * 0.75 + pts[1:] * 0.25
                r = pts[:-1] * 0.25 + pts[1:] * 0.75
                m = (n - 1) * 2
                new_pts = np.empty((m, 2), dtype=np.float64)
                new_pts[0::2] = q
                new_pts[1::2] = r
                pts = new_pts
            smoothed.append([(int(p[0]), int(p[1])) for p in pts])
        return smoothed

    def scale_and_offset(self, paths, scale_x, scale_y, offset_x, offset_y):
        scaled = []
        for path in paths:
            new_path = [
                (int(p[0] * scale_x + offset_x), int(p[1] * scale_y + offset_y))
                for p in path
            ]
            scaled.append(new_path)
        return scaled

    def merge_nearby_lines(self, paths, threshold=5):
        """Merge line segments that are close to each other at endpoints."""
        if not paths or threshold <= 0:
            return paths
        merged = list(paths)
        changed = True
        while changed:
            changed = False
            new_merged = []
            skip = set()
            for i in range(len(merged)):
                if i in skip:
                    continue
                best_j = None
                best_dist = threshold + 1
                best_reverse = False
                for j in range(i + 1, len(merged)):
                    if j in skip:
                        continue
                    # Check distance between endpoints
                    d1 = np.linalg.norm(np.array(merged[i][-1]) - np.array(merged[j][0]))
                    d2 = np.linalg.norm(np.array(merged[i][-1]) - np.array(merged[j][-1]))
                    d3 = np.linalg.norm(np.array(merged[i][0]) - np.array(merged[j][0]))
                    d4 = np.linalg.norm(np.array(merged[i][0]) - np.array(merged[j][-1]))
                    min_d = min(d1, d2, d3, d4)
                    if min_d < best_dist:
                        best_dist = min_d
                        best_j = j
                        if min_d == d1:
                            best_reverse = False
                        elif min_d == d2:
                            best_reverse = True
                        elif min_d == d3:
                            best_reverse = False
                        elif min_d == d4:
                            best_reverse = True
                if best_j is not None and best_dist <= threshold:
                    # Merge i and best_j
                    a = merged[i]
                    b = merged[best_j]
                    if best_reverse:
                        b = b[::-1]
                    # Remove overlapping points at junction
                    overlap = 0
                    if len(a) > 1 and len(b) > 1:
                        da = np.linalg.norm(np.array(a[-1]) - np.array(b[0]))
                        if da <= threshold:
                            overlap = 1
                    merged[i] = a + b[overlap:]
                    skip.add(best_j)
                    changed = True
                new_merged.append(merged[i])
            merged = new_merged
        return merged

    def compute_light_values(self, paths, light_angle_deg):
        light_rad = math.radians(light_angle_deg)
        lx = math.cos(light_rad)
        ly = math.sin(light_rad)
        light_values = []
        for path in paths:
            seg_values = []
            for i in range(len(path)):
                if len(path) < 2:
                    seg_values.append(0.5)
                    continue
                if i == 0:
                    dx = path[1][0] - path[0][0]
                    dy = path[1][1] - path[0][1]
                elif i == len(path) - 1:
                    dx = path[i][0] - path[i-1][0]
                    dy = path[i][1] - path[i-1][1]
                else:
                    dx1 = path[i][0] - path[i-1][0]
                    dy1 = path[i][1] - path[i-1][1]
                    dx2 = path[i+1][0] - path[i][0]
                    dy2 = path[i+1][1] - path[i][1]
                    dx = dx1 + dx2
                    dy = dy1 + dy2
                length = math.sqrt(dx*dx + dy*dy)
                if length < 0.5:
                    seg_values.append(0.5)
                    continue
                nx = dy / length
                ny = -dx / length
                dot = lx * nx + ly * ny
                exposure = (dot + 1.0) / 2.0
                seg_values.append(max(0.0, min(1.0, exposure)))
            light_values.append(seg_values)
        return light_values
