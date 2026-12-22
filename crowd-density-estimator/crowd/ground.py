"""From people per pixel cell to people per square metre.

The image alone cannot tell how large the ground is. Two standing people can: on flat ground
the height of a person in pixels grows linearly from zero at the horizon downwards. Measuring
one person far away and one nearby gives the horizon and the height of the camera, and with
these the ground area behind every row of cells.
"""
import numpy as np

PERSON = 1.7        # metres


class Ground:
    def __init__(self, people, width, focal=None):
        """people: [(head_y, feet_y), (head_y, feet_y)] in pixels, at different distances.
        focal: in pixels. The default, 1.0 x image width, is a lens with a 53 degree view."""
        (h0, f0), (h1, f1) = people
        t0, t1 = f0 - h0, f1 - h1
        if f0 == f1 or t0 == t1 or min(t0, t1) <= 0:
            raise ValueError("the two people must stand at different distances")
        self.slope = (t1 - t0) / (f1 - f0)              # pixels of body height per row
        if self.slope <= 0:
            raise ValueError("the lower person in the image must be the taller one")
        self.horizon = f0 - t0 / self.slope
        self.camera = PERSON / self.slope               # camera height above the ground in metres
        self.focal = focal or 1.0 * width

    def feet(self, head_y):
        """Row of the feet that belong to a head in row head_y."""
        return (np.asarray(head_y, float) - self.slope * self.horizon) / (1 - self.slope)

    def area(self, head_y, size=1.0):
        """Square metres of ground behind a size x size pixel cell of heads centred on head_y."""
        def depth(y):
            return self.focal * self.camera / np.maximum(self.feet(y) - self.horizon, 1e-3)
        y = np.asarray(head_y, float)
        across = size * depth(y) / self.focal
        along = depth(y - size / 2) - depth(y + size / 2)
        return np.where(self.feet(y - size / 2) - self.horizon > 4, across * along, np.inf)

    def per_square_metre(self, density, stride=8, radius=1.5):
        """People per square metre around each cell, averaged over about `radius` metres."""
        h, w = density.shape
        area = self.area((np.arange(h) + 0.5) * stride, stride)[:, None]
        out = np.zeros_like(density, dtype=float)
        yy = (np.arange(h) + 0.5) * stride
        z = self.focal * self.camera / np.maximum(self.feet(yy) - self.horizon, 1e-3)
        S = np.pad(density, ((1, 0), (1, 0))).cumsum(0).cumsum(1)               # integral image
        A = np.r_[0, np.cumsum(np.where(np.isfinite(area[:, 0]), area[:, 0], 0))]
        for i in range(h):
            if not np.isfinite(area[i, 0]):
                continue
            rows = np.flatnonzero((np.abs(z - z[i]) <= radius) & np.isfinite(area[:, 0]))
            a, b = min(rows.min(), max(i - 1, 0)), max(rows.max(), min(i + 1, h - 1)) + 1
            k = max(1, int(round(radius * self.focal / z[i] / stride)))
            x0, x1 = np.clip(np.arange(w) - k, 0, w), np.clip(np.arange(w) + k + 1, 0, w)
            out[i] = (S[b, x1] - S[a, x1] - S[b, x0] + S[a, x0]) / ((A[b] - A[a]) * (x1 - x0))
        return out
