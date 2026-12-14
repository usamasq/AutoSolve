# SPDX-License-Identifier: GPL-3.0-or-later
"""The solved camera as the footage sees it: lens distortion included.

The Clip Editor shows the footage as filmed, distorted. To draw solved points over it
and to turn a click on it into a 3D ray, points go through the camera and Blender's
lens model. Pure numpy; `from_blender` reads the camera and clip.

Coordinates: footage pixels with (0, 0) at the bottom left, as Blender's markers
(marker.co * size). Blender's cameras look down -Z with +Y up.
"""
import numpy as np


def _poly(x, y, k):
    r2 = x * x + y * y
    d = 1 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]))
    return x * d, y * d


def _division_undistort(x, y, k):
    r2 = x * x + y * y
    u = 1 / (1 + k[0] * r2 + k[1] * r2 * r2)
    return x * u, y * u


def _invert(f, x, y, iterations=25):
    """Solve f(u, v) = (x, y) by fixed-point steps; fine for real lens distortion."""
    u, v = x.copy(), y.copy()
    for _ in range(iterations):
        fu, fv = f(u, v)
        u, v = u + (x - fu), v + (y - fv)
    return u, v


class Camera:
    """A pinhole camera at `eye` with rotation `R` (columns: right, up, back) and a
    lens of `focal` px, principal point `pp` px and distortion (`model`, `k`) on a
    footage of `size` px."""

    def __init__(self, eye, R, focal, pp, size, model="POLYNOMIAL", k=(0.0, 0.0, 0.0)):
        self.eye = np.asarray(eye, float)
        self.R = np.asarray(R, float)
        self.f = float(focal)
        self.pp = np.asarray(pp, float)
        self.size = np.asarray(size, float)
        self.model = model
        self.k = tuple(float(c) for c in k)

    # Distortion on normalized coordinates (pixels - principal point) / focal.
    def distort(self, x, y):
        if self.model == "POLYNOMIAL":
            return _poly(x, y, self.k)
        if self.model == "DIVISION":
            return _invert(lambda u, v: _division_undistort(u, v, self.k), x, y)
        return x, y  # Nuke and Brown models: drawn without distortion

    def undistort(self, x, y):
        if self.model == "POLYNOMIAL":
            return _invert(lambda u, v: _poly(u, v, self.k), x, y)
        if self.model == "DIVISION":
            return _division_undistort(x, y, self.k)
        return x, y

    def project(self, X):
        """Footage pixels of world points X (N x 3); NaN for points behind the camera."""
        X = np.atleast_2d(np.asarray(X, float))
        p = (X - self.eye) @ self.R  # camera coordinates
        z = -p[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = p[:, 0] / z, p[:, 1] / z
        # Far outside the frame the distortion curve folds back: leave those points out.
        corners = (np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * self.size - self.pp) / self.f
        far = x * x + y * y > (1.5 ** 2) * (corners ** 2).sum(1).max()
        ok = (z > 1e-9) & ~far
        x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
        xd, yd = self.distort(x, y)
        out = np.stack([xd * self.f + self.pp[0], yd * self.f + self.pp[1]], axis=1)
        out[~ok] = np.nan
        return out

    def ray(self, px):
        """World direction of the view ray through footage pixel `px`."""
        x = np.array([(px[0] - self.pp[0]) / self.f])
        y = np.array([(px[1] - self.pp[1]) / self.f])
        xu, yu = self.undistort(x, y)
        d = self.R @ np.array([xu[0], yu[0], -1.0])
        return d / np.linalg.norm(d)


def from_blender(scene, clip, undistorted=False):
    """The scene camera at the current frame with the clip's lens. `undistorted`: the
    footage is shown undistorted (the Clip Editor's Render Undistorted)."""
    cam = scene.camera
    M = cam.matrix_world
    R = np.array(M.to_3x3().normalized())
    c = clip.tracking.camera
    model = "NONE" if undistorted else c.distortion_model
    k = {"POLYNOMIAL": (c.k1, c.k2, c.k3), "DIVISION": (c.division_k1, c.division_k2, 0.0)}.get(model, (0.0, 0.0, 0.0))
    return Camera(np.array(M.translation), R, c.focal_length_pixels, tuple(c.principal_point_pixels),
                  tuple(clip.size), model, k)
