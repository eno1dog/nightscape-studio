"""Star alignment: triangle matching, RANSAC similarity/homography, warping."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

try:
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from .imageops import to_float


# ---------------------------------------------------------------------------
# Transform model
# ---------------------------------------------------------------------------
@dataclass
class Alignment:
    """Maps *reference* pixel coordinates to *source image* pixel coordinates.

    The mapping is ``q = D(H * D^-1(p))``: reference distortion is removed,
    the frame is transformed in ideal coordinates, and the source distortion
    is applied.  ``H`` is a homography (similarity transforms are stored as
    affine homographies; ``kind="rotation"`` stores ``K R K^-1`` with an
    extra pixel translation).  ``radial_order="distort_first"`` keeps the
    historical one-sided ``H * D(p)`` order used by the lens fit.
    """

    H: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    kind: str = "identity"          # identity | similarity | homography | rotation
    k1: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    rn: float = 1.0
    focal: float = 0.0              # pixel focal length for kind="rotation"
    rotvec: tuple[float, float, float] = (0.0, 0.0, 0.0)  # radians
    radial_order: str = "undistort_first"   # or "distort_first" (legacy lens)
    inliers: int = 0
    matches: int = 0
    rms: float = 0.0
    success: bool = True
    note: str = ""
    # When set, this transform first maps through ``inner``'s inverse.  A
    # time-lapse window uses it to re-reference the pre-computed global
    # transforms onto the window's own centre frame, so the sky keeps its
    # natural rotation from step to step without re-running star matching.
    inner: "Alignment | None" = None

    # ------------------------------------------------------------------ maps
    def is_identity(self) -> bool:
        """True only when this transform really leaves every pixel in place.

        ``kind`` is a label from the fit, not a promise: ``relative_to``
        composes the base frame's identity label with another frame's inverse
        into a real displacement.  Warp fast paths must therefore test the
        matrix, or the base frame is silently composited unwarped.
        """
        if self.k1 != 0.0 or self.inner is not None:
            return False
        try:
            return bool(np.allclose(
                np.asarray(self.H, np.float64), np.eye(3),
                rtol=0.0, atol=1e-9))
        except (TypeError, ValueError):
            return False

    def _radial(self, x: np.ndarray, y: np.ndarray, inverse: bool):
        """Apply (or invert) the radial term around ``(cx, cy)``."""
        dx = x - self.cx
        dy = y - self.cy
        if inverse:
            # Invert v = d * (1 + k1 * |d|^2 / rn^2).  The scalar radial
            # equation u + k1*u^3 = s (u = |d|/rn, s = |v|/rn) is solved with
            # Newton, which converges for the whole fitted k1 range; the old
            # fixed 6-iteration fixed point left tens of pixels of error at the
            # corners for strong barrel distortion.
            rn = float(self.rn) if abs(float(self.rn)) > 1e-9 else 1.0
            s = np.sqrt(dx * dx + dy * dy) / rn
            safe = s > 1e-12
            s_safe = np.where(safe, s, 1.0)
            if self.k1 < 0.0:
                # Beyond the fold (f' = 0) the barrel map is not invertible.
                # Clamp to the last monotonic point instead of letting Newton
                # fly to a nonsense corner position.
                u_fold = 1.0 / math.sqrt(-3.0 * self.k1)
                s_max = u_fold * (1.0 + self.k1 * u_fold * u_fold)
                s_safe = np.minimum(s_safe, s_max)
            u = s_safe.copy()
            for _ in range(12):
                f = u + self.k1 * u * u * u - s_safe
                slope = 1.0 + 3.0 * self.k1 * u * u
                slope = np.where(np.abs(slope) > 1e-6, slope, 1.0)
                step = f / slope
                u = u - step
                if float(np.max(np.abs(step))) < 1e-10:
                    break
            u = np.where(safe, np.maximum(u, 0.0), 1.0)
            scale = np.where(safe, u / s_safe, 1.0)
            dx, dy = dx * scale, dy * scale
        else:
            rn2 = self.rn * self.rn
            r2 = (dx * dx + dy * dy) / rn2
            f = 1.0 + self.k1 * r2
            dx, dy = dx * f, dy * f
        return self.cx + dx, self.cy + dy

    def _apply_homography(
        self, H: np.ndarray, x: np.ndarray, y: np.ndarray,
        projective: bool,
    ):
        if projective:
            den = H[2, 0] * x + H[2, 1] * y + H[2, 2]
            ok = np.abs(den) > 1e-9
            safe = np.where(ok, den, 1.0)
            sx = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / safe
            sy = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / safe
        else:
            sx = H[0, 0] * x + H[0, 1] * y + H[0, 2]
            sy = H[1, 0] * x + H[1, 1] * y + H[1, 2]
            ok = np.ones_like(sx, bool)
        return sx, sy, ok

    def _projective(self, H: np.ndarray | None = None) -> bool:
        matrix = np.asarray(self.H if H is None else H, np.float64)
        return bool(
            self.kind in ("homography", "rotation")
            or not np.allclose(matrix[2], (0.0, 0.0, 1.0))
        )

    def map_xy(self, x: np.ndarray, y: np.ndarray):
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        ok0 = None
        if self.inner is not None:
            x, y, ok0 = self.inner.inverse_xy(x, y)
        new_order = bool(self.k1) and self.radial_order != "distort_first"
        if new_order:
            x, y = self._radial(x, y, inverse=True)
        elif self.k1:
            x, y = self._radial(x, y, inverse=False)
        sx, sy, ok = self._apply_homography(
            np.asarray(self.H, np.float64), x, y, self._projective())
        if new_order:
            sx, sy = self._radial(sx, sy, inverse=False)
        if ok0 is not None:
            ok = ok & ok0
        return sx, sy, ok

    def inverse_xy(self, x: np.ndarray, y: np.ndarray):
        """Map source pixels back into this transform's reference frame.

        The forward map is ``D(H * D^-1(p))`` (or ``H * D(p)`` for legacy
        lens fits).  Inverting it swaps the distortion and homography order,
        which is what lets a window re-reference a global transform without
        re-fitting the stars.
        """
        x = np.asarray(x, np.float64)
        y = np.asarray(y, np.float64)
        try:
            Hinv = np.linalg.inv(np.asarray(self.H, np.float64))
        except np.linalg.LinAlgError:
            return x, y, np.zeros(np.broadcast(x, y).shape, bool)
        new_order = bool(self.k1) and self.radial_order != "distort_first"
        if new_order:
            x, y = self._radial(x, y, inverse=True)
        sx, sy, ok = self._apply_homography(
            Hinv, x, y, self._projective(Hinv))
        if new_order:
            sx, sy = self._radial(sx, sy, inverse=False)
        elif self.k1:
            sx, sy = self._radial(sx, sy, inverse=True)
        if self.inner is not None:
            sx, sy, ok2 = self.inner.map_xy(sx, sy)
            ok = ok & ok2
        return sx, sy, ok

    def map_points(self, pts: np.ndarray) -> np.ndarray:
        sx, sy, _ = self.map_xy(pts[:, 0], pts[:, 1])
        return np.stack([sx, sy], axis=1)

    def relative_to(self, reference: "Alignment") -> "Alignment":
        """Return the transform from ``reference`` pixels into this frame.

        Both inputs map the stack's base frame to their own source pixels, so
        composing this with the inverse of ``reference`` gives the window
        transform used by a moving-sky time-lapse.
        """
        if reference is None:
            return self
        if (self.k1 == 0.0 and reference.k1 == 0.0
                and self.inner is None and reference.inner is None):
            try:
                H = (np.asarray(self.H, np.float64)
                     @ np.linalg.inv(np.asarray(reference.H, np.float64)))
            except np.linalg.LinAlgError:
                return self
            return Alignment(
                H=H,
                kind=kind_for_matrix(H),
                inliers=self.inliers,
                matches=self.matches,
                rms=self.rms,
                success=self.success,
                note=self.note,
            )
        composed = Alignment(
            H=np.asarray(self.H, np.float64).copy(),
            kind=self.kind,
            k1=self.k1,
            cx=self.cx,
            cy=self.cy,
            rn=self.rn,
            focal=self.focal,
            rotvec=self.rotvec,
            radial_order=self.radial_order,
            inliers=self.inliers,
            matches=self.matches,
            rms=self.rms,
            success=self.success,
            note=self.note,
            inner=reference,
        )
        return composed

    def scaled(self, f: float) -> "Alignment":
        """Convert a transform between two resolutions."""
        S = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1]], np.float64)
        Sinv = np.array([[1 / f, 0, 0], [0, 1 / f, 0], [0, 0, 1]], np.float64)
        return Alignment(
            H=S @ self.H @ Sinv,
            kind=self.kind,
            k1=self.k1,
            cx=self.cx * f,
            cy=self.cy * f,
            rn=self.rn * f,
            focal=self.focal * f,
            rotvec=self.rotvec,
            radial_order=self.radial_order,
            inliers=self.inliers,
            matches=self.matches,
            rms=self.rms * f,
            success=self.success,
            note=self.note,
            inner=(self.inner.scaled(f) if self.inner is not None else None),
        )

    def summary(self) -> str:
        a = self.H[0, 0]
        b = self.H[1, 0]
        scale = math.hypot(a, b)
        rot = math.degrees(math.atan2(b, a))
        text = (
            f"{self.kind}, {self.inliers} stars, RMS {self.rms:.2f}px, "
            f"scale {scale:.4f}, rot {rot:+.2f}°"
        )
        if self.focal > 0:
            text += f", f {self.focal:.0f}px"
        return text


def identity_alignment() -> Alignment:
    return Alignment(kind="identity", note="reference frame")


def kind_for_matrix(H: np.ndarray) -> str:
    """Label a homography from its actual values.

    A composed window transform must not inherit the label of either operand:
    the reference frame's alignment is stored as ``kind="identity"`` even
    though ``relative_to`` turns it into a real translation, and every warp
    fast path trusts the label.
    """
    matrix = np.asarray(H, np.float64)
    if np.allclose(matrix, np.eye(3), rtol=0.0, atol=1e-9):
        return "identity"
    if np.allclose(matrix[2], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-12):
        return "similarity"
    return "homography"


# ---------------------------------------------------------------------------
# Triangle matching
# ---------------------------------------------------------------------------
def _triangles(points: np.ndarray, max_stars: int = 80):
    pts = np.asarray(points[:max_stars, :2], np.float64)
    n = len(pts)
    if n < 3:
        empty = np.zeros((0, 3), np.int32)
        return empty, np.zeros((0, 2)), np.zeros((0,))
    idx = np.array(list(itertools.combinations(range(n), 3)), dtype=np.int32)
    pa, pb, pc = pts[idx[:, 0]], pts[idx[:, 1]], pts[idx[:, 2]]
    # side opposite each vertex
    s0 = np.linalg.norm(pb - pc, axis=1)
    s1 = np.linalg.norm(pc - pa, axis=1)
    s2 = np.linalg.norm(pa - pb, axis=1)
    sides = np.stack([s0, s1, s2], axis=1)
    order = np.argsort(-sides, axis=1)          # longest first
    s_sorted = np.take_along_axis(sides, order, axis=1)
    long_s, mid_s, short_s = s_sorted[:, 0], s_sorted[:, 1], s_sorted[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = short_s / long_s
        r2 = mid_s / long_s
    good = (
        (long_s > 8.0)
        & (r1 > 0.08)
        & (r2 > 0.10)
        & (r2 < 0.985)
        & np.isfinite(r1)
        & np.isfinite(r2)
    )
    # canonical vertex order = opposite long, mid, short side
    canon = np.take_along_axis(idx, order, axis=1)
    inv = np.stack([r1, r2], axis=1)
    return canon[good], inv[good], long_s[good]


def _match_triangles(
    ref_stars: np.ndarray,
    img_stars: np.ndarray,
    max_stars: int = 80,
    tol: float = 0.002,
):
    rc, ri, _ = _triangles(ref_stars, max_stars)
    ic, ii, _ = _triangles(img_stars, max_stars)
    if len(rc) == 0 or len(ic) == 0:
        empty3 = np.zeros((0, 3, 2))
        empty2 = np.zeros((0, 2))
        return empty3, empty3, empty2, empty2, 0
    tree_i = cKDTree(ii)
    tree_r = cKDTree(ri)
    d_ri, j = tree_i.query(ri, k=1, distance_upper_bound=tol)
    d_ir, i = tree_r.query(ii, k=1, distance_upper_bound=tol)
    pairs = []
    for a in range(len(ri)):
        b = int(j[a])
        if b >= len(ii) or not np.isfinite(d_ri[a]):
            continue
        if int(i[b]) == a:
            pairs.append((a, b))
    if not pairs:
        empty3 = np.zeros((0, 3, 2))
        empty2 = np.zeros((0, 2))
        return empty3, empty3, empty2, empty2, 0
    pa = np.array([p[0] for p in pairs], int)
    pb = np.array([p[1] for p in pairs], int)
    P3 = ref_stars[rc[pa], :2].astype(np.float64)     # K x 3 x 2
    Q3 = img_stars[ic[pb], :2].astype(np.float64)
    P = P3.reshape(-1, 2)
    Q = Q3.reshape(-1, 2)
    # Many triangles vote for the same star pair; keep unique coordinate pairs.
    if len(P):
        keys = np.round(np.concatenate([P, Q], axis=1), 3)
        _, first = np.unique(keys, axis=0, return_index=True)
        P, Q = P[first], Q[first]
    return P3, Q3, P.astype(np.float64), Q.astype(np.float64), len(P)


def _triangle_similarities(P3: np.ndarray, Q3: np.ndarray):
    """Least-squares similarity for each matched triangle."""
    if len(P3) == 0:
        return np.zeros(0, complex), np.zeros(0, complex)
    pm = P3.mean(axis=1)
    qm = Q3.mean(axis=1)
    dp = P3 - pm[:, None, :]
    dq = Q3 - qm[:, None, :]
    num = np.sum(
        (dq[..., 0] + 1j * dq[..., 1]) * (dp[..., 0] - 1j * dp[..., 1]),
        axis=1,
    )
    den = np.sum(dp[..., 0] ** 2 + dp[..., 1] ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = num / den
    t = (qm[:, 0] + 1j * qm[:, 1]) - a * (pm[:, 0] + 1j * pm[:, 1])
    mag = np.abs(a)
    good = np.isfinite(a) & np.isfinite(t) & (den > 1e-6) & (mag > 0.5) & (mag < 2.0)
    return a[good], t[good]


def _vote_similarity(
    P3: np.ndarray,
    Q3: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    tol_px: float,
):
    """Deterministic coarse fit: triangle transforms vote for rotation/scale."""
    a_cand, t_cand = _triangle_similarities(P3, Q3)
    if len(a_cand) < 3:
        return None
    ang = np.angle(a_cand)
    logscale = np.log(np.abs(a_cand))
    # rotation/scale histogram (correct triangles form a strong peak)
    bins = (720, 400)
    rng = [[-np.pi, np.pi], [-0.7, 0.7]]
    hist, ang_edges, sc_edges = np.histogram2d(ang, logscale, bins=bins, range=rng)
    if ndimage is not None:
        smooth = ndimage.uniform_filter(hist, size=3, mode="nearest")
    else:
        smooth = hist
    k0, k1 = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    if smooth[k0, k1] < 2:
        return None
    da = (rng[0][1] - rng[0][0]) / bins[0]
    ds = (rng[1][1] - rng[1][0]) / bins[1]
    ca = 0.5 * (ang_edges[k0] + ang_edges[k0 + 1])
    cs = 0.5 * (sc_edges[k1] + sc_edges[k1 + 1])
    close = (
        np.abs(np.angle(np.exp(1j * (ang - ca)))) < 3.0 * da
    ) & (np.abs(logscale - cs) < 3.0 * ds)
    if close.sum() < 2:
        return None
    ang_med = ca + float(np.median(np.angle(np.exp(1j * (ang[close] - ca)))))
    scale_med = float(np.exp(np.median(logscale[close])))
    a0 = scale_med * complex(math.cos(ang_med), math.sin(ang_med))
    t0 = complex(np.median(t_cand[close].real), np.median(t_cand[close].imag))

    # pick point correspondences consistent with the voted transform
    best = None
    for _ in range(3):
        res = np.abs((Q[:, 0] + 1j * Q[:, 1]) - (a0 * (P[:, 0] + 1j * P[:, 1]) + t0))
        keep = res < max(tol_px * 2.0, 6.0)
        if keep.sum() < 6:
            break
        a, t = _fit_similarity(P[keep], Q[keep])
        res = np.abs((Q[:, 0] + 1j * Q[:, 1]) - (a * (P[:, 0] + 1j * P[:, 1]) + t))
        keep = res < tol_px
        if keep.sum() < 6:
            break
        a0, t0 = a, t
        best = (a, t, keep)
    return best


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------
def _fit_similarity(P: np.ndarray, Q: np.ndarray) -> tuple[complex, complex]:
    A = np.stack([P[:, 0] + 1j * P[:, 1], np.ones(len(P), np.complex128)], axis=1)
    coef, *_ = np.linalg.lstsq(A, Q[:, 0] + 1j * Q[:, 1], rcond=None)
    return complex(coef[0]), complex(coef[1])


def _similarity_matrix(a: complex, t: complex) -> np.ndarray:
    return np.array(
        [[a.real, -a.imag, t.real], [a.imag, a.real, t.imag], [0, 0, 1]],
        np.float64,
    )


def _rodrigues(rx: float, ry: float, rz: float) -> np.ndarray:
    """Rotation matrix from a rotation vector (radians)."""
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    kx, ky, kz = rx / theta, ry / theta, rz / theta
    cross = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], np.float64
    )
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(theta) * cross
        + (1.0 - math.cos(theta)) * (cross @ cross)
    )


def _rotation_homography(
    f: float,
    rx: float,
    ry: float,
    rz: float,
    cx: float,
    cy: float,
    tx: float,
    ty: float,
) -> np.ndarray:
    """``q = pi(K R K^-1 p) + (tx, ty)`` as a single 3x3 matrix."""
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], np.float64)
    Kinv = np.array(
        [[1.0 / f, 0.0, -cx / f], [0.0, 1.0 / f, -cy / f], [0.0, 0.0, 1.0]],
        np.float64,
    )
    T = np.eye(3, dtype=np.float64)
    T[0, 2] = tx
    T[1, 2] = ty
    return T @ (K @ _rodrigues(rx, ry, rz) @ Kinv)


def _fit_rotation(
    P: np.ndarray,
    Q: np.ndarray,
    cx: float,
    cy: float,
    width: float,
    diag: float,
    rz0: float = 0.0,
    tx0: float = 0.0,
    ty0: float = 0.0,
) -> dict | None:
    """Fit the 5-parameter rotation homography plus a pixel translation.

    The free parameters are ``[log(f), rx, ry, rz, tx, ty]``.  Returns a dict
    with ``H``, ``focal``, ``rotation`` (degrees), ``rms`` (inlier, pixels),
    ``inliers`` (boolean mask) and per-point ``residual``.
    """
    try:
        from scipy.optimize import least_squares
    except Exception:  # pragma: no cover
        return None
    P = np.asarray(P, np.float64)
    Q = np.asarray(Q, np.float64)
    if len(P) < 4:
        return None
    width = max(float(width), 1.0)
    diag = max(float(diag), 1.0)

    def model(params: np.ndarray):
        H = _rotation_homography(
            float(np.exp(params[0])),
            float(params[1]),
            float(params[2]),
            float(params[3]),
            cx,
            cy,
            float(params[4]),
            float(params[5]),
        )
        den = H[2, 0] * P[:, 0] + H[2, 1] * P[:, 1] + H[2, 2]
        safe = np.where(np.abs(den) > 1e-9, den, 1.0)
        sx = (H[0, 0] * P[:, 0] + H[0, 1] * P[:, 1] + H[0, 2]) / safe
        sy = (H[1, 0] * P[:, 0] + H[1, 1] * P[:, 1] + H[1, 2]) / safe
        return sx, sy, H

    f0 = 1.2 * diag

    def residual(params: np.ndarray) -> np.ndarray:
        sx, sy, _ = model(params)
        # A weak prior keeps the focal length at its sensible starting value
        # when the data cannot constrain it (a pure in-plane rotation).
        prior = 0.25 * (params[0] - math.log(f0))
        return np.concatenate([sx - Q[:, 0], sy - Q[:, 1], [prior]])

    angle = math.radians(30.0)
    lo = np.array(
        [math.log(0.4 * width), -angle, -angle, -angle, -diag, -diag]
    )
    hi = np.array(
        [math.log(4.0 * width), angle, angle, angle, diag, diag]
    )
    x0 = np.array(
        [math.log(1.2 * diag), 0.0, 0.0, rz0, tx0, ty0], np.float64
    )
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    try:
        result = least_squares(
            residual,
            x0,
            bounds=(lo, hi),
            loss="soft_l1",
            f_scale=2.0,
            max_nfev=200,
        )
    except Exception:
        return None
    sx, sy, H = model(result.x)
    res = np.hypot(sx - Q[:, 0], sy - Q[:, 1])
    inliers = res <= 2.0
    if not np.any(inliers):
        return None
    return {
        "H": H,
        "focal": float(np.exp(result.x[0])),
        "rotvec": tuple(float(v) for v in result.x[1:4]),
        "rotation": math.degrees(float(np.linalg.norm(result.x[1:4]))),
        "rms": float(np.sqrt(np.mean(res[inliers] ** 2))),
        "inliers": inliers,
        "residual": res,
    }


def _ransac_similarity(
    P: np.ndarray,
    Q: np.ndarray,
    tol: float,
    iters: int = 3000,
    rng: np.random.Generator | None = None,
) -> tuple[complex, complex, np.ndarray]:
    n = len(P)
    if n < 2:
        return 1 + 0j, 0 + 0j, np.zeros(n, bool)
    rng = rng or np.random.default_rng(12345)
    Pc = P[:, 0] + 1j * P[:, 1]
    Qc = Q[:, 0] + 1j * Q[:, 1]
    best_count = -1
    best_a, best_t = 1 + 0j, 0 + 0j
    batch = 256
    done = 0
    while done < iters:
        b = min(batch, iters - done)
        i = rng.integers(0, n, size=b)
        j = rng.integers(0, n, size=b)
        distinct = i != j
        dp = Pc[i] - Pc[j]
        dq = Qc[i] - Qc[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            a = dq / dp
            t = Qc[i] - a * Pc[i]
        mag = np.abs(a)
        valid = distinct & np.isfinite(a) & (mag > 0.5) & (mag < 2.0)
        if not np.any(valid):
            done += b
            continue
        a = a[valid]
        t = t[valid]
        pred = a[:, None] * Pc[None, :] + t[:, None]       # b x n
        res = np.abs(pred - Qc[None, :])
        counts = (res < tol).sum(axis=1)
        k = int(np.argmax(counts))
        if counts[k] > best_count:
            best_count = int(counts[k])
            best_a, best_t = complex(a[k]), complex(t[k])
        done += b

    if best_count < 2:
        return best_a, best_t, np.zeros(n, bool)
    for _ in range(2):
        pred = best_a * Pc + best_t
        inl = np.abs(pred - Qc) < tol
        if inl.sum() < 2:
            break
        best_a, best_t = _fit_similarity(P[inl], Q[inl])
    pred = best_a * Pc + best_t
    inl = np.abs(pred - Qc) < tol
    return best_a, best_t, inl


def _fit_radial(
    P: np.ndarray,
    Q: np.ndarray,
    a: complex,
    t: complex,
    center: tuple[float, float],
    rn: float,
) -> tuple[float, complex, complex, float]:
    """Fit a single radial distortion coefficient on the reference side.

    Returns ``(k1, a, t, rms)``; ``k1`` is 0 when distortion does not help.
    """
    try:
        from scipy.optimize import least_squares
    except Exception:  # pragma: no cover
        return 0.0, 0.0

    cx, cy = center
    diag = max(rn, 1.0)

    def residual(params):
        ar, ai, tx, ty, k1 = params
        aa = ar + 1j * ai
        dx = P[:, 0] - cx
        dy = P[:, 1] - cy
        r2 = (dx * dx + dy * dy) / (rn * rn)
        f = 1.0 + k1 * r2
        xd = cx + dx * f
        yd = cy + dy * f
        pred = aa * (xd + 1j * yd) + (tx + 1j * ty)
        d = pred - (Q[:, 0] + 1j * Q[:, 1])
        return np.concatenate([d.real, d.imag])

    p0 = np.array([a.real, a.imag, t.real, t.imag, 0.0])
    lo = np.array([-4, -4, -diag * 4, -diag * 4, -0.35])
    hi = np.array([4, 4, diag * 4, diag * 4, 0.35])
    try:
        res = least_squares(residual, p0, bounds=(lo, hi), loss="soft_l1",
                            f_scale=2.0, max_nfev=120)
    except Exception:
        return 0.0, a, t, 0.0
    ar, ai, tx, ty, k1 = res.x
    rms0 = float(np.sqrt(np.mean(np.abs(
        a * (P[:, 0] + 1j * P[:, 1]) + t - (Q[:, 0] + 1j * Q[:, 1])) ** 2)))
    # Compare the two models in the same units.  ``residual`` returns real and
    # imaginary parts as a 2N vector, so sqrt(mean(d*d)) was exactly rms0/sqrt(2)
    # -- the old test therefore accepted distortion on every single frame.
    dx = P[:, 0] - cx
    dy = P[:, 1] - cy
    factor = 1.0 + k1 * (dx * dx + dy * dy) / (rn * rn)
    xd = cx + dx * factor
    yd = cy + dy * factor
    pred = (ar + 1j * ai) * (xd + 1j * yd) + (tx + 1j * ty)
    rms1 = float(np.sqrt(np.mean(np.abs(pred - (Q[:, 0] + 1j * Q[:, 1])) ** 2)))
    if rms1 > rms0 * 0.98 or abs(k1) < 1e-5:
        return 0.0, a, t, rms0
    return float(k1), complex(ar, ai), complex(tx, ty), rms1


def _homography(P: np.ndarray, Q: np.ndarray, tol: float):
    if cv2 is not None and len(P) >= 4:
        H, mask = cv2.findHomography(P.reshape(-1, 1, 2), Q.reshape(-1, 1, 2),
                                     cv2.RANSAC, tol)
        if H is not None:
            inl = mask.ravel().astype(bool)
            if inl.sum() >= 4:
                H2, _ = cv2.findHomography(P[inl].reshape(-1, 1, 2),
                                           Q[inl].reshape(-1, 1, 2), 0)
                if H2 is not None:
                    H = H2
            return H.astype(np.float64), inl
    # DLT + RANSAC fallback
    rng = np.random.default_rng(7)
    best = (None, np.zeros(len(P), bool), -1)
    for _ in range(2000):
        idx = rng.choice(len(P), 4, replace=False)
        H = _dlt(P[idx], Q[idx])
        if H is None:
            continue
        mapped = np.stack([
            (H[0, 0] * P[:, 0] + H[0, 1] * P[:, 1] + H[0, 2]),
            (H[1, 0] * P[:, 0] + H[1, 1] * P[:, 1] + H[1, 2]),
        ], 1)
        den = H[2, 0] * P[:, 0] + H[2, 1] * P[:, 1] + H[2, 2]
        ok = np.abs(den) > 1e-9
        mapped = mapped / np.where(ok, den, np.nan)[:, None]
        res = np.linalg.norm(mapped - Q, axis=1)
        inl = np.isfinite(res) & (res < tol)
        if inl.sum() > best[2]:
            best = (H, inl, int(inl.sum()))
    if best[0] is None:
        return None, np.zeros(len(P), bool)
    H = best[0]
    if best[1].sum() >= 4:
        H2 = _dlt(P[best[1]], Q[best[1]])
        if H2 is not None:
            H = H2
    return H, best[1]


def _dlt(P: np.ndarray, Q: np.ndarray):
    rows = []
    for (x, y), (u, v) in zip(P, Q):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(rows, np.float64)
    try:
        _, _, vt = np.linalg.svd(A)
        H = vt[-1].reshape(3, 3)
    except Exception:
        return None
    if abs(H[2, 2]) < 1e-12:
        return None
    H = H / H[2, 2]
    return H


# ---------------------------------------------------------------------------
# Guided matching helpers
# ---------------------------------------------------------------------------
def _guided_matches(
    ref_stars: np.ndarray,
    img_stars: np.ndarray,
    al: Alignment,
    gate: float,
    ratio: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Match stars by predicting their positions with a current transform."""
    pts = ref_stars[:, :2].astype(np.float64)
    if len(pts) == 0 or len(img_stars) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pred = al.map_points(pts)
    tree = cKDTree(img_stars[:, :2])
    dist, idx = tree.query(pred, k=2, distance_upper_bound=gate)
    good = (
        np.isfinite(dist[:, 0])
        & (idx[:, 0] < len(img_stars))
        & (dist[:, 0] < gate)
    )
    # nearest neighbour must be clearly better than the runner-up
    good &= dist[:, 0] < ratio * np.maximum(dist[:, 1], 1e-6)
    order = np.argsort(dist[:, 0])
    seen: set[int] = set()
    keep: list[int] = []
    for o in order:
        if not good[o]:
            continue
        j = int(idx[o, 0])
        if j in seen:
            continue
        seen.add(j)
        keep.append(int(o))
    if not keep:
        return np.zeros((0, 2)), np.zeros((0, 2))
    keep_arr = np.asarray(keep, int)
    return pts[keep_arr], img_stars[idx[keep_arr, 0], :2].astype(np.float64)


def _nearest_spacing(stars: np.ndarray) -> float:
    pts = stars[:, :2]
    if len(pts) < 2:
        return 50.0
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=2)
    return float(np.median(d[:, 1]))


def _support(
    al: Alignment,
    ref_stars: np.ndarray,
    img_stars: np.ndarray,
    tol: float,
) -> int:
    """One-to-one star support: each image star may support only one prediction.

    The old nearest-neighbour count let several reference stars claim the same
    image star, so a wrong transform on a crowded field looked well supported.
    """
    if len(ref_stars) == 0 or len(img_stars) == 0:
        return 0
    P, _Q = _guided_matches(ref_stars, img_stars, al, tol, ratio=1e9)
    return int(len(P))


def _residual_rms(al: Alignment, P: np.ndarray, Q: np.ndarray) -> float:
    if len(P) == 0:
        return float("inf")
    mapped = al.map_points(P)
    r = np.linalg.norm(mapped - Q, axis=1)
    return float(np.sqrt(np.mean(r * r)))


def _central_similarity(
    ref_stars: np.ndarray,
    img_stars: np.ndarray,
    cx: float,
    cy: float,
    icx: float,
    icy: float,
    rn: float,
    gate: float,
):
    """Estimate a zoom/rotation/translation from near-centre stars only.

    Distortion is weakest at the optical centre, so this estimate is nearly
    bias-free even when the full frame is strongly distorted.
    """
    best = None
    for frac in (0.25, 0.35, 0.45):
        rr = np.hypot(ref_stars[:, 0] - cx, ref_stars[:, 1] - cy)
        ri = np.hypot(img_stars[:, 0] - icx, img_stars[:, 1] - icy)
        br = ref_stars[rr <= frac * rn]
        bi = img_stars[ri <= frac * rn]
        if len(br) < 6 or len(bi) < 6:
            continue
        P3, Q3, P, Q, pairs = _match_triangles(br, bi, max_stars=120, tol=0.01)
        if len(P) < 6:
            continue
        voted = _vote_similarity(P3, Q3, P, Q, gate)
        if voted is None:
            continue
        a, t, _inl = voted
        supp = _support(_similarity_alignment(a, t, cx, cy, rn),
                        ref_stars, img_stars, gate)
        if best is None or supp > best[0]:
            best = (supp, a, t)
    if best is None:
        return None
    return best[1], best[2]


def _radial_from_center(
    ref_stars: np.ndarray,
    img_stars: np.ndarray,
    a0: complex,
    t0: complex,
    cx: float,
    cy: float,
    rn: float,
    gate: float,
    lo: float = -0.28,
    hi: float = 0.28,
    step: float = 0.005,
):
    """Search the radial coefficient that explains the most stars."""
    tree = cKDTree(img_stars[:, :2])
    best = None
    for k1 in np.arange(lo, hi + 1e-9, step):
        al = _similarity_alignment(a0, t0, cx, cy, rn, float(k1))
        pred = al.map_points(ref_stars[:, :2])
        d, _ = tree.query(pred, k=1, distance_upper_bound=gate)
        supp = int(np.sum(np.isfinite(d)))
        if best is None or supp > best[0]:
            best = (supp, float(k1))
    if best is None or best[0] < 8:
        return None
    _, k1 = best
    a, t = a0, t0
    al = _similarity_alignment(a, t, cx, cy, rn, k1)
    for _ in range(5):
        pred = al.map_points(ref_stars[:, :2])
        d, idx = tree.query(pred, k=1, distance_upper_bound=gate)
        ok = np.isfinite(d) & (idx < len(img_stars))
        if ok.sum() < 8:
            return None
        k1n, an, tn, _r = _fit_radial(ref_stars[ok, :2], img_stars[idx[ok], :2],
                                      a, t, (cx, cy), rn)
        if abs(k1n) < 1e-5:
            break
        a, t, k1 = an, tn, k1n
        al = _similarity_alignment(a, t, cx, cy, rn, k1)
    if abs(k1) < 1e-5:
        return None
    return a, t, k1


def _similarity_alignment(a: complex, t: complex, cx: float, cy: float,
                          rn: float, k1: float = 0.0) -> Alignment:
    # The radial coefficient is fitted as q = H * D(p), so keep that order
    # internally even though the default map is D * H * D^-1.
    return Alignment(H=_similarity_matrix(a, t), kind="similarity",
                     k1=k1, cx=cx, cy=cy, rn=rn,
                     radial_order="distort_first")


def _seed_alignment(
    seed_H,
    ref_stars: np.ndarray,
    img_stars: np.ndarray,
    gate: float,
    cx: float,
    cy: float,
    rn: float,
):
    """Bootstrap the fit from a known-good coarse transform.

    A FITS WCS supplies such a transform, and so does the previously aligned
    frame of a time sequence.  Guided matching through the seed produces
    correspondences even when the star pattern is too sparse for triangle
    voting, which is the usual reason a frame at the end of a long rotation
    fails.  Returns ``(alignment, a, t, matches)`` or ``None``.
    """
    if seed_H is None:
        return None
    H = np.asarray(seed_H, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None
    det = float(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0])
    if not (0.05 < abs(det) < 20.0):
        return None
    al0 = Alignment(H=H, kind="seed")
    P, Q = _guided_matches(ref_stars, img_stars, al0, gate, ratio=0.9)
    if len(P) < 6:
        P, Q = _guided_matches(ref_stars, img_stars, al0, gate, ratio=1e9)
    if len(P) < 6:
        return None
    # The seed can be tens of pixels off at the frame corners while still
    # being right in the middle, so reject gross errors with a tolerance that
    # scales with the gate rather than with the star spacing.
    a, t, inl = _ransac_similarity(
        P, Q, tol=max(6.0, 0.10 * gate), iters=4000)
    if int(inl.sum()) < 6:
        return None
    a, t = _fit_similarity(P[inl], Q[inl])
    return _similarity_alignment(a, t, cx, cy, rn), a, t, int(len(P))


# ---------------------------------------------------------------------------
# Public alignment API
# ---------------------------------------------------------------------------
def estimate_alignment(
    ref_stars: np.ndarray,
    img_stars: np.ndarray,
    ref_shape: tuple[int, int],
    img_shape: tuple[int, int],
    mode: str = "off",
    log=None,
    seed_H: np.ndarray | None = None,
) -> Alignment:
    """Estimate the reference -> image transform from two star lists.

    ``mode`` is one of ``off`` (similarity), ``rotation`` (fixed-tripod
    ``K R K^-1`` homography with a fitted focal length), ``lens`` (similarity
    plus radial distortion) or ``complex`` (free homography).  ``seed_H`` is
    an optional coarse reference -> image transform (FITS WCS or a
    neighbouring frame) used to skip triangle voting.
    """
    rh, rw = ref_shape[:2]
    ih, iw = img_shape[:2]
    diag = math.hypot(max(rw, iw), max(rh, ih))
    cx, cy = rw / 2.0, rh / 2.0
    rn = 0.5 * math.hypot(rw, rh)

    if len(ref_stars) < 6 or len(img_stars) < 6:
        note = f"too few stars (reference {len(ref_stars)}, image {len(img_stars)})"
        return Alignment(success=False, note=note)

    # ---- coarse: a supplied seed, else triangle invariants + vote -----------
    gate_tight = max(4.0, 0.0010 * diag)
    spacing = _nearest_spacing(img_stars)
    gate_wide = max(12.0, min(0.55 * spacing, 0.12 * diag))

    seeded = _seed_alignment(seed_H, ref_stars, img_stars, gate_wide,
                             cx, cy, rn)
    if seeded is not None:
        al, a, t, pairs = seeded
    else:
        P3 = Q3 = np.zeros((0, 3, 2))
        P = Q = np.zeros((0, 2))
        pairs = 0
        for max_stars, inv_tol in ((80, 0.0015), (120, 0.003)):
            P3, Q3, P, Q, pairs = _match_triangles(
                ref_stars, img_stars, max_stars=max_stars, tol=inv_tol)
            if pairs >= 6 and len(P) >= 6:
                break
        if len(P) < 6:
            return Alignment(success=False,
                             note="not enough matching star patterns")

        tol_coarse = max(3.0, 0.0008 * diag)
        voted = _vote_similarity(P3, Q3, P, Q, tol_coarse)
        if voted is not None:
            a, t, inl = voted
        else:
            a, t, inl = _ransac_similarity(P, Q, tol=tol_coarse, iters=8000)
        if inl.sum() < 6:
            return Alignment(success=False,
                             note=f"alignment failed ({pairs} triangle matches)")
        al = _similarity_alignment(a, t, cx, cy, rn)

    # ---- refine: predict, re-match, re-fit ---------------------------------
    for _ in range(2):
        Pg, Qg = _guided_matches(ref_stars, img_stars, al, gate_tight, ratio=0.9)
        if len(Pg) < 6:
            break
        a2, t2, inl2 = _ransac_similarity(Pg, Qg, tol=gate_tight, iters=2500)
        if inl2.sum() < 6:
            break
        a, t = _fit_similarity(Pg[inl2], Qg[inl2])
        al = _similarity_alignment(a, t, cx, cy, rn)

    Ps, Qs = _guided_matches(ref_stars, img_stars, al, gate_tight, ratio=0.9)
    support = max(_support(al, ref_stars, img_stars, gate_tight), len(Ps))
    rms = _residual_rms(al, Ps, Qs)
    if support < 6:
        return Alignment(success=False, note="alignment is not reliable")

    kind = "similarity"
    H = al.H
    k1 = 0.0
    focal = 0.0
    rotvec: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radial_order = "undistort_first"
    note = ""
    out_inliers: int | None = None
    out_matches: int | None = None

    # ---- complex distortion: guided homography -----------------------------
    if mode == "complex":
        Pg, Qg = _guided_matches(ref_stars, img_stars, al, gate_wide, ratio=0.55)
        if len(Pg) >= 10:
            Hh, _mask = _homography(Pg, Qg, tol=gate_tight)
            if Hh is not None:
                alh = Alignment(H=Hh, kind="homography")
                for _ in range(2):
                    P2, Q2 = _guided_matches(ref_stars, img_stars, alh,
                                             gate_tight, ratio=0.9)
                    if len(P2) < 8:
                        break
                    H2, _m = _homography(P2, Q2, tol=gate_tight)
                    if H2 is None:
                        break
                    alh = Alignment(H=H2, kind="homography")
                supp_h = _support(alh, ref_stars, img_stars, gate_tight)
                Ph, Qh = _guided_matches(ref_stars, img_stars, alh,
                                         gate_tight, ratio=0.9)
                rms_h = _residual_rms(alh, Ph, Qh)
                det = float(np.linalg.det(Hh[:2, :2]))
                if supp_h >= max(8, int(0.9 * support)) and 0.1 < abs(det) < 10.0:
                    H, kind, k1 = alh.H, "homography", 0.0
                    support, rms = supp_h, rms_h

    # ---- lens distortion: radial coefficient -------------------------------
    elif mode == "lens":
        boot = None
        centre = _central_similarity(ref_stars, img_stars, cx, cy,
                                     iw / 2.0, ih / 2.0, rn, gate_tight)
        if centre is not None:
            boot = _radial_from_center(ref_stars, img_stars,
                                       centre[0], centre[1],
                                       cx, cy, rn, gate_tight)
        if boot is None:
            # fall back to a broad guided similarity search
            Pg, Qg = _guided_matches(ref_stars, img_stars, al, gate_wide,
                                     ratio=0.55)
            if len(Pg) >= 10:
                a_g, t_g, _inl = _ransac_similarity(
                    Pg, Qg, tol=gate_wide, iters=4000)
                boot = _radial_from_center(ref_stars, img_stars,
                                           a_g, t_g, cx, cy, rn, gate_tight)
        if boot is not None:
            a_boot, t_boot, k1_best = boot
            alr = _similarity_alignment(a_boot, t_boot, cx, cy, rn, k1_best)
            for _ in range(3):
                P2, Q2 = _guided_matches(ref_stars, img_stars, alr,
                                         gate_tight, ratio=0.9)
                if len(P2) < 8:
                    break
                k1b, a2, t2, _rb = _fit_radial(P2, Q2, a_boot, t_boot,
                                               (cx, cy), rn)
                if abs(k1b) < 1e-5:
                    break
                a_boot, t_boot, k1_best = a2, t2, k1b
                alr = _similarity_alignment(a_boot, t_boot, cx, cy, rn, k1_best)
            supp_r = _support(alr, ref_stars, img_stars, gate_tight)
            P4, Q4 = _guided_matches(ref_stars, img_stars, alr,
                                     gate_tight, ratio=0.9)
            rms_r = _residual_rms(alr, P4, Q4)
            if k1_best and supp_r >= max(8, int(0.9 * support)):
                H, k1 = alr.H, k1_best
                radial_order = "distort_first"
                support, rms = supp_r, rms_r

    # ---- rotation homography: fixed tripod --------------------------------
    elif mode == "rotation":
        Pfit, Qfit = Ps, Qs
        if len(Pfit) < 6:
            Pfit, Qfit = _guided_matches(ref_stars, img_stars, al, gate_wide,
                                         ratio=0.55)
        fitted = _fit_rotation(
            Pfit, Qfit, cx, cy, max(rw, iw), diag,
            rz0=math.atan2(a.imag, a.real), tx0=t.real, ty0=t.imag,
        )
        matched = len(Pfit)
        accepted = False
        if fitted is not None:
            f = fitted["focal"]
            accepted = (
                0.4 * max(rw, iw) <= f <= 4.0 * max(rw, iw)
                and fitted["rotation"] <= 30.0
                and int(fitted["inliers"].sum()) >= max(12, int(0.25 * matched))
                and fitted["rms"] <= max(2.0, 0.8 * rms)
            )
        if accepted:
            al_rot = Alignment(H=fitted["H"], kind="rotation",
                               cx=cx, cy=cy, rn=rn, focal=fitted["focal"],
                               rotvec=fitted["rotvec"])
            H, kind, focal = fitted["H"], "rotation", fitted["focal"]
            rotvec = fitted["rotvec"]
            support = _support(al_rot, ref_stars, img_stars, gate_tight)
            rms = fitted["rms"]
            out_matches = int(matched)
        else:
            note = "rotation model rejected; similarity fallback"

    # ---- sanity checks ------------------------------------------------------
    scale = math.hypot(H[0, 0], H[1, 0])
    if kind != "homography" and not (0.75 < scale < 1.35):
        return Alignment(success=False, note=f"implausible scale {scale:.2f}")
    if kind == "homography":
        det = float(np.linalg.det(H[:2, :2]))
        if not (0.4 < abs(det) < 2.5):
            return Alignment(success=False, note=f"implausible distortion ({det:.2f})")
    if not np.all(np.isfinite(H)):
        return Alignment(success=False, note="invalid transform")
    # One-to-one support (each image star may back only one prediction) is much
    # stricter than the old nearest-neighbour count, so 10 % of the shorter star
    # list is already far above chance; the acceptance checks and the pipeline's
    # resolution-aware residual limit do the rest.
    required = max(8, int(0.10 * min(len(ref_stars), len(img_stars))))
    if support < required:
        return Alignment(
            success=False,
            note=f"only {support} stars matched (need {required})",
        )

    if out_inliers is None:
        out_inliers = int(support)
    if out_matches is None:
        out_matches = int(pairs)

    # ``rms`` is the inlier residual.  A coverage residual over every star was
    # tried and rejected: when the two frames have very different star depths
    # (thin cloud, focus) most reference stars have no counterpart, so the
    # metric grew with the *rotation* between frames and wrongly discarded
    # everything more than ~2 degrees from the base.  Support plus the
    # acceptance checks above are the reliable gates; the pipeline still
    # applies a resolution-aware residual limit as a backstop.

    return Alignment(
        H=H, kind=kind, k1=k1,
        cx=cx, cy=cy, rn=rn, focal=focal, rotvec=rotvec,
        radial_order=radial_order,
        inliers=out_inliers, matches=out_matches, rms=rms,
        success=True, note=note,
    )


def estimate_translation(
    ref_luma: np.ndarray,
    img_luma: np.ndarray,
    max_dim: int = 1200,
) -> Alignment:
    """Phase-correlation translation fallback when stars are hard to match."""
    from .imageops import resize_to_max

    ref, _ = resize_to_max(ref_luma.astype(np.float32), max_dim)
    img, _ = resize_to_max(img_luma.astype(np.float32), max_dim)
    h = min(ref.shape[0], img.shape[0])
    w = min(ref.shape[1], img.shape[1])
    ref = ref[:h, :w]
    img = img[:h, :w]
    if ref.size == 0:
        return Alignment(success=False, note="empty images for fallback")
    if cv2 is not None:
        try:
            (dx, dy), response = cv2.phaseCorrelate(ref, img)
        except Exception:
            return Alignment(success=False, note="phase correlation failed")
        # phaseCorrelate works on the resized arrays; scale back up
        sx = ref_luma.shape[1] / ref.shape[1]
        sy = ref_luma.shape[0] / ref.shape[0]
        # choose the translation sign that actually reduces difference
        best = None
        for sign in (1.0, -1.0):
            Hs = np.array([[1, 0, sign * dx * sx], [0, 1, sign * dy * sy], [0, 0, 1]])
            shifted = _shift_image(img, sign * dx, sign * dy)
            err = float(np.mean(np.abs(shifted - ref)))
            if best is None or err < best[0]:
                best = (err, Hs)
        return Alignment(H=best[1], kind="similarity", inliers=0, rms=best[0],
                         note="translation fallback (low confidence)")
    # FFT fallback
    f_ref = np.fft.rfft2(ref - ref.mean())
    f_img = np.fft.rfft2(img - img.mean())
    cross = f_ref * np.conj(f_img)
    cross /= np.maximum(np.abs(cross), 1e-9)
    corr = np.fft.irfft2(cross, s=ref.shape)
    peak = np.unravel_index(np.argmax(corr), corr.shape)
    dy = peak[0] if peak[0] < h // 2 else peak[0] - h
    dx = peak[1] if peak[1] < w // 2 else peak[1] - w
    sx = ref_luma.shape[1] / ref.shape[1]
    sy = ref_luma.shape[0] / ref.shape[0]
    H = np.array([[1, 0, -dx * sx], [0, 1, -dy * sy], [0, 0, 1]], np.float64)
    return Alignment(H=H, kind="similarity", rms=0.0,
                     note="translation fallback (low confidence)")


def _shift_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    if cv2 is not None:
        M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    if ndimage is not None:
        return ndimage.shift(img, (dy, dx), order=1, mode="nearest")
    return img


# ---------------------------------------------------------------------------
# Warping
# ---------------------------------------------------------------------------
def warp_tile(
    src: np.ndarray,
    al: Alignment,
    x0: int,
    y0: int,
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp a tile of the reference frame into the source image.

    Returns ``(float32 RGB tile in 0..1, valid_mask)``.
    """
    y1 = y0 + h
    x1 = x0 + w
    if al.is_identity():
        tile = src[y0:y1, x0:x1]
        out = to_float(tile)
        return out, np.ones((h, w), bool)

    yy, xx = np.mgrid[y0:y1, x0:x1]
    xx = xx.astype(np.float32)
    yy = yy.astype(np.float32)
    sx, sy, ok = al.map_xy(xx, yy)
    sh, sw = src.shape[:2]
    ok = ok & (sx >= 0) & (sx <= sw - 1) & (sy >= 0) & (sy <= sh - 1) & np.isfinite(sx) & np.isfinite(sy)
    sx = np.nan_to_num(sx, nan=0.0, posinf=0.0, neginf=0.0)
    sy = np.nan_to_num(sy, nan=0.0, posinf=0.0, neginf=0.0)
    sx = np.clip(sx, 0, sw - 1).astype(np.float32)
    sy = np.clip(sy, 0, sh - 1).astype(np.float32)

    if cv2 is not None:
        warped = cv2.remap(src, sx, sy, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        out = to_float(warped)
    elif ndimage is not None:
        out = np.empty((h, w, 3), np.float32)
        for c in range(3):
            out[..., c] = ndimage.map_coordinates(
                to_float(src[..., c]), [sy, sx], order=1, mode="nearest")
    else:
        # nearest-neighbour fallback
        idx_y = np.clip(np.round(sy).astype(int), 0, sh - 1)
        idx_x = np.clip(np.round(sx).astype(int), 0, sw - 1)
        out = to_float(src[idx_y, idx_x])
    out[~ok] = 0.0
    return out, ok
