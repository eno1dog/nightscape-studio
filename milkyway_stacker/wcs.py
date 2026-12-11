"""Minimal FITS world-coordinate support for plate-solved registration.

Only the gnomonic (``TAN``) projection is implemented, because that is what
nearly every deep-sky acquisition program writes and what a small sensor
mosaic actually needs.  ``SIP`` polynomials are parsed past, not evaluated: the
star refinement that follows the WCS seed absorbs the few-pixel difference, and
refusing the header outright would lose the coarse alignment that makes a
crowded field tractable.

The public surface is deliberately small: parse a header into :class:`Wcs`,
convert pixels to sky and back, and turn a pair of solutions into the same
3x3 pixel-to-pixel transform the star aligner uses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_UNIT_SCALE = {
    "deg": 1.0,
    "degree": 1.0,
    "degrees": 1.0,
    "arcmin": 1.0 / 60.0,
    "arcsec": 1.0 / 3600.0,
    "rad": 180.0 / math.pi,
    "radian": 180.0 / math.pi,
    "radians": 180.0 / math.pi,
}


class WcsError(ValueError):
    pass


def _float(header: dict, key: str, default=None) -> float | None:
    value = header.get(key, default)
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    # A non-finite value cannot describe a real solution.  Raise so the caller
    # can ignore the whole header instead of accepting a time bomb that only
    # detonates later inside math.radians()/asin().
    if not math.isfinite(number):
        raise WcsError(f"{key} is not finite.")
    return number


def _unit(header: dict, key: str, default: str = "deg") -> float:
    text = str(header.get(key, default) or default).strip().lower()
    return _UNIT_SCALE.get(text, 1.0)


def _tan_pixel_to_world(xi: float, eta: float, crval: tuple[float, float]):
    """Gnomonic native coordinates (degrees) -> celestial coordinates."""
    ra0, dec0 = math.radians(crval[0]), math.radians(crval[1])
    xi_r, eta_r = math.radians(xi), math.radians(eta)
    rho = math.hypot(xi_r, eta_r)
    if rho < 1e-12:
        return crval[0] % 360.0, crval[1]
    c = math.atan(rho)
    sinc, cosc = math.sin(c), math.cos(c)
    dec = math.asin(
        cosc * math.sin(dec0)
        + eta_r * sinc * math.cos(dec0) / rho
    )
    ra = ra0 + math.atan2(
        xi_r * sinc,
        rho * math.cos(dec0) * cosc - eta_r * math.sin(dec0) * sinc,
    )
    return math.degrees(ra) % 360.0, math.degrees(dec)


def _tan_world_to_pixel(ra: float, dec: float, crval: tuple[float, float]):
    """Celestial coordinates -> gnomonic native coordinates (degrees)."""
    ra0, dec0 = math.radians(crval[0]), math.radians(crval[1])
    ra_r, dec_r = math.radians(ra), math.radians(dec)
    dra = ra_r - ra0
    cosc = (math.sin(dec0) * math.sin(dec_r)
            + math.cos(dec0) * math.cos(dec_r) * math.cos(dra))
    if abs(cosc) < 1e-12:
        return float("nan"), float("nan")
    xi = math.cos(dec_r) * math.sin(dra) / cosc
    eta = (math.cos(dec0) * math.sin(dec_r)
           - math.sin(dec0) * math.cos(dec_r) * math.cos(dra)) / cosc
    return math.degrees(xi), math.degrees(eta)


@dataclass
class Wcs:
    """A TAN world-coordinate solution in the FITS pixel convention.

    ``crpix`` and ``crval`` are exactly as they appear in the header, so the
    reference pixel is 1-based.  ``cd`` is a 2x2 matrix in degrees per pixel.
    """

    crpix: tuple[float, float]
    crval: tuple[float, float]
    cd: np.ndarray
    ctype: tuple[str, str] = ("RA---TAN", "DEC--TAN")

    # ------------------------------------------------------------- parsing
    @classmethod
    def from_header(cls, header: dict | None) -> "Wcs | None":
        if not header:
            return None
        ctype1 = str(header.get("CTYPE1", "") or "").strip().upper()
        ctype2 = str(header.get("CTYPE2", "") or "").strip().upper()
        # Some writers leave CTYPE out; a CD matrix plus CRVAL is then the best
        # available hint and treating it as TAN is what other tools do.
        if not ctype1:
            ctype1 = "RA---TAN"
        if not ctype2:
            ctype2 = "DEC--TAN"
        if not ctype1.startswith("RA") or not ctype2.startswith("DEC"):
            return None
        if "TAN" not in ctype1 or "TAN" not in ctype2:
            return None

        try:
            # A header with non-finite axes cannot describe a usable array.
            for key in ("NAXIS", "NAXIS1", "NAXIS2", "NAXIS3"):
                if key in header and _float(header, key) is None:
                    return None
            crpix1 = _float(header, "CRPIX1")
            crpix2 = _float(header, "CRPIX2")
            crval1 = _float(header, "CRVAL1")
            crval2 = _float(header, "CRVAL2")
            if None in (crpix1, crpix2, crval1, crval2):
                return None
            cd = cls._cd_matrix(header)
        except WcsError:
            # One corrupt keyword (CRVAL=inf, a NaN PC element, ...) must make
            # the solution unusable, not abort the whole stacking job.
            return None
        if cd is None:
            return None
        if not np.all(np.isfinite(cd)):
            return None
        # A singular or absurd matrix is a broken solution, not a loose one.
        det = float(cd[0, 0] * cd[1, 1] - cd[0, 1] * cd[1, 0])
        if not np.isfinite(det) or abs(det) < 1e-14:
            return None
        return cls(
            crpix=(float(crpix1), float(crpix2)),
            crval=(float(crval1), float(crval2)),
            cd=cd,
            ctype=(ctype1, ctype2),
        )

    @staticmethod
    def _cd_matrix(header: dict) -> np.ndarray | None:
        sx = _unit(header, "CUNIT1")
        sy = _unit(header, "CUNIT2")
        cd11 = _float(header, "CD1_1")
        cd12 = _float(header, "CD1_2")
        cd21 = _float(header, "CD2_1")
        cd22 = _float(header, "CD2_2")
        if None not in (cd11, cd12, cd21, cd22):
            return np.array([[cd11, cd12], [cd21, cd22]], np.float64) \
                * np.array([[sx, sx], [sy, sy]], np.float64)

        cdelt1 = _float(header, "CDELT1")
        cdelt2 = _float(header, "CDELT2")
        if cdelt1 is None or cdelt2 is None:
            return None
        pc = np.eye(2, dtype=np.float64)
        pc11 = _float(header, "PC1_1")
        pc12 = _float(header, "PC1_2")
        pc21 = _float(header, "PC2_1")
        pc22 = _float(header, "PC2_2")
        if None not in (pc11, pc12, pc21, pc22):
            pc = np.array([[pc11, pc12], [pc21, pc22]], np.float64)
        else:
            crota = _float(header, "CROTA2")
            if crota:
                theta = math.radians(crota)
                pc = np.array(
                    [[math.cos(theta), -math.sin(theta)],
                     [math.sin(theta), math.cos(theta)]], np.float64)
        scale = np.diag([cdelt1 * sx, cdelt2 * sy])
        return scale @ pc

    # ---------------------------------------------------------- conversions
    def pixel_to_sky(self, x: float, y: float) -> tuple[float, float]:
        """0-based pixel centre -> ``(ra_deg, dec_deg)``."""
        dx = (float(x) + 1.0) - self.crpix[0]
        dy = (float(y) + 1.0) - self.crpix[1]
        xi = self.cd[0, 0] * dx + self.cd[0, 1] * dy
        eta = self.cd[1, 0] * dx + self.cd[1, 1] * dy
        return _tan_pixel_to_world(xi, eta, self.crval)

    def sky_to_pixel(self, ra: float, dec: float) -> tuple[float, float]:
        """``(ra_deg, dec_deg)`` -> 0-based pixel centre."""
        xi, eta = _tan_world_to_pixel(ra, dec, self.crval)
        if not (math.isfinite(xi) and math.isfinite(eta)):
            return float("nan"), float("nan")
        inv = np.linalg.inv(self.cd)
        dx = inv[0, 0] * xi + inv[0, 1] * eta
        dy = inv[1, 0] * xi + inv[1, 1] * eta
        return dx + self.crpix[0] - 1.0, dy + self.crpix[1] - 1.0

    def scaled(self, sx: float, sy: float | None = None) -> "Wcs":
        """Return the solution for a resized copy of the image.

        ``sx``/``sy`` are new/old pixel counts.  The resize kernel maps
        ``x' = sx * (x + 0.5) - 0.5``, so the reference pixel becomes
        ``sx * crpix + 0.5 * (1 - sx)`` and the CD matrix shrinks by the
        inverse factor.
        """
        if sy is None:
            sy = sx
        if sx <= 0 or sy <= 0:
            raise WcsError("Image scale must be positive.")
        cd = self.cd.copy()
        cd[:, 0] /= sx
        cd[:, 1] /= sy
        return Wcs(
            crpix=(self.crpix[0] * sx + 0.5 * (1.0 - sx),
                   self.crpix[1] * sy + 0.5 * (1.0 - sy)),
            crval=self.crval,
            cd=cd,
            ctype=self.ctype,
        )

    def approx_scale(self) -> float:
        """Approximate pixel scale in degrees per pixel."""
        return float(np.sqrt(abs(np.linalg.det(self.cd))))

    def to_header(self) -> dict:
        """FITS cards describing this solution, ready for ``write_fits``.

        Only the geometric keys are emitted: the CD matrix is always written
        (rather than CDELT/PC) because it is what was parsed, so a round trip
        through ``from_header`` returns the same solution.
        """
        cd = np.asarray(self.cd, np.float64)
        return {
            "CTYPE1": self.ctype[0],
            "CTYPE2": self.ctype[1],
            "CUNIT1": "deg",
            "CUNIT2": "deg",
            "CRPIX1": float(self.crpix[0]),
            "CRPIX2": float(self.crpix[1]),
            "CRVAL1": float(self.crval[0]),
            "CRVAL2": float(self.crval[1]),
            "CD1_1": float(cd[0, 0]),
            "CD1_2": float(cd[0, 1]),
            "CD2_1": float(cd[1, 0]),
            "CD2_2": float(cd[1, 1]),
            "RADESYS": "ICRS",
        }


# ---------------------------------------------------------------------------
# Pairwise pixel transform
# ---------------------------------------------------------------------------
def _dlt(P: np.ndarray, Q: np.ndarray) -> np.ndarray | None:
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
    return H / H[2, 2]


def homography(src: Wcs, dst: Wcs, shape: tuple[int, int],
               grid: int = 7) -> np.ndarray | None:
    """Return the 3x3 transform mapping ``src`` pixels onto ``dst`` pixels.

    ``shape`` is the source frame's ``(height, width)``.  A grid of points is
    projected through both solutions and fitted with a direct linear
    transform.  The fit is exact for TAN; for a slightly non-TAN solution it
    is a good seed that the star matcher will refine.
    """
    h, w = int(shape[0]), int(shape[1])
    if h < 2 or w < 2:
        return None
    xs = np.linspace(0.0, float(w - 1), grid)
    ys = np.linspace(0.0, float(h - 1), grid)
    P: list[tuple[float, float]] = []
    Q: list[tuple[float, float]] = []
    for y in ys:
        for x in xs:
            try:
                ra, dec = src.pixel_to_sky(float(x), float(y))
                if not (math.isfinite(ra) and math.isfinite(dec)):
                    continue
                u, v = dst.sky_to_pixel(ra, dec)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                # A malformed direct Wcs (inf CRVAL, singular CD, ...) must
                # behave like "no usable solution", never like a crash.
                continue
            if not (math.isfinite(u) and math.isfinite(v)):
                continue
            P.append((float(x), float(y)))
            Q.append((float(u), float(v)))
    if len(P) < 4:
        return None
    H = _dlt(np.asarray(P), np.asarray(Q))
    if H is None or not np.all(np.isfinite(H)):
        return None
    det = float(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0])
    if not (0.05 < abs(det) < 20.0):
        return None
    px = np.asarray([p[0] for p in P])
    py = np.asarray([p[1] for p in P])
    den = H[2, 0] * px + H[2, 1] * py + H[2, 2]
    safe = np.where(np.abs(den) > 1e-12, den, 1.0)
    mapped = np.column_stack([
        (H[0, 0] * px + H[0, 1] * py + H[0, 2]) / safe,
        (H[1, 0] * px + H[1, 1] * py + H[1, 2]) / safe,
    ])
    err = float(np.median(np.linalg.norm(
        mapped - np.asarray(Q), axis=1)))
    if not np.isfinite(err) or err > 0.02 * math.hypot(w, h):
        return None
    return H
