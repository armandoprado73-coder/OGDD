"""Clinical AD2 MCD components of an anatomical RC-to-MIC displacement.

Internal geometry keeps +X patient right, +Y anterior, +Z superior.
Clinical results use MCD X sagittal (+anterior) and Z vertical (+inferior)
per condyle. Y is the signed bilateral transverse mean, presented once as
a magnitude and patient-side direction. This does not relocate the virtual
hinge axis or reproduce the MCD's central transverse table.
"""

from __future__ import annotations

import numpy as np


MCD_AXES_DESCRIPTION = (
    "Ejes MCD (AD2): +X anterior, +Z inferior; "
    "Y transversal: promedio bilateral, magnitud y dirección."
)


def anatomical_to_mcd(vector) -> np.ndarray:
    """Convert one anatomical displacement without changing its magnitude.

    Input must already be a vector in the anatomical frame, not a point
    in scanner/world coordinates. Conversion returns a new array and
    must be applied exactly once at the clinical presentation boundary.
    The returned Y remains signed (+patient right) for calculation; clinical
    output aggregates both sides with bilateral_transverse_mcd instead of
    presenting two independent Y measurements.
    """

    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError("Displacement must be a finite three-component vector.")
    result = vector[[1, 0, 2]].copy()
    result[2] *= -1
    result[result == 0] = 0.0
    return result


def bilateral_transverse_mcd(right_vector, left_vector) -> tuple[float, str]:
    """Return the transverse mean as magnitude in mm and patient direction.

    Both inputs are anatomical RC-to-MIC displacement vectors in the same
    frame. Average their signed transverse components BEFORE taking the
    absolute value so opposite displacements can cancel. Direction is
    ``right``, ``left``, or ``none`` for an exactly zero mean.
    """

    right = anatomical_to_mcd(right_vector)
    left = anatomical_to_mcd(left_vector)
    signed_mean = float(right[1] / 2 + left[1] / 2)
    if signed_mean > 0:
        direction = "right"
    elif signed_mean < 0:
        direction = "left"
    else:
        direction = "none"
    return abs(signed_mean), direction


def format_transverse_mcd(right_vector, left_vector) -> str:
    """Format the shared transverse result consistently in clinical views."""

    magnitude, direction = bilateral_transverse_mcd(right_vector, left_vector)
    labels = {
        "right": "derecha",
        "left": "izquierda",
        "none": "sin desplazamiento",
    }
    value = f"{magnitude:.4f}"
    if magnitude and value == "0.0000":
        value = "<0.0001"
    return f"Y {value} mm | {labels[direction]}"
