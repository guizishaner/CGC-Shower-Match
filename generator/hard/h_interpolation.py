"""Interpolate finite inelastic four-point integrals on the mapped H grid."""

import math

import numpy as np

from .single_interpolation import stencil
from .table_geometry import H_INELASTIC_FIELD


H_QUINTIC_INTERPOLATION = "mapped_local_quintic_v1"


def map_coordinates(axes):
    p1, p2, phi, xh = axes
    return np.log(p1), np.log(p2), 2 * np.sin(0.5 * np.asarray(phi)) ** 2, np.log(xh)


def packed_stencils(axis, coordinates, degree):
    rows = [stencil(axis, coordinate, degree) for coordinate in coordinates]
    width = max(map(len, rows))
    indices = np.zeros((len(rows), width), dtype=np.intp)
    weights = np.zeros((len(rows), width))
    for j, row in enumerate(rows):
        indices[j, :len(row)], weights[j, :len(row)] = zip(*row)
    return indices, weights


class InelasticInterpolation:
    """Use bounded local Lagrange stencils with a sign-aware interpolation amplitude."""

    def __init__(self, axes, nodes):
        mapped = map_coordinates(axes)
        self.use_mapping = tuple(np.all(np.diff(axis) > 0) for axis in mapped)
        self.mapped_axes = tuple(axis if regular else raw
                                 for axis, raw, regular in zip(mapped, axes, self.use_mapping))
        self.values = nodes[H_INELASTIC_FIELD]
        self.errors = nodes["W4_error"]

    def map(self, coordinates):
        return tuple(value if regular else raw
                     for value, raw, regular in zip(map_coordinates(coordinates), coordinates,
                                                     self.use_mapping))

    def evaluate(self, coordinates, degree=5, *, with_error=True):
        mapped = self.map(coordinates)
        stencils = [packed_stencils(axis, (coordinate,), degree)
                    for axis, coordinate in zip(self.mapped_axes, mapped)]
        value, error = self.contract(stencils, with_error=with_error)
        return float(value[0]), float(error[0]) if with_error else 0.0

    def contract(self, stencils, *, with_error):
        count = len(stencils[0][0])
        shape = (count, *(indices.shape[1] for indices, _ in stencils))
        index = []
        weights = np.ones(shape)
        for dimension, (indices, weights_axis) in enumerate(stencils):
            view = [count, 1, 1, 1, 1]
            view[dimension + 1] = indices.shape[1]
            index.append(indices.reshape(view))
            weights *= weights_axis.reshape(view)
        weights = weights.reshape(count, -1)
        index = tuple(index)
        values = self.values[index].reshape(count, -1)
        active = weights != 0
        if np.any(active & ~np.isfinite(values)):
            raise ArithmeticError("Nonfinite finite-inelastic H node")
        values = np.where(active, values, 0.0)
        same_positive = ((values > 0) | ~active).all(axis=1)
        same_negative = ((values < 0) | ~active).all(axis=1)
        same_sign = same_positive | same_negative
        amplitude = np.where(active[same_sign], abs(values[same_sign]), 1.0)
        result = np.sum(weights * values, axis=1)
        with np.errstate(over="ignore"):
            result[same_sign] = np.where(same_positive[same_sign], 1.0, -1.0) * np.exp(
                np.sum(weights[same_sign] * np.log(amplitude), axis=1)
            )
        if not np.isfinite(result).all():
            raise ArithmeticError("Nonfinite finite-inelastic H interpolation")
        if not with_error:
            return result, None

        errors = self.errors[index].reshape(count, -1)
        if np.any(active & (~np.isfinite(errors) | (errors < 0))):
            raise ArithmeticError("Invalid finite-inelastic H node error")
        absolute_weights = abs(weights) * np.where(active, errors, 0.0)
        uncertainty = np.sum(absolute_weights, axis=1)
        uncertainty[same_sign] = abs(result[same_sign]) * np.sum(
            absolute_weights[same_sign] / amplitude, axis=1
        )
        if not np.isfinite(uncertainty).all():
            raise ArithmeticError("Nonfinite propagated H node error")
        return result, uncertainty

    def cell_centers(self, axes):
        """Interpolate all midpoint values in bounded batches with shared axis stencils."""
        mapped = self.map(axes)
        stencils = [packed_stencils(axis, coordinates, 5)
                    for axis, coordinates in zip(self.mapped_axes, mapped)]
        shape = tuple(map(len, axes))
        output = np.empty(math.prod(shape))
        for start in range(0, len(output), 256):
            batch = slice(start, start + 256)
            rows = np.unravel_index(np.arange(start, min(batch.stop, len(output))), shape)
            window = [(indices[row], weights[row]) for (indices, weights), row in zip(stencils, rows)]
            output[batch], _ = self.contract(window, with_error=False)
        return output.reshape(shape)
