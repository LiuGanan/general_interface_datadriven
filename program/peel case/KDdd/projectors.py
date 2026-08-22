from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, ClassVar

import numpy as np
from scipy.spatial import cKDTree

from .config import RunConfig


@dataclass(slots=True)
class PhysicsParams:
    cohesive_kt: float
    cohesive_kn: float
    cohesive_kp: float
    membrane_ref_stiffness: float
    membrane_nu: float
    membrane_mu: float
    membrane_lambda: float


@dataclass(slots=True)
class BulkProjectionOutput:
    query_strong: np.ndarray
    query_weak: np.ndarray
    star_strong: np.ndarray
    star_weak: np.ndarray

    @staticmethod
    def split_fp(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if batch.size == 0:
            return np.zeros((0, 4), dtype=np.float64), np.zeros((0, 4), dtype=np.float64)
        return batch[..., :4], batch[..., 4:8]


@dataclass(slots=True)
class MetricKDTree:
    tree: cKDTree
    states: np.ndarray
    transform: np.ndarray
    cache_transformed: np.ndarray | None = None
    cache_states: np.ndarray | None = None
    cache_idx: np.ndarray | None = None
    cache_k: int = -1
    cache_weight_eps: float = 0.0
    cache_query_eps: float = 0.0

    # Below this many query points, falling back to single-thread is faster
    # than scipy's OpenMP-based parallel split for cKDTree.query. The break-even
    # measured on this project sits roughly at 3k-5k queries; pick the lower
    # end so we still single-thread the hot interface queries (~240 points).
    _PARALLEL_THRESHOLD: ClassVar[int] = 3000

    @classmethod
    def build(
        cls,
        query_features: np.ndarray,
        states: np.ndarray,
        metric: np.ndarray,
        leafsize: int,
    ) -> "MetricKDTree":
        features = np.ascontiguousarray(np.asarray(query_features, dtype=np.float64))
        values = np.ascontiguousarray(np.asarray(states, dtype=np.float64))
        transform = np.linalg.cholesky(np.asarray(metric, dtype=np.float64))
        transformed = np.ascontiguousarray(features @ transform)
        tree = cKDTree(transformed, leafsize=int(leafsize))
        return cls(tree=tree, states=values, transform=transform)

    def _effective_workers(self, n_query: int, workers: int | None) -> int | None:
        if workers is None:
            return None
        if int(n_query) < self._PARALLEL_THRESHOLD:
            return 1
        return int(workers)

    def query(
        self,
        query_features: np.ndarray,
        workers: int | None = None,
        query_eps: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if np.size(query_features) == 0:
            n_state = self.states.shape[1] if self.states.ndim == 2 else 0
            return (
                np.zeros((0, n_state), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
            )
        query = np.ascontiguousarray(np.asarray(query_features, dtype=np.float64))
        transformed = np.ascontiguousarray(query @ self.transform)
        eff_workers = self._effective_workers(transformed.shape[0], workers)
        dist, idx = self.tree.query(transformed, k=1, eps=float(query_eps), workers=eff_workers)
        return self.states[np.asarray(idx, dtype=np.int64)], np.asarray(idx, dtype=np.int64), np.asarray(dist, dtype=np.float64)

    def query_weighted(
        self,
        query_features: np.ndarray,
        k: int,
        eps: float = 1.0e-12,
        workers: int | None = None,
        query_eps: float = 0.0,
    ) -> np.ndarray:
        states, _ = self.query_weighted_with_idx(query_features, k, eps=eps, workers=workers, query_eps=query_eps)
        return states

    def _query_transformed_weighted(
        self,
        transformed: np.ndarray,
        k_eff: int,
        eps: float,
        workers: int | None,
        query_eps: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        eff_workers = self._effective_workers(transformed.shape[0], workers)
        if k_eff == 1:
            dist, idx = self.tree.query(transformed, k=1, eps=float(query_eps), workers=eff_workers)
            idx = np.asarray(idx, dtype=np.int64)
            return self.states[idx], idx

        dist, idx = self.tree.query(transformed, k=k_eff, eps=float(query_eps), workers=eff_workers)
        dist = np.asarray(dist, dtype=np.float64)
        idx = np.asarray(idx, dtype=np.int64)
        if dist.ndim == 1:
            return self.states[idx], idx

        exact = dist <= eps
        weights = 1.0 / np.maximum(dist, eps) ** 2
        if np.any(exact):
            weights[exact] = 1.0
            weights[~exact & exact.any(axis=1)[:, None]] = 0.0
        weights /= np.maximum(np.sum(weights, axis=1, keepdims=True), eps)
        return np.einsum("nk,nks->ns", weights, self.states[idx]), idx[:, 0]

    def query_weighted_neighbors_with_idx(
        self,
        query_features: np.ndarray,
        k: int,
        eps: float = 1.0e-12,
        workers: int | None = None,
        query_eps: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return weighted states plus the neighbor states and weights used.

        This is intentionally uncached because it is used only where the caller
        needs the full local neighborhood, not just the averaged state.
        """
        if np.size(query_features) == 0:
            n_state = self.states.shape[1] if self.states.ndim == 2 else 0
            return (
                np.zeros((0, n_state), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros((0, 0, n_state), dtype=np.float64),
                np.zeros((0, 0), dtype=np.float64),
            )
        query = np.ascontiguousarray(np.asarray(query_features, dtype=np.float64))
        k_eff = max(1, min(int(k), int(self.states.shape[0])))
        transformed = np.ascontiguousarray(query @ self.transform)
        eff_workers = self._effective_workers(transformed.shape[0], workers)

        if k_eff == 1:
            dist, idx = self.tree.query(transformed, k=1, eps=float(query_eps), workers=eff_workers)
            idx = np.asarray(idx, dtype=np.int64)
            states = self.states[idx]
            neighbors = states[:, None, :]
            weights = np.ones((states.shape[0], 1), dtype=np.float64)
            return states, idx, neighbors, weights

        dist, idx = self.tree.query(transformed, k=k_eff, eps=float(query_eps), workers=eff_workers)
        dist = np.asarray(dist, dtype=np.float64)
        idx = np.asarray(idx, dtype=np.int64)
        if dist.ndim == 1:
            states = self.states[idx]
            neighbors = states[:, None, :]
            weights = np.ones((states.shape[0], 1), dtype=np.float64)
            return states, idx, neighbors, weights

        neighbors = self.states[idx]
        exact = dist <= eps
        weights = 1.0 / np.maximum(dist, eps) ** 2
        if np.any(exact):
            weights[exact] = 1.0
            weights[~exact & exact.any(axis=1)[:, None]] = 0.0
        weights /= np.maximum(np.sum(weights, axis=1, keepdims=True), eps)
        states = np.einsum("nk,nks->ns", weights, neighbors)
        return states, idx[:, 0], neighbors, weights

    def query_weighted_neighbors_with_idx_dist(
        self,
        query_features: np.ndarray,
        k: int,
        eps: float = 1.0e-12,
        workers: int | None = None,
        query_eps: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return weighted states, primary index, neighbors, weights, and KDTree distances."""
        if np.size(query_features) == 0:
            n_state = self.states.shape[1] if self.states.ndim == 2 else 0
            return (
                np.zeros((0, n_state), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros((0, 0, n_state), dtype=np.float64),
                np.zeros((0, 0), dtype=np.float64),
                np.zeros((0, 0), dtype=np.float64),
            )
        query = np.ascontiguousarray(np.asarray(query_features, dtype=np.float64))
        k_eff = max(1, min(int(k), int(self.states.shape[0])))
        transformed = np.ascontiguousarray(query @ self.transform)
        eff_workers = self._effective_workers(transformed.shape[0], workers)

        if k_eff == 1:
            dist, idx = self.tree.query(transformed, k=1, eps=float(query_eps), workers=eff_workers)
            idx = np.asarray(idx, dtype=np.int64)
            states = self.states[idx]
            neighbors = states[:, None, :]
            weights = np.ones((states.shape[0], 1), dtype=np.float64)
            return states, idx, neighbors, weights, np.asarray(dist, dtype=np.float64)[:, None]

        dist, idx = self.tree.query(transformed, k=k_eff, eps=float(query_eps), workers=eff_workers)
        dist = np.asarray(dist, dtype=np.float64)
        idx = np.asarray(idx, dtype=np.int64)
        if dist.ndim == 1:
            states = self.states[idx]
            neighbors = states[:, None, :]
            weights = np.ones((states.shape[0], 1), dtype=np.float64)
            return states, idx, neighbors, weights, dist[:, None]

        neighbors = self.states[idx]
        exact = dist <= eps
        weights = 1.0 / np.maximum(dist, eps) ** 2
        if np.any(exact):
            weights[exact] = 1.0
            weights[~exact & exact.any(axis=1)[:, None]] = 0.0
        weights /= np.maximum(np.sum(weights, axis=1, keepdims=True), eps)
        states = np.einsum("nk,nks->ns", weights, neighbors)
        return states, idx[:, 0], neighbors, weights, dist

    def query_dynamic_metric_neighbors_with_idx_dist(
        self,
        query_features: np.ndarray,
        k: int,
        reference_metric_weight: float | np.ndarray,
        *,
        kinematic_dimensions: int,
        force_dimensions: int,
        eps: float = 1.0e-12,
        workers: int | None = None,
        query_eps: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return exact neighbors for a query-dependent dual phase-space metric.

        The tree stores the unit reference metric.  For each query, ``w``
        multiplies the first (kinematic) block of the squared distance and
        ``1/w`` multiplies the following force block; any trailing history
        features retain unit weight.

        A unit-metric seed supplies a feasible dynamic-distance upper bound.
        Since

        ``d_unit**2 <= max(w, 1/w) * d_dynamic**2``,

        every point that can improve that bound lies inside a rigorously
        bounded ball in the existing unit-metric tree.  Exact dynamic
        re-ranking inside that ball therefore returns the true weighted
        ``k`` nearest neighbors without building one tree per damage value.
        """
        if np.size(query_features) == 0:
            n_state = self.states.shape[1] if self.states.ndim == 2 else 0
            return (
                np.zeros((0, n_state), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros((0, 0, n_state), dtype=np.float64),
                np.zeros((0, 0), dtype=np.float64),
                np.zeros((0, 0), dtype=np.float64),
            )

        query = np.ascontiguousarray(np.asarray(query_features, dtype=np.float64))
        n_query, n_feature = query.shape
        n_kinematic = int(kinematic_dimensions)
        n_force = int(force_dimensions)
        force_start = n_kinematic
        force_end = force_start + n_force
        if n_kinematic < 1 or n_force < 1 or force_end > n_feature:
            raise ValueError(
                "Dynamic metric blocks must be positive and fit the query features; "
                f"got kinematic={n_kinematic}, force={n_force}, features={n_feature}."
            )

        raw_weight = np.asarray(reference_metric_weight, dtype=np.float64)
        if raw_weight.size == 1:
            metric_weight = np.full(
                n_query,
                float(raw_weight.reshape(-1)[0]),
                dtype=np.float64,
            )
        else:
            metric_weight = np.ascontiguousarray(raw_weight.reshape(-1))
            if metric_weight.size != n_query:
                raise ValueError(
                    "reference_metric_weight must be scalar or have one value per query; "
                    f"expected {n_query}, got shape={raw_weight.shape}."
                )
        if not np.all(np.isfinite(metric_weight)) or np.any(metric_weight <= 0.0):
            raise ValueError(
                "reference_metric_weight values must be finite and strictly positive."
            )

        if np.all(metric_weight == 1.0):
            return self.query_weighted_neighbors_with_idx_dist(
                query,
                k,
                eps=eps,
                workers=workers,
                query_eps=query_eps,
            )

        k_eff = max(1, min(int(k), int(self.states.shape[0])))
        transformed = np.ascontiguousarray(query @ self.transform)
        eff_workers = self._effective_workers(n_query, workers)
        _, seed_idx = self.tree.query(
            transformed,
            k=k_eff,
            eps=float(query_eps),
            workers=eff_workers,
        )
        seed_idx = np.asarray(seed_idx, dtype=np.int64)
        if seed_idx.ndim == 1:
            seed_idx = seed_idx[:, None]

        seed_difference = self.tree.data[seed_idx] - transformed[:, None, :]
        seed_distance_sq = (
            metric_weight[:, None]
            * np.sum(seed_difference[..., :force_start] ** 2, axis=2)
            + np.sum(seed_difference[..., force_start:force_end] ** 2, axis=2)
            / metric_weight[:, None]
        )
        if force_end < n_feature:
            seed_distance_sq += np.sum(
                seed_difference[..., force_end:] ** 2,
                axis=2,
            )
        dynamic_upper_sq = np.max(seed_distance_sq, axis=1)
        unit_bound_factor = np.maximum(metric_weight, 1.0 / metric_weight)
        search_radius = np.sqrt(
            np.maximum(dynamic_upper_sq * unit_bound_factor, 0.0)
        )
        search_radius = np.nextafter(search_radius, np.inf)
        candidate_lists = self.tree.query_ball_point(
            transformed,
            r=search_radius,
            eps=0.0,
            workers=eff_workers,
        )

        primary_idx = np.empty(n_query, dtype=np.int64)
        neighbor_idx = np.empty((n_query, k_eff), dtype=np.int64)
        dynamic_distance = np.empty((n_query, k_eff), dtype=np.float64)
        for row in range(n_query):
            candidates = np.asarray(candidate_lists[row], dtype=np.int64)
            candidates = np.unique(
                np.concatenate([candidates, seed_idx[row]])
            )
            difference = self.tree.data[candidates] - transformed[row]
            distance_sq = (
                metric_weight[row]
                * np.sum(difference[:, :force_start] ** 2, axis=1)
                + np.sum(difference[:, force_start:force_end] ** 2, axis=1)
                / metric_weight[row]
            )
            if force_end < n_feature:
                distance_sq += np.sum(
                    difference[:, force_end:] ** 2,
                    axis=1,
                )
            order = np.lexsort((candidates, distance_sq))[:k_eff]
            selected = candidates[order]
            neighbor_idx[row] = selected
            primary_idx[row] = selected[0]
            dynamic_distance[row] = np.sqrt(
                np.maximum(distance_sq[order], 0.0)
            )

        neighbors = self.states[neighbor_idx]
        exact = dynamic_distance <= float(eps)
        weights = 1.0 / np.maximum(dynamic_distance, float(eps)) ** 2
        if np.any(exact):
            weights[exact] = 1.0
            weights[~exact & exact.any(axis=1)[:, None]] = 0.0
        weights /= np.maximum(
            np.sum(weights, axis=1, keepdims=True),
            float(eps),
        )
        states = np.einsum("nk,nks->ns", weights, neighbors)
        return states, primary_idx, neighbors, weights, dynamic_distance

    def query_weighted_with_idx(
        self,
        query_features: np.ndarray,
        k: int,
        eps: float = 1.0e-12,
        workers: int | None = None,
        query_eps: float = 0.0,
        cache_tol: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Same as query_weighted but also returns the nearest-neighbor index.

        For k=1: returns (states, idx) directly.
        For k>1: idx is the index of the lowest-distance neighbor (the "primary").
        """
        if np.size(query_features) == 0:
            n_state = self.states.shape[1] if self.states.ndim == 2 else 0
            return np.zeros((0, n_state), dtype=np.float64), np.zeros(0, dtype=np.int64)
        query = np.ascontiguousarray(np.asarray(query_features, dtype=np.float64))
        k_eff = max(1, min(int(k), int(self.states.shape[0])))
        transformed = np.ascontiguousarray(query @ self.transform)

        tol = float(cache_tol)
        cache_compatible = (
            tol > 0.0
            and self.cache_transformed is not None
            and self.cache_states is not None
            and self.cache_idx is not None
            and self.cache_k == k_eff
            and np.isclose(self.cache_weight_eps, float(eps), rtol=0.0, atol=0.0)
            and np.isclose(self.cache_query_eps, float(query_eps), rtol=0.0, atol=0.0)
            and self.cache_transformed.shape == transformed.shape
        )
        if not cache_compatible:
            states, idx = self._query_transformed_weighted(transformed, k_eff, eps, workers, query_eps)
            if tol > 0.0:
                self.cache_transformed = transformed.copy()
                self.cache_states = np.asarray(states, dtype=np.float64).copy()
                self.cache_idx = np.asarray(idx, dtype=np.int64).copy()
                self.cache_k = k_eff
                self.cache_weight_eps = float(eps)
                self.cache_query_eps = float(query_eps)
            return states, idx

        delta = np.linalg.norm(transformed - self.cache_transformed, axis=1)
        reuse = delta <= tol
        if np.all(reuse):
            return self.cache_states.copy(), self.cache_idx.copy()

        states_out = self.cache_states.copy()
        idx_out = self.cache_idx.copy()
        changed = ~reuse
        states_new, idx_new = self._query_transformed_weighted(transformed[changed], k_eff, eps, workers, query_eps)
        states_out[changed] = states_new
        idx_out[changed] = idx_new

        self.cache_transformed = transformed.copy()
        self.cache_states = states_out.copy()
        self.cache_idx = idx_out.copy()
        return states_out, idx_out


def _bulk_lame(E_mod: float, nu: float) -> tuple[float, float]:
    mu = E_mod / (2.0 * (1.0 + nu))
    lam = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lam


def _bulk_metric_matrix_from(
    nu: float,
    safe_modulus: float,
    mode: str = "full_f",
    skew_factor: float = 1.0,
) -> np.ndarray:
    k_11 = (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    k_12 = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    k_33 = 1.0 / (2.0 * (1.0 + nu))
    k_s = np.zeros((4, 4), dtype=np.float64)
    k_s[0, 0] = k_11
    k_s[0, 3] = k_12
    k_s[3, 0] = k_12
    k_s[3, 3] = k_11
    metric_mode = str(mode).strip().lower()
    if metric_mode in {"symmetric_strain", "symmetric", "objective_small_strain"}:
        regularization = max(float(skew_factor), 1.0e-8)
        k_s[1, 1] = k_33 * (1.0 + regularization)
        k_s[1, 2] = k_33 * (1.0 - regularization)
        k_s[2, 1] = k_33 * (1.0 - regularization)
        k_s[2, 2] = k_33 * (1.0 + regularization)
    else:
        k_s[1, 1] = k_33
        k_s[2, 2] = k_33
    return k_s * safe_modulus


def _bulk_metric_matrix(cfg: RunConfig) -> np.ndarray:
    return _bulk_metric_matrix_from(
        float(cfg.nu),
        float(cfg.Safe_Modulus_bulk),
        str(getattr(cfg, "bulk_metric_mode", "full_f")),
        float(getattr(cfg, "bulk_metric_skew_factor", 1.0)),
    )


def _membrane_metric_matrix(cfg: RunConfig) -> np.ndarray:
    val = max(float(cfg.Safe_Modulus_memb), 1.0e-12)
    return np.diag([val, val, 1.0 / val, 1.0 / val]).astype(np.float64)


def _cohesive_metric_matrix(cfg: RunConfig) -> np.ndarray:
    kt_ref = max(float(cfg.Safe_Modulus_Coh_t), 1.0e-12)
    kn_ref = max(float(cfg.Safe_Modulus_Coh_n), 1.0e-12)
    return np.diag([kt_ref, kn_ref, 1.0 / kt_ref, 1.0 / kn_ref]).astype(np.float64)


def _reference_metric_weight_array(
    reference_metric_weight: float | np.ndarray | None,
    n_points: int,
) -> np.ndarray:
    """Return one finite, strictly positive reference-metric weight per sample."""
    n_points = int(n_points)
    if n_points < 0:
        raise ValueError(f"n_points must be non-negative, got {n_points}.")
    if reference_metric_weight is None:
        return np.ones(n_points, dtype=np.float64)

    raw = np.asarray(reference_metric_weight, dtype=np.float64)
    if raw.size == 1:
        value = float(raw.reshape(-1)[0])
        weights = np.full(n_points, value, dtype=np.float64)
    else:
        weights = np.ascontiguousarray(raw.reshape(-1), dtype=np.float64)
        if weights.size != n_points:
            raise ValueError(
                "reference_metric_weight must be scalar or have one value per sample; "
                f"expected {n_points}, got shape={raw.shape}."
            )
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("reference_metric_weight values must be finite and strictly positive.")
    return weights


def _material_graph_distance(
    kinematic: np.ndarray,
    force: np.ndarray,
    query_kinematic: np.ndarray,
    query_force: np.ndarray,
    metric: np.ndarray,
    metric_inv: np.ndarray,
    reference_metric_weight: float | np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate the weighted material-graph distance sample by sample.

    A weight ``w`` multiplies the kinematic/opening contribution, while the
    force/traction contribution is divided by ``w``.  ``None`` is equivalent
    to unit weights and preserves the original metric.
    """
    diff_kinematic = kinematic - query_kinematic
    diff_force = force - query_force
    weights = _reference_metric_weight_array(reference_metric_weight, diff_kinematic.shape[0])
    kinematic_distance = np.einsum("bi,ij,bj->b", diff_kinematic, metric, diff_kinematic)
    force_distance = np.einsum("bi,ij,bj->b", diff_force, metric_inv, diff_force)
    return 0.5 * (
        weights * kinematic_distance
        + force_distance / weights
    )


def _finite_difference_response_jacobian(
    kinematic: np.ndarray,
    response: Callable[[np.ndarray], np.ndarray],
    relative_step: float,
) -> np.ndarray:
    n_points, n_kinematic = kinematic.shape
    base_force = response(kinematic)
    jacobian = np.zeros((n_points, base_force.shape[1], n_kinematic), dtype=np.float64)
    for component in range(n_kinematic):
        step = relative_step * np.maximum(1.0, np.abs(kinematic[:, component]))
        plus = kinematic.copy()
        minus = kinematic.copy()
        plus[:, component] += step
        minus[:, component] -= step
        jacobian[:, :, component] = (response(plus) - response(minus)) / (2.0 * step[:, None])
    return jacobian


def _project_analytic_material_graph(
    query_kinematic: np.ndarray,
    query_force: np.ndarray,
    metric: np.ndarray,
    response: Callable[[np.ndarray], np.ndarray],
    *,
    max_iter: int,
    tolerance: float,
    fd_eps: float,
    line_search_steps: int,
    reference_metric_weight: float | np.ndarray | None = None,
    validity: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project phase-space queries onto an analytic material graph.

    The local minimization uses both halves of the query state.  A constitutive
    evaluation at the queried kinematics alone is not a Data-Driven projection
    because it discards the force-side trial state.
    """
    query_kinematic = np.ascontiguousarray(np.asarray(query_kinematic, dtype=np.float64))
    query_force = np.ascontiguousarray(np.asarray(query_force, dtype=np.float64))
    reference_weights = _reference_metric_weight_array(
        reference_metric_weight,
        query_kinematic.shape[0],
    )
    if query_kinematic.shape[0] == 0:
        return query_kinematic.copy(), query_force.copy()

    metric = np.asarray(metric, dtype=np.float64)
    metric_inv = np.linalg.inv(metric)
    inverse_reference_weights = 1.0 / reference_weights
    kinematic = query_kinematic.copy()
    max_iter = max(int(max_iter), 1)
    line_search_steps = max(int(line_search_steps), 1)
    tolerance = max(float(tolerance), 0.0)
    fd_eps = max(float(fd_eps), np.sqrt(np.finfo(np.float64).eps))

    for _ in range(max_iter):
        force = response(kinematic)
        jacobian = _finite_difference_response_jacobian(kinematic, response, fd_eps)
        diff_kinematic = kinematic - query_kinematic
        diff_force = force - query_force
        gradient = (
            reference_weights[:, None] * np.einsum("ij,bj->bi", metric, diff_kinematic)
            + inverse_reference_weights[:, None]
            * np.einsum("bki,kl,bl->bi", jacobian, metric_inv, diff_force)
        )
        hessian = (
            reference_weights[:, None, None]
            * np.broadcast_to(metric, (kinematic.shape[0],) + metric.shape)
        ).copy()
        hessian += inverse_reference_weights[:, None, None] * np.einsum(
            "bki,kl,blj->bij",
            jacobian,
            metric_inv,
            jacobian,
        )
        trace = np.trace(hessian, axis1=1, axis2=2)
        hessian += np.eye(metric.shape[0], dtype=np.float64)[None, :, :] * (
            1.0e-12 * np.maximum(trace, 1.0)
        )[:, None, None]
        step = np.linalg.solve(hessian, -gradient[..., None])[..., 0]
        directional_derivative = np.einsum("bi,bi->b", gradient, step)
        current_distance = _material_graph_distance(
            kinematic,
            force,
            query_kinematic,
            query_force,
            metric,
            metric_inv,
            reference_weights,
        )

        accepted = np.zeros(kinematic.shape[0], dtype=bool)
        alpha = np.ones(kinematic.shape[0], dtype=np.float64)
        accepted_step = np.zeros_like(step)
        for _ in range(line_search_steps):
            candidate = kinematic + alpha[:, None] * step
            candidate_valid = np.all(np.isfinite(candidate), axis=1)
            if validity is not None:
                candidate_valid &= np.asarray(validity(candidate), dtype=bool)
            candidate_force = response(candidate)
            candidate_distance = _material_graph_distance(
                candidate,
                candidate_force,
                query_kinematic,
                query_force,
                metric,
                metric_inv,
                reference_weights,
            )
            armijo = current_distance + 1.0e-4 * alpha * directional_derivative
            take = (~accepted) & candidate_valid & np.isfinite(candidate_distance) & (candidate_distance <= armijo)
            if np.any(take):
                accepted_step[take] = alpha[take, None] * step[take]
                kinematic[take] = candidate[take]
                accepted[take] = True
            if np.all(accepted):
                break
            alpha[~accepted] *= 0.5

        step_norm = np.linalg.norm(accepted_step, axis=1)
        scale = 1.0 + np.linalg.norm(kinematic, axis=1)
        if np.all(step_norm <= tolerance * scale):
            break

    return kinematic, response(kinematic)


def _project_affine_material_graph(
    query_kinematic: np.ndarray,
    query_force: np.ndarray,
    metric: np.ndarray,
    chart_centers: np.ndarray,
    chart_forces: np.ndarray,
    chart_tangents: np.ndarray,
    *,
    reference_metric_weight: float | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project phase-space queries onto frozen affine data charts.

    Each chart is defined only by stored material-data rows,

    ``force = force_center + tangent @ (kinematic - center)``.

    The weighted phase-space distance is minimized in closed form.  This keeps
    the force-side trial state in the projection and does not evaluate an
    analytic constitutive response during the solve.
    """

    query_kinematic = np.ascontiguousarray(
        np.asarray(query_kinematic, dtype=np.float64)
    )
    query_force = np.ascontiguousarray(
        np.asarray(query_force, dtype=np.float64)
    )
    centers = np.ascontiguousarray(
        np.asarray(chart_centers, dtype=np.float64)
    )
    center_forces = np.ascontiguousarray(
        np.asarray(chart_forces, dtype=np.float64)
    )
    tangents = np.ascontiguousarray(
        np.asarray(chart_tangents, dtype=np.float64)
    )
    if query_kinematic.ndim != 2 or query_force.ndim != 2:
        raise ValueError("Affine graph queries must be two-dimensional batches.")
    if query_kinematic.shape != centers.shape:
        raise ValueError(
            "chart_centers must match query_kinematic, got "
            f"{centers.shape} and {query_kinematic.shape}."
        )
    if query_force.shape != center_forces.shape:
        raise ValueError(
            "chart_forces must match query_force, got "
            f"{center_forces.shape} and {query_force.shape}."
        )
    expected_tangent_shape = (
        query_kinematic.shape[0],
        query_force.shape[1],
        query_kinematic.shape[1],
    )
    if tangents.shape != expected_tangent_shape:
        raise ValueError(
            "chart_tangents must have shape "
            f"{expected_tangent_shape}, got {tangents.shape}."
        )
    if query_kinematic.shape[0] == 0:
        return query_kinematic.copy(), query_force.copy()

    metric = np.asarray(metric, dtype=np.float64)
    if metric.shape != (
        query_kinematic.shape[1],
        query_kinematic.shape[1],
    ):
        raise ValueError(
            "metric shape must match the kinematic dimension, got "
            f"{metric.shape}."
        )
    metric_inv = np.linalg.inv(metric)
    weights = _reference_metric_weight_array(
        reference_metric_weight,
        query_kinematic.shape[0],
    )
    inverse_weights = 1.0 / weights
    intercept = center_forces - np.einsum(
        "nij,nj->ni",
        tangents,
        centers,
    )
    hessian = (
        weights[:, None, None]
        * np.broadcast_to(
            metric,
            (query_kinematic.shape[0],) + metric.shape,
        )
    ).copy()
    hessian += inverse_weights[:, None, None] * np.einsum(
        "nai,ab,nbj->nij",
        tangents,
        metric_inv,
        tangents,
    )
    rhs = weights[:, None] * np.einsum(
        "ij,nj->ni",
        metric,
        query_kinematic,
    )
    rhs += inverse_weights[:, None] * np.einsum(
        "nai,ab,nb->ni",
        tangents,
        metric_inv,
        query_force - intercept,
    )
    trace = np.trace(hessian, axis1=1, axis2=2)
    hessian += np.eye(metric.shape[0], dtype=np.float64)[None, :, :] * (
        1.0e-14 * np.maximum(trace, 1.0)
    )[:, None, None]
    projected_kinematic = np.linalg.solve(
        hessian,
        rhs[..., None],
    )[..., 0]
    projected_force = intercept + np.einsum(
        "nij,nj->ni",
        tangents,
        projected_kinematic,
    )
    return projected_kinematic, projected_force


def _cohesive_damage_metric_matrix(cfg: RunConfig) -> np.ndarray:
    base = _cohesive_metric_matrix(cfg)
    weights: list[float] = []
    damage_weight = float(getattr(cfg, "coh_projected_damage_metric_weight", 0.0) or 0.0)
    if np.isfinite(damage_weight) and damage_weight > 0.0:
        weights.append(damage_weight)
    drive_weight = float(getattr(cfg, "coh_projected_drive_metric_weight", 0.0) or 0.0)
    if np.isfinite(drive_weight) and drive_weight > 0.0:
        weights.append(drive_weight)
    history_delta_weight = _cohesive_history_delta_feature_weight(cfg)
    if history_delta_weight > 0.0:
        weights.extend(
            [
                history_delta_weight * max(float(cfg.Safe_Modulus_Coh_t), 1.0e-12),
                history_delta_weight * max(float(cfg.Safe_Modulus_Coh_n), 1.0e-12),
            ]
        )
    if not weights:
        return base
    metric = np.zeros((4 + len(weights), 4 + len(weights)), dtype=np.float64)
    metric[:4, :4] = base
    for i, weight in enumerate(weights, start=4):
        metric[i, i] = weight
    return metric


def _cohesive_damage_feature_weight(cfg: RunConfig) -> float:
    weight = float(getattr(cfg, "coh_projected_damage_metric_weight", 0.0) or 0.0)
    return weight if np.isfinite(weight) and weight > 0.0 else 0.0


def _cohesive_drive_feature_weight(cfg: RunConfig) -> float:
    weight = float(getattr(cfg, "coh_projected_drive_metric_weight", 0.0) or 0.0)
    return weight if np.isfinite(weight) and weight > 0.0 else 0.0


def _cohesive_history_delta_feature_weight(cfg: RunConfig) -> float:
    weight = float(getattr(cfg, "coh_projected_history_delta_metric_weight", 0.0) or 0.0)
    return weight if np.isfinite(weight) and weight > 0.0 else 0.0


def _local_chart_weights(
    distance: np.ndarray,
    *,
    power: float,
    exact_tolerance: float = 1.0e-12,
) -> np.ndarray:
    """Return normalized inverse-distance weights for local material charts."""

    dist = np.asarray(distance, dtype=np.float64)
    if dist.ndim == 1:
        dist = dist[:, None]
    exact = dist <= float(exact_tolerance)
    weights = 1.0 / np.maximum(dist, float(exact_tolerance)) ** float(power)
    if np.any(exact):
        exact_rows = np.any(exact, axis=1)
        weights[exact_rows] = exact[exact_rows].astype(np.float64)
    weights /= np.maximum(
        np.sum(weights, axis=1, keepdims=True),
        float(exact_tolerance),
    )
    return weights


def _blend_local_affine_charts(
    query: np.ndarray,
    centers: np.ndarray,
    chart_values: np.ndarray,
    chart_tangents: np.ndarray,
    distance: np.ndarray,
    transform: np.ndarray,
    *,
    power: float,
    active_dimensions: int,
    exact_tolerance: float = 1.0e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend local affine charts with the consistent weight derivative."""

    query_arr = np.asarray(query, dtype=np.float64)
    centers_arr = np.asarray(centers, dtype=np.float64)
    values_arr = np.asarray(chart_values, dtype=np.float64)
    tangents_arr = np.asarray(chart_tangents, dtype=np.float64)
    distance_arr = np.asarray(distance, dtype=np.float64)
    if distance_arr.ndim == 1:
        distance_arr = distance_arr[:, None]
    weights = _local_chart_weights(
        distance_arr,
        power=float(power),
        exact_tolerance=float(exact_tolerance),
    )
    blended_value = np.einsum("nk,nko->no", weights, values_arr)
    blended_tangent = np.einsum(
        "nk,nkoi->noi",
        weights,
        tangents_arr,
    )
    if weights.shape[1] == 1:
        return blended_value, blended_tangent

    transform_arr = np.asarray(transform, dtype=np.float64)
    transformed_difference = np.einsum(
        "nkj,ji->nki",
        query_arr[:, None, :] - centers_arr,
        transform_arr,
    )
    distance_squared = np.sum(
        transformed_difference * transformed_difference,
        axis=2,
    )
    raw_gradient = np.einsum(
        "nki,ji->nkj",
        transformed_difference,
        transform_arr,
    )
    log_weight_gradient = (
        -float(power)
        * raw_gradient
        / np.maximum(
            distance_squared,
            float(exact_tolerance) ** 2,
        )[:, :, None]
    )
    exact_rows = np.any(distance_arr <= float(exact_tolerance), axis=1)
    if np.any(exact_rows):
        log_weight_gradient[exact_rows] = 0.0
    active_gradient = log_weight_gradient[..., : int(active_dimensions)]
    mean_gradient = np.einsum(
        "nk,nki->ni",
        weights,
        active_gradient,
    )
    blended_tangent += np.einsum(
        "nk,nko,nki->noi",
        weights,
        values_arr,
        active_gradient - mean_gradient[:, None, :],
    )
    return blended_value, blended_tangent


def _frozen_secant_tables_from_history_rows(
    rows: np.ndarray,
    damage_grid: np.ndarray,
    *,
    no_growth_tolerance: float = 5.0e-7,
    opening_tolerance: float = 1.0e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identify frozen-damage secant stiffnesses from stored no-growth rows.

    The history table columns are
    ``old_index, old_D, delta_t, delta_n, traction_t, traction_n, new_D``.
    Only rows satisfying ``new_D ~= old_D`` are used, so the fitted response
    is an unloading/no-growth property already present in the file data.
    """

    values = np.asarray(rows, dtype=np.float64)
    grid = np.asarray(damage_grid, dtype=np.float64).reshape(-1)
    if values.ndim != 2 or values.shape[1] < 7:
        raise ValueError("cohesive history rows must have at least 7 columns.")
    if grid.size == 0:
        raise ValueError("damage_grid must not be empty.")
    old_index = np.rint(values[:, 0]).astype(np.int64)
    valid_index = (old_index >= 0) & (old_index < grid.size)
    no_growth = (
        valid_index
        & (np.abs(values[:, 6] - values[:, 1]) <= float(no_growth_tolerance))
    )

    def fit_slope(
        opening_column: int,
        traction_column: int,
        component_mask: np.ndarray,
        label: str,
    ) -> np.ndarray:
        mask = no_growth & np.asarray(component_mask, dtype=bool)
        index = old_index[mask]
        opening = values[mask, opening_column]
        traction = values[mask, traction_column]
        numerator = np.bincount(
            index,
            weights=opening * traction,
            minlength=grid.size,
        )
        denominator = np.bincount(
            index,
            weights=opening * opening,
            minlength=grid.size,
        )
        slope = np.full(grid.size, np.nan, dtype=np.float64)
        fitted = denominator > 0.0
        slope[fitted] = numerator[fitted] / denominator[fitted]
        finite = np.isfinite(slope)
        if not np.any(finite):
            raise ValueError(
                f"No stored no-growth rows identify cohesive {label} secants."
            )
        return np.interp(
            grid,
            grid[finite],
            slope[finite],
            left=float(slope[finite][0]),
            right=float(slope[finite][-1]),
        )

    dt = values[:, 2]
    dn = values[:, 3]
    kt = fit_slope(
        2,
        4,
        np.abs(dt) > float(opening_tolerance),
        "tangential",
    )
    kn = fit_slope(
        3,
        5,
        dn > float(opening_tolerance),
        "tensile-normal",
    )
    kp = fit_slope(
        3,
        5,
        dn < -float(opening_tolerance),
        "compressive-normal",
    )
    return grid.copy(), kt, kn, kp


def _bulk_pk_neo_hookean_batch(F: np.ndarray, mu: float, lam: float) -> np.ndarray:
    f11 = F[:, 0]
    f12 = F[:, 1]
    f21 = F[:, 2]
    f22 = F[:, 3]
    J = f11 * f22 - f12 * f21
    finv_t = np.column_stack([f22, -f21, -f12, f11]) / J[:, None]
    return mu * (F - finv_t) + lam * np.log(J)[:, None] * finv_t


def _cauchy_to_pk1_batch(F: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    f_mat = np.asarray(F, dtype=np.float64).reshape(-1, 2, 2)
    sigma_mat = np.asarray(sigma, dtype=np.float64).reshape(-1, 2, 2)
    jacobian = np.linalg.det(f_mat)
    if np.any(jacobian <= 0.0):
        raise ValueError("Cauchy-to-PK1 conversion requires det(F) > 0.")
    p_mat = jacobian[:, None, None] * np.matmul(
        sigma_mat,
        np.transpose(np.linalg.inv(f_mat), (0, 2, 1)),
    )
    return p_mat.reshape(-1, 4)


def _bulk_pk_neo_hookean_abaqus_batch(F: np.ndarray, E_mod: float, nu: float) -> np.ndarray:
    f11 = F[:, 0]
    f12 = F[:, 1]
    f21 = F[:, 2]
    f22 = F[:, 3]
    J = np.maximum(f11 * f22 - f12 * f21, 1.0e-10)

    mu = E_mod / (2.0 * (1.0 + nu))
    bulk_k = E_mod / (3.0 * (1.0 - 2.0 * nu))
    c10 = mu / 2.0
    d1 = 2.0 / bulk_k

    b11 = f11 * f11 + f12 * f12
    b22 = f21 * f21 + f22 * f22
    b12 = f11 * f21 + f12 * f22
    scale = J ** (-2.0 / 3.0)
    bbar11 = scale * b11
    bbar22 = scale * b22
    bbar12 = scale * b12
    bbar33 = scale
    tr_bbar = bbar11 + bbar22 + bbar33

    coeff_dev = (2.0 * c10) / J
    sig11 = coeff_dev * (bbar11 - tr_bbar / 3.0) + (2.0 / d1) * (J - 1.0)
    sig22 = coeff_dev * (bbar22 - tr_bbar / 3.0) + (2.0 / d1) * (J - 1.0)
    sig12 = coeff_dev * bbar12

    sigma = np.column_stack([sig11, sig12, sig12, sig22])
    return _cauchy_to_pk1_batch(F, sigma)


def _bulk_pk_response_batch(F: np.ndarray, E_mod: float, nu: float, law: str) -> np.ndarray:
    normalized = str(law).strip().lower()
    if normalized == "neo_hookean_abaqus":
        return _bulk_pk_neo_hookean_abaqus_batch(F, E_mod, nu)
    mu, lam = _bulk_lame(E_mod, nu)
    return _bulk_pk_neo_hookean_batch(F, mu, lam)


def _membrane_oracle_batch(active_state: np.ndarray, mu: float, lam: float) -> np.ndarray:
    f11 = active_state[:, 0]
    f21 = active_state[:, 1]
    j_sq = np.maximum(f11 * f11 + f21 * f21, 1.0e-10)
    j_val = np.sqrt(j_sq)
    # Neo-Hookean membrane (P = mu*(F - F^-T) + lam*log(J)*F^-T)
    # Simplified for membrane F = [f11 0; f21 0]... actually needs careful handling
    # Here we assume it's same Neo-Hookean but with specific F structure
    # For now keep as is for compatibility with existing data generation
    f11_inv = f11 / j_sq
    f21_inv = f21 / j_sq
    p11 = mu * (f11 - f11_inv) + lam * np.log(j_val) * f11_inv
    p21 = mu * (f21 - f21_inv) + lam * np.log(j_val) * f21_inv
    return np.column_stack([p11, p21])


def _cohesive_damage_scales(delta: np.ndarray, d: np.ndarray, exponent: float, in_compression: bool) -> np.ndarray:
    """Return component-wise ``[tangential, normal]`` damage scales.

    When compressive damage is disabled, crack closure restores only the
    normal compressive penalty.  The tangential response remains degraded;
    restoring both components would introduce artificial shear healing under
    mixed compression/sliding.
    """
    scalar = np.power(np.maximum(1.0 - d, 0.0), exponent)
    tangential = scalar
    normal = scalar
    if not in_compression:
        normal = np.where(delta[:, 1] < 0.0, 1.0, scalar)
    return np.column_stack([tangential, normal])


def _cohesive_damage_law_name(cfg: RunConfig) -> str:
    law = str(getattr(cfg, "coh_damage_law", "energy")).strip().lower()
    if law in {"power", "energy", "legacy", "data_driven"}:
        return "energy"
    if law in {"bilinear", "gilormini", "gilormini_diani", "gilormini_diani_2015"}:
        return "bilinear"
    raise ValueError(f"Unsupported coh_damage_law={law!r}.")


def _cohesive_bilinear_parameters(cfg: RunConfig, physics: PhysicsParams) -> tuple[float, float, float]:
    return _cohesive_bilinear_parameters_from_stiffness(
        cfg,
        float(physics.cohesive_kt),
        float(physics.cohesive_kn),
    )


def _cohesive_bilinear_parameters_from_stiffness(
    cfg: RunConfig,
    kt_value: float,
    kn_value: float,
) -> tuple[float, float, float]:
    tmax = float(getattr(cfg, "coh_bilinear_tmax", 0.0))
    gc = float(getattr(cfg, "coh_bilinear_Gc", 0.0))
    kn = max(float(kn_value), 1.0e-12)
    kt = max(float(kt_value), 1.0e-12)
    if tmax <= 0.0 or gc <= 0.0:
        raise ValueError("Bilinear cohesive law requires coh_bilinear_tmax > 0 and coh_bilinear_Gc > 0.")
    delta_f_n = 2.0 * gc / tmax
    lambda_crit = tmax / (kn * delta_f_n)
    if not (0.0 < lambda_crit < 1.0):
        raise ValueError(
            "Invalid bilinear cohesive parameters: need 0 < Tmax^2/(2*Kn*Gc) < 1. "
            f"Got lambda_crit={lambda_crit:.6g}."
        )
    delta_f_t = delta_f_n * np.sqrt(kn / kt)
    return delta_f_n, delta_f_t, lambda_crit


def _cohesive_uses_series_failure_plane(cfg: RunConfig) -> bool:
    return str(getattr(cfg, "cohesive_damage_kinematics", "total_jump")).strip().lower() == "series_failure_plane"


def _cohesive_series_branch_stiffness(cfg: RunConfig) -> tuple[np.ndarray, np.ndarray, float]:
    if not _cohesive_uses_series_failure_plane(cfg):
        raise ValueError("Serial cohesive branch data requested outside series_failure_plane mode.")
    k_interphase = np.asarray(
        [float(cfg.cohesive_interphase_kt), float(cfg.cohesive_interphase_kn)],
        dtype=np.float64,
    )
    k_failure = np.asarray(
        [float(cfg.cohesive_failure_plane_kt), float(cfg.cohesive_failure_plane_kn)],
        dtype=np.float64,
    )
    k_failure_compression = float(cfg.cohesive_failure_plane_kp)
    return k_interphase, k_failure, k_failure_compression


def _cohesive_series_split_from_damage(
    delta_total: np.ndarray,
    damage: np.ndarray,
    cfg: RunConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return physical traction, interphase jump and failure-plane jump.

    The closed form remains finite at ``D=1``.  Tangential and tensile normal
    failure-plane stiffnesses are degraded; normal compression keeps the
    undamaged serial penalty when ``damage_in_compression`` is disabled.
    """
    delta = np.asarray(delta_total, dtype=np.float64).reshape(-1, 2)
    d = np.clip(np.asarray(damage, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if d.size != delta.shape[0]:
        raise ValueError("damage and delta_total must have the same flattened length.")
    k_interphase, k_failure, k_failure_compression = _cohesive_series_branch_stiffness(cfg)
    residual = np.maximum(1.0 - d, 0.0)
    scale = np.column_stack([residual, residual])
    failure_stiffness = np.broadcast_to(k_failure, delta.shape).copy()
    if not bool(cfg.damage_in_compression):
        compression = delta[:, 1] < 0.0
        scale[compression, 1] = 1.0
        failure_stiffness[compression, 1] = k_failure_compression
    damaged_failure = scale * failure_stiffness
    denominator = k_interphase[None, :] + damaged_failure
    delta_failure = (k_interphase[None, :] / denominator) * delta
    delta_interphase = (damaged_failure / denominator) * delta
    traction = k_interphase[None, :] * delta_interphase
    return traction, delta_interphase, delta_failure


def _cohesive_failure_plane_diagnostics(
    delta_failure: np.ndarray,
    traction: np.ndarray,
    cfg: RunConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return software-independent stiffness loss and QUADS initiation index."""
    _, k_failure, _ = _cohesive_series_branch_stiffness(cfg)
    delta_fp = np.asarray(delta_failure, dtype=np.float64).reshape(-1, 2)
    physical = np.asarray(traction, dtype=np.float64).reshape(-1, 2)
    active_delta = delta_fp.copy()
    active_delta[:, 1] = np.maximum(active_delta[:, 1], 0.0)
    active_traction = physical.copy()
    active_traction[:, 1] = np.where(delta_fp[:, 1] > 0.0, active_traction[:, 1], 0.0)
    elastic_trial = active_delta * k_failure[None, :]
    denominator = np.einsum("ni,ni->n", elastic_trial, elastic_trial)
    ratio = np.ones(delta_fp.shape[0], dtype=np.float64)
    valid = denominator > 1.0e-24
    ratio[valid] = np.einsum(
        "ni,ni->n",
        elastic_trial[valid],
        active_traction[valid],
    ) / denominator[valid]
    stiffness_loss = np.clip(1.0 - ratio, 0.0, 1.0)
    tmax = max(float(getattr(cfg, "coh_bilinear_tmax", 0.0)), 1.0e-12)
    quads_index = np.sum((elastic_trial / tmax) ** 2, axis=1)
    return stiffness_loss, quads_index


def _cohesive_series_damage_demand(
    delta_failure: np.ndarray,
    old_damage: np.ndarray,
    cfg: RunConfig,
) -> tuple[np.ndarray, np.ndarray]:
    k_interphase, k_failure, _ = _cohesive_series_branch_stiffness(cfg)
    del k_interphase
    delta_f_n, delta_f_t, lambda_crit = _cohesive_bilinear_parameters_from_stiffness(
        cfg,
        float(k_failure[0]),
        float(k_failure[1]),
    )
    delta_fp = np.asarray(delta_failure, dtype=np.float64).reshape(-1, 2)
    dt = delta_fp[:, 0]
    dn = delta_fp[:, 1]
    dn_eff = dn if bool(cfg.damage_in_compression) else np.maximum(dn, 0.0)
    lam = np.sqrt((dt / delta_f_t) ** 2 + (dn_eff / delta_f_n) ** 2)
    old_d = np.clip(np.asarray(old_damage, dtype=np.float64).reshape(-1), 0.0, 1.0)
    old_lam = _cohesive_lambda_from_damage(old_d, lambda_crit)
    lam_m = np.maximum(lam, old_lam)
    demand = np.zeros_like(lam_m)
    active = lam_m > lambda_crit
    demand[active] = (lam_m[active] - lambda_crit) / (
        lam_m[active] * (1.0 - lambda_crit)
    )
    demand = np.where(lam_m >= 1.0, 1.0, demand)
    return np.maximum(old_d, np.clip(demand, 0.0, 1.0)), lam


def _cohesive_apply_damage_controls(
    demand: np.ndarray,
    old_damage: np.ndarray,
    cfg: RunConfig,
    damage_grid: np.ndarray,
) -> np.ndarray:
    old_d = np.clip(np.asarray(old_damage, dtype=np.float64), 0.0, 1.0)
    controlled = np.maximum(old_d, np.clip(np.asarray(demand, dtype=np.float64), 0.0, 1.0))
    cap = getattr(cfg, "coh_damage_increment_cap", None)
    cap_value = None if cap is None else float(cap)
    if cap_value is not None and np.isfinite(cap_value) and cap_value > 0.0:
        cap_array = np.full_like(old_d, cap_value)
        high_cap = getattr(cfg, "coh_damage_increment_cap_high_damage", None)
        if high_cap is not None and np.isfinite(float(high_cap)) and float(high_cap) > 0.0:
            high_min = float(getattr(cfg, "coh_damage_increment_cap_high_damage_min", 1.0))
            cap_array = np.where(old_d >= high_min, float(high_cap), cap_array)
        controlled = np.minimum(controlled, old_d + cap_array)
    if not bool(cfg.coh_damage_quantize):
        return np.clip(controlled, 0.0, 1.0)
    side = "right" if cap_value is not None and cap_value > 0.0 else "left"
    index = np.searchsorted(damage_grid, controlled, side=side)
    if side == "right":
        index = index - 1
    quantized = damage_grid[np.clip(index, 0, damage_grid.size - 1)]
    return np.maximum(old_d, quantized)


def _cohesive_series_response_batch(
    delta_total: np.ndarray,
    old_damage: np.ndarray,
    cfg: RunConfig,
    damage_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve the serial failure-plane damage state for a total interface jump."""
    delta = np.asarray(delta_total, dtype=np.float64).reshape(-1, 2)
    old_d = np.clip(np.asarray(old_damage, dtype=np.float64).reshape(-1), 0.0, 1.0)
    k_interphase, k_failure, _ = _cohesive_series_branch_stiffness(cfg)
    delta_f_n, delta_f_t, _ = _cohesive_bilinear_parameters_from_stiffness(
        cfg, float(k_failure[0]), float(k_failure[1])
    )
    tmax_n = float(cfg.coh_bilinear_tmax)
    tmax_t = tmax_n * math.sqrt(float(k_failure[0]) / float(k_failure[1]))
    delta_0 = np.asarray([tmax_t / k_failure[0], tmax_n / k_failure[1]])
    delta_f = np.asarray([delta_f_t, delta_f_n])
    softening_magnitude = np.asarray([tmax_t, tmax_n]) / np.maximum(
        delta_f - delta_0, 1.0e-30
    )
    if np.any(k_interphase <= softening_magnitude):
        raise ValueError(
            "series_failure_plane analytic mapping is multi-valued because an interphase "
            "branch is softer than the failure-plane softening magnitude. Use a parametric "
            "KD material graph for this parameter set."
        )
    _, _, delta_fp_old = _cohesive_series_split_from_damage(delta, old_d, cfg)
    demand_old, _ = _cohesive_series_damage_demand(delta_fp_old, old_d, cfg)
    active = demand_old > old_d + 1.0e-13
    lower = old_d.copy()
    upper = np.ones_like(old_d)
    if np.any(active):
        # Forty bisection iterations give sub-picometre separation resolution
        # for millimetre-scale laws while keeping damage projection affordable.
        for _ in range(40):
            midpoint = 0.5 * (lower + upper)
            _, _, delta_fp_mid = _cohesive_series_split_from_damage(delta, midpoint, cfg)
            demand_mid, _ = _cohesive_series_damage_demand(delta_fp_mid, old_d, cfg)
            residual = midpoint - demand_mid
            move_lower = active & (residual < 0.0)
            lower = np.where(move_lower, midpoint, lower)
            upper = np.where(active & ~move_lower, midpoint, upper)
    required = np.where(active, upper, old_d)
    damage_new = _cohesive_apply_damage_controls(required, old_d, cfg, damage_grid)
    traction, delta_interphase, delta_failure = _cohesive_series_split_from_damage(
        delta,
        damage_new,
        cfg,
    )
    _, drive = _cohesive_series_damage_demand(delta_failure, old_d, cfg)
    return traction, damage_new, drive, required, delta_interphase, delta_failure


def _cohesive_lambda_from_damage(damage: np.ndarray, lambda_crit: float) -> np.ndarray:
    d = np.clip(np.asarray(damage, dtype=np.float64), 0.0, 1.0)
    denom = np.maximum(1.0 - d * (1.0 - lambda_crit), 1.0e-14)
    lam = lambda_crit / denom
    return np.where(d >= 1.0 - 1.0e-14, 1.0, lam)


def _cohesive_damage_scales_cfg(delta: np.ndarray, d: np.ndarray, cfg: RunConfig) -> np.ndarray:
    if _cohesive_damage_law_name(cfg) == "bilinear":
        scalar = np.maximum(1.0 - d, 0.0)
        tangential = scalar
        normal = scalar
        if not cfg.damage_in_compression:
            normal = np.where(delta[:, 1] < 0.0, 1.0, scalar)
        return np.column_stack([tangential, normal])
    return _cohesive_damage_scales(delta, d, cfg.coh_damage_b, cfg.damage_in_compression)


def _cohesive_effective_from_physical(
    trac: np.ndarray,
    d: np.ndarray,
    delta: np.ndarray,
    exponent: float,
    in_compression: bool,
    eps: float = 1e-12,
) -> np.ndarray:
    scale = _cohesive_damage_scales(delta, d, exponent, in_compression)
    scale = np.maximum(scale, eps)
    return trac / scale


def _cohesive_physical_from_effective(
    trac_eff: np.ndarray,
    d: np.ndarray,
    delta: np.ndarray,
    exponent: float,
    in_compression: bool,
) -> np.ndarray:
    scale = _cohesive_damage_scales(delta, d, exponent, in_compression)
    return trac_eff * scale


def _cohesive_physical_from_effective_cfg(
    trac_eff: np.ndarray,
    d: np.ndarray,
    delta: np.ndarray,
    cfg: RunConfig,
) -> np.ndarray:
    scale = _cohesive_damage_scales_cfg(delta, d, cfg)
    return trac_eff * scale


def _cohesive_elastic_effective(delta: np.ndarray, physics: PhysicsParams) -> np.ndarray:
    dt = delta[:, 0]
    dn = delta[:, 1]
    tt = physics.cohesive_kt * dt
    tn = np.where(dn >= 0.0, physics.cohesive_kn * dn, physics.cohesive_kp * dn)
    return np.column_stack([tt, tn])


def _cohesive_damage_update_batch(
    delta: np.ndarray,
    old_d: np.ndarray,
    cfg: RunConfig,
    physics: PhysicsParams,
    damage_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if _cohesive_uses_series_failure_plane(cfg):
        _, damage_new, drive, required, _, _ = _cohesive_series_response_batch(
            delta,
            old_d,
            cfg,
            damage_grid,
        )
        return damage_new, drive, required
    dt = delta[:, 0]
    dn = delta[:, 1]

    def valid_cap(value: object) -> float | None:
        if value is None:
            return None
        cap_val = float(value)
        if not np.isfinite(cap_val) or cap_val <= 0.0:
            return None
        return cap_val

    def active_increment_cap() -> np.ndarray | None:
        cap = getattr(cfg, "coh_damage_increment_cap", None)
        cap_val = valid_cap(cap)
        high_cap_val = valid_cap(getattr(cfg, "coh_damage_increment_cap_high_damage", None))
        if cap_val is None and high_cap_val is None:
            return None
        if cap_val is None:
            cap_arr = np.full_like(old_d, np.inf, dtype=np.float64)
        else:
            cap_arr = np.full_like(old_d, cap_val, dtype=np.float64)
        if high_cap_val is not None:
            high_min = float(getattr(cfg, "coh_damage_increment_cap_high_damage_min", 1.0))
            cap_arr = np.where(old_d >= high_min, high_cap_val, cap_arr)
        return cap_arr

    cap_arr = active_increment_cap()

    def limit_increment(damage: np.ndarray) -> np.ndarray:
        if cap_arr is None:
            return damage
        return np.minimum(damage, np.clip(old_d + cap_arr, 0.0, 1.0))

    def quantize_damage(damage: np.ndarray) -> np.ndarray:
        if not cfg.coh_damage_quantize:
            return damage
        if cap_arr is None:
            idx = np.searchsorted(damage_grid, damage, side="left")
        else:
            idx = np.searchsorted(damage_grid, damage, side="right") - 1
        d_new = damage_grid[np.clip(idx, 0, damage_grid.size - 1)]
        return np.maximum(d_new, old_d)

    if _cohesive_damage_law_name(cfg) == "bilinear":
        delta_f_n, delta_f_t, lambda_crit = _cohesive_bilinear_parameters(cfg, physics)
        dn_eff = dn if cfg.damage_in_compression else np.maximum(dn, 0.0)
        lam = np.sqrt((dt / delta_f_t) ** 2 + (dn_eff / delta_f_n) ** 2)
        old_lam = _cohesive_lambda_from_damage(old_d, lambda_crit)
        lam_m = np.maximum(lam, old_lam)
        d_req = np.zeros_like(lam_m, dtype=np.float64)
        active = lam_m > lambda_crit
        d_req[active] = (lam_m[active] - lambda_crit) / (lam_m[active] * (1.0 - lambda_crit))
        d_req = np.where(lam_m >= 1.0, 1.0, d_req)
        damage = limit_increment(np.maximum(old_d, np.clip(d_req, 0.0, 1.0)))
        d_new = quantize_damage(damage)
        return d_new, lam, damage

    dn_eff = np.where(dn >= 0.0, dn, 0.0) if not cfg.damage_in_compression else dn
    psi = 0.5 * physics.cohesive_kt * dt * dt + 0.5 * physics.cohesive_kn * dn_eff * dn_eff

    d_req = np.zeros_like(psi, dtype=np.float64)
    mask = psi > max(cfg.coh_damage_Y0 / cfg.coh_damage_b, 1.0e-16)
    d_req[mask] = 1.0 - np.power(
        cfg.coh_damage_Y0 / (cfg.coh_damage_b * psi[mask]),
        1.0 / (cfg.coh_damage_b - 1.0),
    )
    damage = limit_increment(np.maximum(old_d, np.clip(d_req, 0.0, 1.0)))
    
    d_new = quantize_damage(damage)
    
    return d_new, psi, damage


def _cohesive_physical_response_batch(
    delta: np.ndarray,
    old_damage: np.ndarray,
    cfg: RunConfig,
    physics: PhysicsParams,
    damage_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if _cohesive_uses_series_failure_plane(cfg):
        traction, damage_new, _, _, _, _ = _cohesive_series_response_batch(
            delta,
            old_damage,
            cfg,
            damage_grid,
        )
        return traction, damage_new
    damage_new, _, _ = _cohesive_damage_update_batch(
        delta,
        old_damage,
        cfg,
        physics,
        damage_grid,
    )
    traction = _cohesive_physical_from_effective_cfg(
        _cohesive_elastic_effective(delta, physics),
        damage_new,
        delta,
        cfg,
    )
    return traction, damage_new


def _cohesive_drive_feature(delta: np.ndarray, cfg: RunConfig, physics: PhysicsParams) -> np.ndarray:
    dt = delta[:, 0]
    dn = delta[:, 1]
    if _cohesive_damage_law_name(cfg) == "bilinear":
        delta_f_n, delta_f_t, lambda_crit = _cohesive_bilinear_parameters(cfg, physics)
        dn_eff = dn if cfg.damage_in_compression else np.maximum(dn, 0.0)
        lam = np.sqrt((dt / delta_f_t) ** 2 + (dn_eff / delta_f_n) ** 2)
        return np.clip((lam - lambda_crit) / max(1.0 - lambda_crit, 1.0e-12), 0.0, 1.0)

    dn_eff = dn if cfg.damage_in_compression else np.maximum(dn, 0.0)
    psi = 0.5 * physics.cohesive_kt * dt * dt + 0.5 * physics.cohesive_kn * dn_eff * dn_eff
    d_req = np.zeros_like(psi, dtype=np.float64)
    mask = psi > max(cfg.coh_damage_Y0 / cfg.coh_damage_b, 1.0e-16)
    d_req[mask] = 1.0 - np.power(
        cfg.coh_damage_Y0 / (cfg.coh_damage_b * psi[mask]),
        1.0 / (cfg.coh_damage_b - 1.0),
    )
    return np.clip(d_req, 0.0, 1.0)


def _cohesive_delta_grids(cfg: RunConfig) -> tuple[np.ndarray, np.ndarray]:
    n_dt = int(cfg.coh_db_dt_points) + 1
    n_dn = int(cfg.coh_db_dn_points) + 1
    dt_vals = np.linspace(cfg.coh_db_dt_min, cfg.coh_db_dt_max, n_dt, dtype=np.float64)
    dn_vals = np.linspace(cfg.coh_db_dn_min, cfg.coh_db_dn_max, n_dn, dtype=np.float64)
    if bool(cfg.coh_db_dn_refine_enabled):
        half_width = float(cfg.coh_db_dn_refine_half_width)
        refine_n = int(cfg.coh_db_dn_refine_points)
        if half_width > 0.0 and refine_n > 1:
            lo = max(float(cfg.coh_db_dn_min), -half_width)
            hi = min(float(cfg.coh_db_dn_max), half_width)
            if hi > lo:
                refine = np.linspace(lo, hi, refine_n, dtype=np.float64)
                dn_vals = np.unique(np.concatenate([dn_vals, refine]))
    if bool(getattr(cfg, "coh_db_dn_extra_refine_enabled", False)):
        refine_n = int(getattr(cfg, "coh_db_dn_extra_refine_points", 0))
        lo = max(float(cfg.coh_db_dn_min), float(getattr(cfg, "coh_db_dn_extra_refine_min", 0.0)))
        hi = min(float(cfg.coh_db_dn_max), float(getattr(cfg, "coh_db_dn_extra_refine_max", 0.0)))
        if refine_n > 1 and hi > lo:
            refine = np.linspace(lo, hi, refine_n, dtype=np.float64)
            dn_vals = np.unique(np.concatenate([dn_vals, refine]))
    return dt_vals, dn_vals


def _cohesive_delta_grid_points(cfg: RunConfig, old_damage: float | None = None) -> np.ndarray:
    dt_vals, dn_vals = _cohesive_delta_grids(cfg)
    grid = np.meshgrid(dt_vals, dn_vals, indexing="ij")
    delta = np.stack(grid, axis=-1).reshape(-1, 2)

    if bool(cfg.coh_db_d0_refine_enabled) and old_damage is not None and abs(float(old_damage)) <= 1.0e-14:
        n_dt = max(int(cfg.coh_db_d0_dt_points), 2)
        n_dn = max(int(cfg.coh_db_d0_dn_points), 2)
        dt_lo = max(float(cfg.coh_db_dt_min), float(cfg.coh_db_d0_dt_min))
        dt_hi = min(float(cfg.coh_db_dt_max), float(cfg.coh_db_d0_dt_max))
        dn_lo = max(float(cfg.coh_db_dn_min), float(cfg.coh_db_d0_dn_min))
        dn_hi = min(float(cfg.coh_db_dn_max), float(cfg.coh_db_d0_dn_max))
        if dt_hi > dt_lo and dn_hi > dn_lo:
            local_grid = np.meshgrid(
                np.linspace(dt_lo, dt_hi, n_dt, dtype=np.float64),
                np.linspace(dn_lo, dn_hi, n_dn, dtype=np.float64),
                indexing="ij",
            )
            local_delta = np.stack(local_grid, axis=-1).reshape(-1, 2)
            delta = np.unique(np.vstack([delta, local_delta]), axis=0)

    if _cohesive_local_refine_enabled_for_damage(cfg, old_damage):
        n_dt = max(int(getattr(cfg, "coh_db_local_refine_dt_points", 2)), 2)
        n_dn = max(int(getattr(cfg, "coh_db_local_refine_dn_points", 2)), 2)
        dt_lo = max(float(cfg.coh_db_dt_min), float(getattr(cfg, "coh_db_local_refine_dt_min", cfg.coh_db_dt_min)))
        dt_hi = min(float(cfg.coh_db_dt_max), float(getattr(cfg, "coh_db_local_refine_dt_max", cfg.coh_db_dt_max)))
        dn_lo = max(float(cfg.coh_db_dn_min), float(getattr(cfg, "coh_db_local_refine_dn_min", cfg.coh_db_dn_min)))
        dn_hi = min(float(cfg.coh_db_dn_max), float(getattr(cfg, "coh_db_local_refine_dn_max", cfg.coh_db_dn_max)))
        if dt_hi > dt_lo and dn_hi > dn_lo:
            local_grid = np.meshgrid(
                np.linspace(dt_lo, dt_hi, n_dt, dtype=np.float64),
                np.linspace(dn_lo, dn_hi, n_dn, dtype=np.float64),
                indexing="ij",
            )
            local_delta = np.stack(local_grid, axis=-1).reshape(-1, 2)
            delta = np.unique(np.vstack([delta, local_delta]), axis=0)

    return delta


def _cohesive_local_refine_enabled_for_damage(cfg: RunConfig, old_damage: float | None) -> bool:
    if not bool(getattr(cfg, "coh_db_local_refine_enabled", False)):
        return False
    if old_damage is None:
        return False
    d_val = float(old_damage)
    d_min = float(getattr(cfg, "coh_db_local_refine_old_damage_min", 0.0))
    d_max = float(getattr(cfg, "coh_db_local_refine_old_damage_max", 1.0))
    return d_min - 1.0e-12 <= d_val <= d_max + 1.0e-12


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros(values.shape[0], dtype=np.float64)
    order = np.argsort(values, axis=1, kind="stable")
    sorted_values = np.take_along_axis(values, order, axis=1)
    sorted_weights = np.take_along_axis(weights, order, axis=1)
    cdf = np.cumsum(sorted_weights, axis=1)
    idx = np.argmax(cdf >= 0.5, axis=1)
    return sorted_values[np.arange(values.shape[0]), idx]


def _cohesive_damage_gate(delta: np.ndarray, cfg: RunConfig, physics: PhysicsParams) -> np.ndarray:
    threshold = float(getattr(cfg, "coh_knn_damage_gate_threshold", 0.55))
    width = float(getattr(cfg, "coh_knn_damage_gate_width", 0.05))
    drive = _cohesive_drive_feature(delta, cfg, physics)
    if not np.isfinite(threshold):
        threshold = 0.55
    if not np.isfinite(width) or width <= 0.0:
        return (drive >= threshold).astype(np.float64)
    lo = threshold - 0.5 * width
    hi = threshold + 0.5 * width
    return np.clip((drive - lo) / max(hi - lo, 1.0e-12), 0.0, 1.0)


def _aggregate_knn_damage(
    neighbor_states: np.ndarray,
    weights: np.ndarray,
    mode: str,
    query_delta: np.ndarray | None = None,
    cfg: RunConfig | None = None,
    physics: PhysicsParams | None = None,
) -> np.ndarray:
    damage = np.asarray(neighbor_states[:, :, 4], dtype=np.float64)
    mode = mode.strip().lower()
    if mode in {"nearest", "primary"}:
        return damage[:, 0]
    if mode == "median":
        return np.median(damage, axis=1)
    if mode in {"weighted_median", "wmedian"}:
        return _weighted_median(damage, weights)
    if mode in {"min", "lower"}:
        return np.min(damage, axis=1)
    if mode in {"max", "upper"}:
        return np.max(damage, axis=1)
    if mode == "weighted":
        return np.einsum("nk,nk->n", weights, damage)
    if mode in {"drive_gated_weighted", "gated_weighted", "drive_gate"}:
        if query_delta is None or cfg is None or physics is None:
            raise ValueError(f"{mode} cohesive damage aggregation requires query_delta, cfg, and physics.")
        nearest = damage[:, 0]
        weighted = np.einsum("nk,nk->n", weights, damage)
        gate = _cohesive_damage_gate(np.asarray(query_delta, dtype=np.float64), cfg, physics)
        return nearest + gate * (weighted - nearest)
    raise ValueError(
        f"Unsupported coh_knn_damage_aggregation={mode!r}. "
        "Expected weighted, nearest, median, weighted_median, min, max, or drive_gated_weighted."
    )


class ProjectorManager:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg.resolved()
        self.physics = self._load_physics()

        self.bulk_db = None
        self.bulk_db_strong = None
        self.bulk_db_weak = None
        self.bulk_kinematic_tree_strong = None
        self.bulk_kinematic_tree_weak = None
        self.bulk_kinematic_transform_strong = None
        self.bulk_kinematic_transform_weak = None
        self.bulk_local_center_tree_strong = None
        self.bulk_local_center_tree_weak = None
        self.bulk_local_center_transform_strong = None
        self.bulk_local_center_transform_weak = None
        self.bulk_local_centers_strong = None
        self.bulk_local_centers_weak = None
        self.bulk_local_stencil_states_strong = None
        self.bulk_local_stencil_states_weak = None
        self.memb_db = None
        self.coh_databases: list[MetricKDTree] = []
        self.coh_local_rebalance_indices: dict[int, cKDTree] = {}
        self.coh_damage_kinematic_indices: dict[int, cKDTree] = {}
        self.coh_local_centers = None
        self.coh_local_stencil_states = None
        self.coh_local_center_tree = None
        self.coh_local_center_tree_damage_weight = None
        self.coh_frozen_secant_damage = None
        self.coh_frozen_secant_kt = None
        self.coh_frozen_secant_kn = None
        self.coh_frozen_secant_kp = None
        self.coh_eff_db = None # For non-damage mode
        
        self.coh_damage_grid = np.linspace(0.0, 1.0, int(self.cfg.coh_damage_grid_n), dtype=np.float64)
        self.coh_slice_damage_grid = self.coh_damage_grid
        self.coh_slice_damage_indices = np.arange(self.coh_damage_grid.size, dtype=np.int64)

        self._initialize_backends()

    def _load_physics(self) -> PhysicsParams:
        # Defaults
        membrane_ref_stiffness = float(self.cfg.memb_E_mod)
        membrane_nu = float(self.cfg.memb_nu)
        membrane_mu = membrane_ref_stiffness / (2.0 * (1.0 + membrane_nu))
        membrane_lambda = membrane_ref_stiffness * membrane_nu / ((1.0 + membrane_nu) * (1.0 - 2.0 * membrane_nu))

        return PhysicsParams(
            cohesive_kt=float(self.cfg.cohesive_kt_override),
            cohesive_kn=float(self.cfg.cohesive_kn_override),
            cohesive_kp=float(self.cfg.cohesive_kp_override),
            membrane_ref_stiffness=membrane_ref_stiffness,
            membrane_nu=membrane_nu,
            membrane_mu=membrane_mu,
            membrane_lambda=membrane_lambda,
        )

    def _initialize_backends(self) -> None:
        if str(self.cfg.bulk_projection_mode).lower() != "analytic":
            self._build_bulk_database()
        if self.cfg.membrane_enabled and str(self.cfg.memb_mode).strip().lower() != "analytic":
            self._build_membrane_database()
        
        if str(self.cfg.coh_projection_mode).lower() != "analytic":
            if self.cfg.damage_enabled:
                self._build_cohesive_history_slice_databases()
            else:
                self._build_cohesive_effective_database()

    def _bulk_material_values(self, side: str) -> tuple[float, float, float]:
        if side == "strong":
            e_mod = self.cfg.E_mod if self.cfg.E_mod_strong is None else float(self.cfg.E_mod_strong)
            nu = self.cfg.nu if self.cfg.nu_strong is None else float(self.cfg.nu_strong)
            safe = self.cfg.Safe_Modulus_bulk if self.cfg.Safe_Modulus_bulk_strong is None else float(self.cfg.Safe_Modulus_bulk_strong)
        elif side == "weak":
            e_mod = self.cfg.E_mod if self.cfg.E_mod_weak is None else float(self.cfg.E_mod_weak)
            nu = self.cfg.nu if self.cfg.nu_weak is None else float(self.cfg.nu_weak)
            safe = self.cfg.Safe_Modulus_bulk if self.cfg.Safe_Modulus_bulk_weak is None else float(self.cfg.Safe_Modulus_bulk_weak)
        else:
            raise ValueError(f"Unsupported bulk material side={side!r}.")
        return float(e_mod), float(nu), float(safe)

    def _bulk_data_path_for_side(self, side: str) -> str | None:
        if side == "strong":
            return self.cfg.bulk_data_path_strong or self.cfg.bulk_data_path
        if side == "weak":
            return self.cfg.bulk_data_path_weak or self.cfg.bulk_data_path
        raise ValueError(f"Unsupported bulk material side={side!r}.")

    def _build_bulk_database_one(self, side: str, e_mod: float, nu: float, safe_modulus: float) -> MetricKDTree:
        data_path = self._bulk_data_path_for_side(side)
        if data_path:
            database = self._build_bulk_database_from_path(
                data_path, nu, safe_modulus
            )
            self._load_bulk_local_stencils(
                side,
                data_path,
                nu,
                safe_modulus,
            )
            return database

        n = int(self.cfg.bulk_db_points_per_axis) + 1
        diag_vals = np.linspace(self.cfg.bulk_db_diag_min, self.cfg.bulk_db_diag_max, n, dtype=np.float64)
        shear_vals = np.linspace(self.cfg.bulk_db_shear_min, self.cfg.bulk_db_shear_max, n, dtype=np.float64)
        grid = np.meshgrid(diag_vals, shear_vals, shear_vals, diag_vals, indexing="ij")
        F = np.stack(grid, axis=-1).reshape(-1, 4)
        J = F[:, 0] * F[:, 3] - F[:, 1] * F[:, 2]
        F = F[J > 0.0]

        P = _bulk_pk_response_batch(F, e_mod, nu, str(self.cfg.bulk_kdtree_law))
        
        states = np.concatenate([F, P], axis=1)
        metric = _bulk_metric_matrix_from(
            nu,
            safe_modulus,
            str(getattr(self.cfg, "bulk_metric_mode", "full_f")),
            float(getattr(self.cfg, "bulk_metric_skew_factor", 1.0)),
        )
        metric_full = np.block([
            [metric, np.zeros((4, 4), dtype=np.float64)],
            [np.zeros((4, 4), dtype=np.float64), np.linalg.inv(metric)],
        ])
        return MetricKDTree.build(states, states, metric_full, self.cfg.kdtree_leafsize)

    def _load_bulk_local_stencils(
        self,
        side: str,
        data_path: str,
        nu: float,
        safe_modulus: float,
    ) -> None:
        path = Path(str(data_path)).expanduser()
        if not path.is_absolute():
            path = Path(self.cfg.source_root) / path
        path = path.resolve()
        if path.suffix.lower() != ".npz":
            return
        with np.load(path) as data:
            if "local_centers" not in data or "local_stencil_states" not in data:
                return
            centers = np.asarray(data["local_centers"], dtype=np.float64)
            stencil_states = np.asarray(
                data["local_stencil_states"], dtype=np.float64
            )
        if (
            centers.ndim != 2
            or centers.shape[1] != 4
            or stencil_states.ndim != 3
            or stencil_states.shape[0] != centers.shape[0]
            or stencil_states.shape[1:] != (9, 8)
        ):
            raise ValueError(
                "Bulk local stencil arrays must have shapes (n, 4) and "
                f"(n, 9, 8), got {centers.shape} and {stencil_states.shape}: {path}"
            )
        metric = _bulk_metric_matrix_from(
            nu,
            safe_modulus,
            str(getattr(self.cfg, "bulk_metric_mode", "full_f")),
            float(getattr(self.cfg, "bulk_metric_skew_factor", 1.0)),
        )
        transform = np.linalg.cholesky(metric)
        tree = cKDTree(
            np.ascontiguousarray(centers @ transform),
            leafsize=int(self.cfg.kdtree_leafsize),
        )
        setattr(self, f"bulk_local_center_tree_{side}", tree)
        setattr(self, f"bulk_local_center_transform_{side}", transform)
        setattr(self, f"bulk_local_centers_{side}", centers)
        setattr(self, f"bulk_local_stencil_states_{side}", stencil_states)

    def _build_bulk_database_from_path(self, data_path: str, nu: float, safe_modulus: float) -> MetricKDTree:
        path = Path(str(data_path)).expanduser()
        if not path.is_absolute():
            path = Path(self.cfg.source_root) / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"bulk_data_path does not exist: {path}")

        required = ("F11", "F12", "F21", "F22", "P11", "P12", "P21", "P22")
        if path.suffix.lower() == ".npz":
            with np.load(path) as data:
                if "states" in data:
                    states = np.asarray(data["states"], dtype=np.float64)
                else:
                    missing = [name for name in required if name not in data]
                    if missing:
                        raise ValueError(f"bulk_data_path missing arrays {missing}: {path}")
                    states = np.column_stack([np.asarray(data[name], dtype=np.float64) for name in required])
        else:
            data = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
            if data.size == 0:
                raise ValueError(f"bulk_data_path is empty: {path}")
            names = set(data.dtype.names or ())
            missing = [name for name in required if name not in names]
            if missing:
                raise ValueError(f"bulk_data_path missing columns {missing}: {path}")
            data = np.atleast_1d(data)
            states = np.column_stack([np.asarray(data[name], dtype=np.float64) for name in required])
        if states.ndim != 2 or states.shape[1] != 8:
            raise ValueError(f"bulk_data_path states must have shape (n, 8), got {states.shape}: {path}")
        finite = np.all(np.isfinite(states), axis=1)
        states = states[finite]
        if states.size == 0:
            raise ValueError(f"bulk_data_path has no finite rows: {path}")
        metric = _bulk_metric_matrix_from(
            nu,
            safe_modulus,
            str(getattr(self.cfg, "bulk_metric_mode", "full_f")),
            float(getattr(self.cfg, "bulk_metric_skew_factor", 1.0)),
        )
        metric_full = np.block([
            [metric, np.zeros((4, 4), dtype=np.float64)],
            [np.zeros((4, 4), dtype=np.float64), np.linalg.inv(metric)],
        ])
        return MetricKDTree.build(states, states, metric_full, self.cfg.kdtree_leafsize)

    def _build_bulk_database(self) -> None:
        e_s, nu_s, safe_s = self._bulk_material_values("strong")
        e_w, nu_w, safe_w = self._bulk_material_values("weak")
        mode = str(self.cfg.bulk_projection_mode).strip().lower()
        if mode in {"analytic_strong_kdtree_weak", "hybrid_weak", "strong_analytic_weak_kdtree"}:
            self.bulk_db_strong = None
            self.bulk_db_weak = self._build_bulk_database_one("weak", e_w, nu_w, safe_w)
            self.bulk_db = self.bulk_db_weak
            return

        self.bulk_db_strong = self._build_bulk_database_one("strong", e_s, nu_s, safe_s)
        same_material = (
            np.isclose(e_s, e_w, rtol=0.0, atol=0.0)
            and np.isclose(nu_s, nu_w, rtol=0.0, atol=0.0)
            and np.isclose(safe_s, safe_w, rtol=0.0, atol=0.0)
        )
        if same_material:
            self.bulk_db_weak = self.bulk_db_strong
        else:
            self.bulk_db_weak = self._build_bulk_database_one("weak", e_w, nu_w, safe_w)
        self.bulk_db = self.bulk_db_strong

    def _build_bulk_kinematic_indices(self) -> None:
        """Build deformation-only indices used only to initialize DD iterations."""

        for side in ("strong", "weak"):
            database = getattr(self, f"bulk_db_{side}")
            if database is None:
                continue
            _, nu, safe_modulus = self._bulk_material_values(side)
            metric = _bulk_metric_matrix_from(
                nu,
                safe_modulus,
                str(getattr(self.cfg, "bulk_metric_mode", "full_f")),
                float(getattr(self.cfg, "bulk_metric_skew_factor", 1.0)),
            )
            transform = np.linalg.cholesky(metric)
            features = np.ascontiguousarray(
                np.asarray(database.states[:, :4], dtype=np.float64) @ transform
            )
            setattr(
                self,
                f"bulk_kinematic_tree_{side}",
                cKDTree(features, leafsize=int(self.cfg.kdtree_leafsize)),
            )
            setattr(self, f"bulk_kinematic_transform_{side}", transform)

    def _query_bulk_by_kinematics(
        self,
        query: np.ndarray,
        side: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        database = getattr(self, f"bulk_db_{side}")
        tree = getattr(self, f"bulk_kinematic_tree_{side}")
        transform = getattr(self, f"bulk_kinematic_transform_{side}")
        if database is None or tree is None or transform is None:
            raise RuntimeError(
                f"Bulk kinematic bootstrap index is not initialized for side={side!r}."
            )
        if query.shape[0] == 0:
            return (
                np.zeros((0, 8), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
            )

        transformed = np.ascontiguousarray(query[:, :4] @ transform)
        k_eff = max(1, min(int(self.cfg.bulk_query_k), int(database.states.shape[0])))
        workers = database._effective_workers(
            transformed.shape[0], self.cfg.kdtree_workers
        )
        distance, indices = tree.query(
            transformed,
            k=k_eff,
            eps=float(self.cfg.kdtree_query_eps),
            workers=workers,
        )
        distance = np.asarray(distance, dtype=np.float64)
        indices = np.asarray(indices, dtype=np.int64)
        if k_eff == 1 or distance.ndim == 1:
            primary = indices.reshape(-1)
            projected = database.states[primary]
        else:
            exact = distance <= 1.0e-12
            weights = 1.0 / np.maximum(distance, 1.0e-12) ** 2
            if np.any(exact):
                weights[exact] = 1.0
                weights[~exact & exact.any(axis=1)[:, None]] = 0.0
            weights /= np.maximum(
                np.sum(weights, axis=1, keepdims=True), 1.0e-12
            )
            projected = np.einsum(
                "nk,nks->ns", weights, database.states[indices]
            )
            primary = indices[:, 0]
        return (
            self._apply_bulk_kdtree_state_policy(query, projected),
            primary,
        )

    def predict_bulk_local_affine(
        self,
        deformation: np.ndarray,
        side: str,
        *,
        neighbors: int,
        chart_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reconstruct bulk stress and tangent from local material-data rows.

        The fit is performed in the deformation-gradient coordinates of the
        database.  The phase-space metric is used only to select and weight the
        local neighborhood; no analytic constitutive response is evaluated.
        """

        values = self._as_batch64(deformation, 4)
        if values.shape[0] == 0:
            return (
                np.zeros((0, 4), dtype=np.float64),
                np.zeros((0, 4, 4), dtype=np.float64),
            )
        local_tree = getattr(self, f"bulk_local_center_tree_{side}")
        local_transform = getattr(
            self, f"bulk_local_center_transform_{side}"
        )
        local_centers = getattr(self, f"bulk_local_centers_{side}")
        local_stencils = getattr(
            self, f"bulk_local_stencil_states_{side}"
        )
        if (
            bool(getattr(self.cfg, "kdtree_rebalance_use_local_stencils", True))
            and
            local_tree is not None
            and local_transform is not None
            and local_centers is not None
            and local_stencils is not None
        ):
            database = getattr(self, f"bulk_db_{side}")
            workers = database._effective_workers(
                values.shape[0], self.cfg.kdtree_workers
            )
            chart_neighbors = max(
                1,
                min(
                    int(
                        getattr(
                            self.cfg,
                            "kdtree_rebalance_chart_neighbors",
                            1,
                        )
                    ),
                    int(local_centers.shape[0]),
                ),
            )
            if chart_indices is None:
                distance, center_index = local_tree.query(
                    np.ascontiguousarray(values @ local_transform),
                    k=chart_neighbors,
                    eps=float(self.cfg.kdtree_query_eps),
                    workers=workers,
                )
                distance = np.asarray(distance, dtype=np.float64)
                center_index = np.asarray(center_index, dtype=np.int64)
                if distance.ndim == 1:
                    distance = distance[:, None]
                    center_index = center_index[:, None]
            else:
                center_index = np.asarray(
                    chart_indices, dtype=np.int64
                )
                if center_index.ndim == 1:
                    center_index = center_index[:, None]
                if center_index.shape[0] != values.shape[0]:
                    raise ValueError(
                        "bulk chart_indices must have one row per query."
                    )
                chart_neighbors = int(center_index.shape[1])
                center_difference = (
                    values[:, None, :] - local_centers[center_index]
                )
                transformed_difference = np.einsum(
                    "nkj,ji->nki",
                    center_difference,
                    local_transform,
                )
                distance = np.linalg.norm(
                    transformed_difference,
                    axis=2,
                )
            centers = local_centers[center_index]
            stencils = local_stencils[center_index]
            chart_tangent = np.empty(
                (values.shape[0], chart_neighbors, 4, 4),
                dtype=np.float64,
            )
            for component in range(4):
                delta_component = (
                    stencils[:, :, 1 + 2 * component, component]
                    - stencils[:, :, 2 + 2 * component, component]
                )
                chart_tangent[:, :, :, component] = (
                    stencils[:, :, 1 + 2 * component, 4:8]
                    - stencils[:, :, 2 + 2 * component, 4:8]
                ) / delta_component[:, :, None]
            chart_stress = stencils[:, :, 0, 4:8] + np.einsum(
                "nkij,nkj->nki",
                chart_tangent,
                values[:, None, :] - centers,
            )
            stress, tangent = _blend_local_affine_charts(
                values,
                centers,
                chart_stress,
                chart_tangent,
                distance,
                local_transform,
                power=float(
                    getattr(
                        self.cfg,
                        "kdtree_rebalance_chart_weight_power",
                        2.0,
                    )
                ),
                active_dimensions=4,
            )
            return stress, tangent

        if getattr(self, f"bulk_kinematic_tree_{side}") is None:
            self._build_bulk_kinematic_indices()
        database = getattr(self, f"bulk_db_{side}")
        tree = getattr(self, f"bulk_kinematic_tree_{side}")
        transform = getattr(self, f"bulk_kinematic_transform_{side}")
        if database is None or tree is None or transform is None:
            raise RuntimeError(
                f"Bulk local-affine database is not initialized for side={side!r}."
            )

        k_eff = max(5, min(int(neighbors), int(database.states.shape[0])))
        transformed = np.ascontiguousarray(values @ transform)
        workers = database._effective_workers(
            transformed.shape[0], self.cfg.kdtree_workers
        )
        distance, indices = tree.query(
            transformed,
            k=k_eff,
            eps=float(self.cfg.kdtree_query_eps),
            workers=workers,
        )
        distance = np.asarray(distance, dtype=np.float64)
        indices = np.asarray(indices, dtype=np.int64)
        if distance.ndim == 1:
            distance = distance[:, None]
            indices = indices[:, None]

        neighbor_states = database.states[indices]
        fit_mode = str(
            getattr(
                self.cfg,
                "bulk_local_regression_fit_mode",
                "free_intercept",
            )
        ).strip().lower()
        bandwidth = np.maximum(distance[:, -1], 1.0e-12)
        weights = np.exp(-np.square(distance / bandwidth[:, None]))
        if fit_mode == "anchored_nearest":
            anchor = neighbor_states[:, 0, :]
            delta_f = neighbor_states[..., :4] - anchor[:, None, :4]
            delta_p = neighbor_states[..., 4:8] - anchor[:, None, 4:8]
            normal = np.einsum(
                "nki,nk,nkj->nij",
                delta_f,
                weights,
                delta_f,
                optimize=True,
            )
            rhs = np.einsum(
                "nki,nk,nkp->nip",
                delta_f,
                weights,
                delta_p,
                optimize=True,
            )
            scale = np.maximum(
                np.trace(normal, axis1=1, axis2=2) / 4.0,
                1.0,
            )
            normal += (
                np.eye(4, dtype=np.float64)[None, :, :]
                * (1.0e-12 * scale)[:, None, None]
            )
            coefficients = np.linalg.solve(normal, rhs)
            tangent = np.transpose(coefficients, (0, 2, 1))
            stress = anchor[:, 4:8] + np.einsum(
                "npf,nf->np",
                tangent,
                values - anchor[:, :4],
                optimize=True,
            )
            return stress, tangent
        if fit_mode != "free_intercept":
            raise ValueError(
                "Unsupported bulk_local_regression_fit_mode="
                f"{fit_mode!r}."
            )

        delta_f = neighbor_states[..., :4] - values[:, None, :]
        design = np.concatenate(
            [
                np.ones((values.shape[0], k_eff, 1), dtype=np.float64),
                delta_f,
            ],
            axis=2,
        )
        weighted_design = design * weights[..., None]
        normal = np.einsum(
            "nki,nkj->nij", design, weighted_design, optimize=True
        )
        rhs = np.einsum(
            "nki,nkp->nip",
            weighted_design,
            neighbor_states[..., 4:8],
            optimize=True,
        )
        scale = np.maximum(
            np.trace(normal, axis1=1, axis2=2) / 5.0,
            1.0,
        )
        normal += (
            np.eye(5, dtype=np.float64)[None, :, :]
            * (1.0e-10 * scale)[:, None, None]
        )
        coefficients = np.linalg.solve(normal, rhs)
        stress = coefficients[:, 0, :]
        tangent = np.transpose(coefficients[:, 1:5, :], (0, 2, 1))

        exact = distance[:, 0] <= 1.0e-12
        if np.any(exact):
            stress[exact] = neighbor_states[exact, 0, 4:8]
        return stress, tangent

    def select_bulk_local_chart_indices(
        self,
        deformation: np.ndarray,
        side: str,
    ) -> np.ndarray | None:
        """Select the local stencil charts to freeze during one Newton solve."""

        values = self._as_batch64(deformation, 4)
        local_tree = getattr(self, f"bulk_local_center_tree_{side}")
        local_transform = getattr(
            self, f"bulk_local_center_transform_{side}"
        )
        local_centers = getattr(self, f"bulk_local_centers_{side}")
        if (
            not bool(
                getattr(
                    self.cfg,
                    "kdtree_rebalance_use_local_stencils",
                    True,
                )
            )
            or local_tree is None
            or local_transform is None
            or local_centers is None
        ):
            return None
        chart_neighbors = max(
            1,
            min(
                int(
                    getattr(
                        self.cfg,
                        "kdtree_rebalance_chart_neighbors",
                        1,
                    )
                ),
                int(local_centers.shape[0]),
            ),
        )
        database = getattr(self, f"bulk_db_{side}")
        workers = database._effective_workers(
            values.shape[0], self.cfg.kdtree_workers
        )
        _, indices = local_tree.query(
            np.ascontiguousarray(values @ local_transform),
            k=chart_neighbors,
            eps=float(self.cfg.kdtree_query_eps),
            workers=workers,
        )
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim == 1:
            indices = indices[:, None]
        return indices

    def project_cohesive_local_affine_graph(
        self,
        opening: np.ndarray,
        traction: np.ndarray,
        damage_target: np.ndarray,
        minimum_damage: np.ndarray,
        *,
        reference_metric_weight: float | np.ndarray | None = None,
        damage_weight: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project cohesive trial pairs onto stored local affine data charts."""

        delta = self._as_batch64(opening, 2)
        trial_traction = self._as_batch64(traction, 2)
        target_damage = np.clip(
            np.asarray(damage_target, dtype=np.float64).reshape(-1),
            0.0,
            1.0,
        )
        damage_floor = np.clip(
            np.asarray(minimum_damage, dtype=np.float64).reshape(-1),
            0.0,
            1.0,
        )
        if (
            trial_traction.shape[0] != delta.shape[0]
            or target_damage.size != delta.shape[0]
            or damage_floor.size != delta.shape[0]
        ):
            raise ValueError(
                "opening, traction, damage_target, and minimum_damage must "
                "contain the same number of cohesive samples."
            )
        if delta.shape[0] == 0:
            return (
                delta.copy(),
                trial_traction.copy(),
                target_damage.copy(),
                np.zeros(0, dtype=np.int64),
            )
        if (
            self.coh_local_centers is None
            or self.coh_local_stencil_states is None
        ):
            raise RuntimeError(
                "coh_kdtree_graph_projection='local_affine' requires a "
                "file-backed cohesive database with local_centers and "
                "local_stencil_states."
            )

        kt_scale = np.sqrt(
            max(float(self.cfg.Safe_Modulus_Coh_t), 1.0e-12)
        )
        kn_scale = np.sqrt(
            max(float(self.cfg.Safe_Modulus_Coh_n), 1.0e-12)
        )
        damage_weight = float(damage_weight)
        if not np.isfinite(damage_weight) or damage_weight <= 0.0:
            raise ValueError("damage_weight must be finite and positive.")
        d_scale = np.sqrt(damage_weight)
        if (
            self.coh_local_center_tree is None
            or self.coh_local_center_tree_damage_weight != damage_weight
        ):
            center_features = np.column_stack(
                [
                    self.coh_local_centers[:, 0] * kt_scale,
                    self.coh_local_centers[:, 1] * kn_scale,
                    self.coh_local_centers[:, 2] * d_scale,
                ]
            )
            self.coh_local_center_tree = cKDTree(
                np.ascontiguousarray(center_features),
                leafsize=int(self.cfg.kdtree_leafsize),
            )
            self.coh_local_center_tree_damage_weight = damage_weight
        query_features = np.column_stack(
            [
                delta[:, 0] * kt_scale,
                delta[:, 1] * kn_scale,
                target_damage * d_scale,
            ]
        )
        workers = self.coh_databases[0]._effective_workers(
            query_features.shape[0],
            self.cfg.kdtree_workers,
        )
        chart_neighbors = max(
            1,
            min(
                int(
                    getattr(
                        self.cfg,
                        "coh_kdtree_graph_chart_neighbors",
                        1,
                    )
                ),
                int(self.coh_local_centers.shape[0]),
            ),
        )
        distance, chart_index = self.coh_local_center_tree.query(
            np.ascontiguousarray(query_features),
            k=chart_neighbors,
            eps=float(self.cfg.kdtree_query_eps),
            workers=workers,
        )
        distance = np.asarray(distance, dtype=np.float64)
        chart_index = np.asarray(chart_index, dtype=np.int64)
        if distance.ndim == 1:
            distance = distance[:, None]
            chart_index = chart_index[:, None]
        centers = self.coh_local_centers[chart_index]
        stencils = self.coh_local_stencil_states[chart_index]
        chart_tangent = np.zeros(
            (delta.shape[0], chart_neighbors, 2, 2),
            dtype=np.float64,
        )
        for component in range(2):
            delta_component = (
                stencils[:, :, 1 + 2 * component, component]
                - stencils[:, :, 2 + 2 * component, component]
            )
            chart_tangent[:, :, :, component] = (
                stencils[:, :, 1 + 2 * component, 2:4]
                - stencils[:, :, 2 + 2 * component, 2:4]
            ) / delta_component[:, :, None]

        chart_traction = stencils[:, :, 0, 2:4] + np.einsum(
            "nkij,nkj->nki",
            chart_tangent,
            delta[:, None, :] - centers[:, :, :2],
        )
        chart_query = np.column_stack([delta, target_damage])
        chart_power = float(
            getattr(
                self.cfg,
                "coh_kdtree_graph_chart_weight_power",
                2.0,
            )
        )
        blended_traction, blended_tangent = _blend_local_affine_charts(
            chart_query,
            centers,
            chart_traction,
            chart_tangent,
            distance,
            np.diag([kt_scale, kn_scale, d_scale]),
            power=chart_power,
            active_dimensions=2,
        )
        metric = np.diag(
            [
                max(float(self.cfg.Safe_Modulus_Coh_t), 1.0e-12),
                max(float(self.cfg.Safe_Modulus_Coh_n), 1.0e-12),
            ]
        ).astype(np.float64)
        projected_delta, projected_traction = (
            _project_affine_material_graph(
                delta,
                trial_traction,
                metric,
                delta,
                blended_traction,
                blended_tangent,
                reference_metric_weight=reference_metric_weight,
            )
        )
        chart_weights = _local_chart_weights(
            distance,
            power=chart_power,
        )
        chart_damage = np.maximum(
            np.einsum("nk,nk->n", chart_weights, centers[:, :, 2]),
            damage_floor,
        )
        return (
            projected_delta,
            projected_traction,
            chart_damage,
            chart_index,
        )

    def predict_cohesive_local_affine(
        self,
        opening: np.ndarray,
        damage: np.ndarray,
        *,
        neighbors: int,
        damage_weight: float,
        chart_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reconstruct fixed-damage cohesive traction from history-slice data."""

        delta = self._as_batch64(opening, 2)
        fixed_damage = np.clip(
            np.asarray(damage, dtype=np.float64).reshape(-1), 0.0, 1.0
        )
        if delta.shape[0] != fixed_damage.size:
            raise ValueError(
                "opening and damage must contain the same number of samples."
            )
        traction = np.zeros_like(delta)
        tangent = np.zeros((delta.shape[0], 2, 2), dtype=np.float64)
        if delta.shape[0] == 0:
            return traction, tangent
        if not self.coh_databases:
            raise RuntimeError(
                "Cohesive history-slice databases are not initialized."
            )

        slice_grid = np.asarray(self.coh_slice_damage_grid, dtype=np.float64)
        upper = np.searchsorted(slice_grid, fixed_damage, side="left")
        upper = np.clip(upper, 0, slice_grid.size - 1)
        lower = np.clip(upper - 1, 0, slice_grid.size - 1)
        choose_upper = (
            np.abs(slice_grid[upper] - fixed_damage)
            <= np.abs(slice_grid[lower] - fixed_damage)
        )
        active_slices = np.where(choose_upper, upper, lower).astype(np.int64)
        kt_scale = np.sqrt(max(float(self.cfg.Safe_Modulus_Coh_t), 1.0e-12))
        kn_scale = np.sqrt(max(float(self.cfg.Safe_Modulus_Coh_n), 1.0e-12))
        d_scale = np.sqrt(max(float(damage_weight), 1.0e-12))

        if (
            bool(getattr(self.cfg, "kdtree_rebalance_use_local_stencils", True))
            and
            self.coh_local_centers is not None
            and self.coh_local_stencil_states is not None
        ):
            if (
                self.coh_local_center_tree is None
                or self.coh_local_center_tree_damage_weight
                != float(damage_weight)
            ):
                center_features = np.column_stack(
                    [
                        self.coh_local_centers[:, 0] * kt_scale,
                        self.coh_local_centers[:, 1] * kn_scale,
                        self.coh_local_centers[:, 2] * d_scale,
                    ]
                )
                self.coh_local_center_tree = cKDTree(
                    np.ascontiguousarray(center_features),
                    leafsize=int(self.cfg.kdtree_leafsize),
                )
                self.coh_local_center_tree_damage_weight = float(
                    damage_weight
                )
            query_features = np.column_stack(
                [
                    delta[:, 0] * kt_scale,
                    delta[:, 1] * kn_scale,
                    fixed_damage * d_scale,
                ]
            )
            workers = self.coh_databases[0]._effective_workers(
                query_features.shape[0], self.cfg.kdtree_workers
            )
            chart_neighbors = max(
                1,
                min(
                    int(
                        getattr(
                            self.cfg,
                            "kdtree_rebalance_chart_neighbors",
                            1,
                        )
                    ),
                    int(self.coh_local_centers.shape[0]),
                ),
            )
            if chart_indices is None:
                distance, center_index = self.coh_local_center_tree.query(
                    np.ascontiguousarray(query_features),
                    k=chart_neighbors,
                    eps=float(self.cfg.kdtree_query_eps),
                    workers=workers,
                )
                distance = np.asarray(distance, dtype=np.float64)
                center_index = np.asarray(center_index, dtype=np.int64)
                if distance.ndim == 1:
                    distance = distance[:, None]
                    center_index = center_index[:, None]
            else:
                center_index = np.asarray(
                    chart_indices, dtype=np.int64
                )
                if center_index.ndim == 1:
                    center_index = center_index[:, None]
                if center_index.shape[0] != delta.shape[0]:
                    raise ValueError(
                        "cohesive chart_indices must have one row per query."
                    )
                chart_neighbors = int(center_index.shape[1])
                center_features = np.column_stack(
                    [
                        self.coh_local_centers[:, 0] * kt_scale,
                        self.coh_local_centers[:, 1] * kn_scale,
                        self.coh_local_centers[:, 2] * d_scale,
                    ]
                )
                distance = np.linalg.norm(
                    query_features[:, None, :]
                    - center_features[center_index],
                    axis=2,
                )
            centers = self.coh_local_centers[center_index]
            stencils = self.coh_local_stencil_states[center_index]
            chart_tangent = np.zeros(
                (delta.shape[0], chart_neighbors, 2, 2),
                dtype=np.float64,
            )
            for component in range(2):
                delta_component = (
                    stencils[:, :, 1 + 2 * component, component]
                    - stencils[:, :, 2 + 2 * component, component]
                )
                chart_tangent[:, :, :, component] = (
                    stencils[:, :, 1 + 2 * component, 2:4]
                    - stencils[:, :, 2 + 2 * component, 2:4]
                ) / delta_component[:, :, None]
            chart_traction = stencils[:, :, 0, 2:4] + np.einsum(
                "nkij,nkj->nki",
                chart_tangent,
                delta[:, None, :] - centers[:, :, :2],
            )
            chart_query = np.column_stack([delta, fixed_damage])
            traction, tangent = _blend_local_affine_charts(
                chart_query,
                centers,
                chart_traction,
                chart_tangent,
                distance,
                np.diag([kt_scale, kn_scale, d_scale]),
                power=float(
                    getattr(
                        self.cfg,
                        "kdtree_rebalance_chart_weight_power",
                        2.0,
                    )
                ),
                active_dimensions=2,
            )
            return traction, tangent

        for slice_index in np.unique(active_slices):
            mask = active_slices == int(slice_index)
            database = self.coh_databases[int(slice_index)]
            tree = self.coh_local_rebalance_indices.get(int(slice_index))
            if tree is None:
                state_features = np.column_stack(
                    [
                        database.states[:, 0] * kt_scale,
                        database.states[:, 1] * kn_scale,
                        database.states[:, 4] * d_scale,
                    ]
                )
                tree = cKDTree(
                    np.ascontiguousarray(state_features),
                    leafsize=int(self.cfg.kdtree_leafsize),
                )
                self.coh_local_rebalance_indices[int(slice_index)] = tree

            query_features = np.column_stack(
                [
                    delta[mask, 0] * kt_scale,
                    delta[mask, 1] * kn_scale,
                    fixed_damage[mask] * d_scale,
                ]
            )
            k_eff = max(
                3, min(int(neighbors), int(database.states.shape[0]))
            )
            workers = database._effective_workers(
                query_features.shape[0], self.cfg.kdtree_workers
            )
            distance, indices = tree.query(
                np.ascontiguousarray(query_features),
                k=k_eff,
                eps=float(self.cfg.kdtree_query_eps),
                workers=workers,
            )
            distance = np.asarray(distance, dtype=np.float64)
            indices = np.asarray(indices, dtype=np.int64)
            if distance.ndim == 1:
                distance = distance[:, None]
                indices = indices[:, None]
            neighbor_states = database.states[indices]
            local_delta = delta[mask]
            design = np.concatenate(
                [
                    np.ones((local_delta.shape[0], k_eff, 1), dtype=np.float64),
                    neighbor_states[..., :2] - local_delta[:, None, :],
                ],
                axis=2,
            )
            bandwidth = np.maximum(distance[:, -1], 1.0e-12)
            weights = np.exp(-np.square(distance / bandwidth[:, None]))
            weighted_design = design * weights[..., None]
            normal = np.einsum(
                "nki,nkj->nij", design, weighted_design, optimize=True
            )
            rhs = np.einsum(
                "nki,nkp->nip",
                weighted_design,
                neighbor_states[..., 2:4],
                optimize=True,
            )
            normal += (
                np.eye(3, dtype=np.float64)[None, :, :]
                * (
                    1.0e-12
                    * np.maximum(
                        np.trace(normal, axis1=1, axis2=2) / 3.0,
                        1.0,
                    )
                )[:, None, None]
            )
            coefficients = np.linalg.solve(normal, rhs)
            local_traction = coefficients[:, 0, :]
            local_tangent = np.transpose(
                coefficients[:, 1:3, :], (0, 2, 1)
            )
            exact = distance[:, 0] <= 1.0e-12
            if np.any(exact):
                local_traction[exact] = neighbor_states[exact, 0, 2:4]
            traction[mask] = local_traction
            tangent[mask] = local_tangent
        return traction, tangent

    def predict_cohesive_frozen_secant_from_data(
        self,
        opening: np.ndarray,
        damage: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate file-identified frozen-damage cohesive secants."""

        delta = self._as_batch64(opening, 2)
        fixed_damage = np.clip(
            np.asarray(damage, dtype=np.float64).reshape(-1),
            0.0,
            1.0,
        )
        if delta.shape[0] != fixed_damage.size:
            raise ValueError(
                "opening and damage must contain the same number of samples."
            )
        tables = (
            self.coh_frozen_secant_damage,
            self.coh_frozen_secant_kt,
            self.coh_frozen_secant_kn,
            self.coh_frozen_secant_kp,
        )
        if any(value is None for value in tables):
            raise RuntimeError(
                "File-derived frozen cohesive secants are not initialized."
            )
        damage_grid = np.asarray(
            self.coh_frozen_secant_damage,
            dtype=np.float64,
        )
        kt = np.interp(
            fixed_damage,
            damage_grid,
            np.asarray(self.coh_frozen_secant_kt, dtype=np.float64),
        )
        kn = np.interp(
            fixed_damage,
            damage_grid,
            np.asarray(self.coh_frozen_secant_kn, dtype=np.float64),
        )
        kp = np.interp(
            fixed_damage,
            damage_grid,
            np.asarray(self.coh_frozen_secant_kp, dtype=np.float64),
        )
        normal_stiffness = np.where(delta[:, 1] >= 0.0, kn, kp)
        traction = np.column_stack(
            [
                kt * delta[:, 0],
                normal_stiffness * delta[:, 1],
            ]
        )
        tangent = np.zeros((delta.shape[0], 2, 2), dtype=np.float64)
        tangent[:, 0, 0] = kt
        tangent[:, 1, 1] = normal_stiffness
        return traction, tangent

    def _kinematic_nearest_cohesive_damage(
        self,
        database: MetricKDTree,
        opening: np.ndarray,
        slice_index: int,
    ) -> np.ndarray:
        """Read damage from the nearest observed opening in one history slice.

        The mechanical graph projection uses opening and traction together.
        Reusing that four-dimensional neighborhood for an irreversible
        transition can spuriously select a high-damage row merely because its
        degraded traction is closer to the equilibrium trial.  This lookup
        conditions the stored damage transition on opening and old-damage
        slice only; it evaluates no constitutive law.
        """

        delta = self._as_batch64(opening, 2)
        tree = self.coh_damage_kinematic_indices.get(int(slice_index))
        scale = np.sqrt(
            np.asarray(
                [
                    max(float(self.cfg.Safe_Modulus_Coh_t), 1.0e-12),
                    max(float(self.cfg.Safe_Modulus_Coh_n), 1.0e-12),
                ],
                dtype=np.float64,
            )
        )
        if tree is None:
            tree = cKDTree(
                np.ascontiguousarray(database.states[:, :2] * scale[None, :]),
                leafsize=int(self.cfg.kdtree_leafsize),
            )
            self.coh_damage_kinematic_indices[int(slice_index)] = tree
        workers = database._effective_workers(
            delta.shape[0],
            self.cfg.kdtree_workers,
        )
        _, index = tree.query(
            np.ascontiguousarray(delta * scale[None, :]),
            k=1,
            eps=float(self.cfg.kdtree_query_eps),
            workers=workers,
        )
        return np.asarray(
            database.states[np.asarray(index, dtype=np.int64), 4],
            dtype=np.float64,
        )

    def _kinematic_weighted_cohesive_damage(
        self,
        database: MetricKDTree,
        opening: np.ndarray,
        slice_index: int,
    ) -> np.ndarray:
        """Interpolate damage from opening-only neighbors in one history slice.

        This is the continuous counterpart of
        :meth:`_kinematic_nearest_cohesive_damage`.  It uses only stored
        database rows.  Inverse-square metric weights reproduce an exact
        observed opening and otherwise blend the configured number of nearest
        damage transitions, reducing hard nearest-row switching.
        """

        delta = self._as_batch64(opening, 2)
        tree = self.coh_damage_kinematic_indices.get(int(slice_index))
        scale = np.sqrt(
            np.asarray(
                [
                    max(float(self.cfg.Safe_Modulus_Coh_t), 1.0e-12),
                    max(float(self.cfg.Safe_Modulus_Coh_n), 1.0e-12),
                ],
                dtype=np.float64,
            )
        )
        if tree is None:
            tree = cKDTree(
                np.ascontiguousarray(database.states[:, :2] * scale[None, :]),
                leafsize=int(self.cfg.kdtree_leafsize),
            )
            self.coh_damage_kinematic_indices[int(slice_index)] = tree
        k_eff = max(
            1,
            min(
                int(getattr(self.cfg, "coh_damage_query_k", 1)),
                int(database.states.shape[0]),
            ),
        )
        workers = database._effective_workers(
            delta.shape[0],
            self.cfg.kdtree_workers,
        )
        distance, indices = tree.query(
            np.ascontiguousarray(delta * scale[None, :]),
            k=k_eff,
            eps=float(self.cfg.kdtree_query_eps),
            workers=workers,
        )
        distance = np.asarray(distance, dtype=np.float64)
        indices = np.asarray(indices, dtype=np.int64)
        if k_eff == 1 or distance.ndim == 1:
            return np.asarray(
                database.states[indices.reshape(-1), 4],
                dtype=np.float64,
            )

        exact = distance <= 1.0e-12
        weights = 1.0 / np.maximum(distance, 1.0e-12) ** 2
        exact_rows = np.any(exact, axis=1)
        if np.any(exact_rows):
            weights[exact_rows] = exact[exact_rows].astype(np.float64)
        weights /= np.maximum(
            np.sum(weights, axis=1, keepdims=True),
            1.0e-12,
        )
        return _aggregate_knn_damage(
            database.states[indices],
            weights,
            str(
                getattr(
                    self.cfg,
                    "coh_knn_damage_aggregation",
                    "weighted",
                )
            ),
            query_delta=delta,
            cfg=self.cfg,
            physics=getattr(self, "physics", None),
        )

    def select_cohesive_local_chart_indices(
        self,
        opening: np.ndarray,
        damage: np.ndarray,
        *,
        damage_weight: float,
    ) -> np.ndarray | None:
        """Select cohesive stencil charts to freeze during one Newton solve."""

        delta = self._as_batch64(opening, 2)
        fixed_damage = np.clip(
            np.asarray(damage, dtype=np.float64).reshape(-1), 0.0, 1.0
        )
        if delta.shape[0] != fixed_damage.size:
            raise ValueError(
                "opening and damage must contain the same number of samples."
            )
        if (
            not bool(
                getattr(
                    self.cfg,
                    "kdtree_rebalance_use_local_stencils",
                    True,
                )
            )
            or self.coh_local_centers is None
            or self.coh_local_stencil_states is None
        ):
            return None
        kt_scale = np.sqrt(
            max(float(self.cfg.Safe_Modulus_Coh_t), 1.0e-12)
        )
        kn_scale = np.sqrt(
            max(float(self.cfg.Safe_Modulus_Coh_n), 1.0e-12)
        )
        d_scale = np.sqrt(max(float(damage_weight), 1.0e-12))
        if (
            self.coh_local_center_tree is None
            or self.coh_local_center_tree_damage_weight
            != float(damage_weight)
        ):
            center_features = np.column_stack(
                [
                    self.coh_local_centers[:, 0] * kt_scale,
                    self.coh_local_centers[:, 1] * kn_scale,
                    self.coh_local_centers[:, 2] * d_scale,
                ]
            )
            self.coh_local_center_tree = cKDTree(
                np.ascontiguousarray(center_features),
                leafsize=int(self.cfg.kdtree_leafsize),
            )
            self.coh_local_center_tree_damage_weight = float(
                damage_weight
            )
        query_features = np.column_stack(
            [
                delta[:, 0] * kt_scale,
                delta[:, 1] * kn_scale,
                fixed_damage * d_scale,
            ]
        )
        chart_neighbors = max(
            1,
            min(
                int(
                    getattr(
                        self.cfg,
                        "kdtree_rebalance_chart_neighbors",
                        1,
                    )
                ),
                int(self.coh_local_centers.shape[0]),
            ),
        )
        workers = self.coh_databases[0]._effective_workers(
            query_features.shape[0], self.cfg.kdtree_workers
        )
        _, indices = self.coh_local_center_tree.query(
            np.ascontiguousarray(query_features),
            k=chart_neighbors,
            eps=float(self.cfg.kdtree_query_eps),
            workers=workers,
        )
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim == 1:
            indices = indices[:, None]
        return indices

    def _build_membrane_database(self) -> None:
        n_f11 = int(self.cfg.memb_db_f11_points) + 1
        n_f21 = int(self.cfg.memb_db_f21_points) + 1
        f11_vals = np.linspace(self.cfg.memb_db_f11_min, self.cfg.memb_db_f11_max, n_f11, dtype=np.float64)
        f21_vals = np.linspace(self.cfg.memb_db_f21_min, self.cfg.memb_db_f21_max, n_f21, dtype=np.float64)
        grid = np.meshgrid(f11_vals, f21_vals, indexing="ij")
        F_active = np.stack(grid, axis=-1).reshape(-1, 2)
        J = np.sqrt(F_active[:, 0] ** 2 + F_active[:, 1] ** 2)
        F_active = F_active[J > 1.0e-12]

        P_active = _membrane_oracle_batch(F_active, self.physics.membrane_mu, self.physics.membrane_lambda)
        states = np.concatenate([F_active, P_active], axis=1)
        # An even uniform grid over the historical ranges misses the exact
        # stress-free reference state. Append it explicitly so the KD material
        # graph cannot introduce artificial membrane prestress.
        identity = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        if not np.any(np.all(np.isclose(states, identity[0], rtol=0.0, atol=1.0e-14), axis=1)):
            states = np.vstack([states, identity])
        self.memb_db = MetricKDTree.build(states, states, _membrane_metric_matrix(self.cfg), self.cfg.kdtree_leafsize)

    def _build_cohesive_effective_database(self) -> None:
        delta = _cohesive_delta_grid_points(self.cfg, old_damage=0.0)
        
        trac_eff = _cohesive_elastic_effective(delta, self.physics)
        states = np.concatenate([delta, trac_eff], axis=1)
        self.coh_eff_db = MetricKDTree.build(states, states, _cohesive_metric_matrix(self.cfg), self.cfg.kdtree_leafsize)

    def _build_cohesive_history_slice_databases(self) -> None:
        source = str(getattr(self.cfg, "coh_history_database_source", "generated")).strip().lower()
        if source == "file":
            self._build_cohesive_history_slice_databases_from_path()
            return
        if source not in {"generated", "internal", ""}:
            raise ValueError(
                f"Unsupported coh_history_database_source={getattr(self.cfg, 'coh_history_database_source', None)!r}. "
                "Expected 'generated' or 'file'."
            )

        metric = _cohesive_damage_metric_matrix(self.cfg)
        damage_weight = _cohesive_damage_feature_weight(self.cfg)
        drive_weight = _cohesive_drive_feature_weight(self.cfg)
        history_delta_weight = _cohesive_history_delta_feature_weight(self.cfg)
        if history_delta_weight > 0.0:
            raise ValueError(
                "coh_projected_history_delta_metric_weight requires "
                "coh_history_database_source='file' with prev_delta_t/prev_delta_n columns. "
                "The generated cohesive grid has no trajectory history."
            )
        
        self.coh_databases = []
        self.coh_slice_damage_grid = self.coh_damage_grid
        self.coh_slice_damage_indices = np.arange(self.coh_damage_grid.size, dtype=np.int64)
        base_delta = _cohesive_delta_grid_points(self.cfg, old_damage=None)
        base_trac_eff = _cohesive_elastic_effective(base_delta, self.physics)
        zero_delta = base_delta
        zero_trac_eff = base_trac_eff
        if bool(self.cfg.coh_db_d0_refine_enabled):
            zero_delta = _cohesive_delta_grid_points(self.cfg, old_damage=0.0)
            if zero_delta.shape != base_delta.shape or not np.array_equal(zero_delta, base_delta):
                zero_trac_eff = _cohesive_elastic_effective(zero_delta, self.physics)
        for old_damage in self.coh_damage_grid:
            if abs(float(old_damage)) <= 1.0e-14:
                delta = zero_delta
                trac_eff = zero_trac_eff
            elif _cohesive_local_refine_enabled_for_damage(self.cfg, float(old_damage)):
                delta = _cohesive_delta_grid_points(self.cfg, old_damage=float(old_damage))
                trac_eff = _cohesive_elastic_effective(delta, self.physics)
            else:
                delta = base_delta
                trac_eff = base_trac_eff
            old_d = np.full(delta.shape[0], float(old_damage), dtype=np.float64)
            d_new, psi, _ = _cohesive_damage_update_batch(delta, old_d, self.cfg, self.physics, self.coh_damage_grid)
            
            scale_old = _cohesive_damage_scales_cfg(delta, old_d, self.cfg)
            query_features = np.concatenate([delta, scale_old * trac_eff], axis=1)
            if damage_weight > 0.0:
                query_features = np.column_stack([query_features, d_new])
            if drive_weight > 0.0:
                query_features = np.column_stack([query_features, _cohesive_drive_feature(delta, self.cfg, self.physics)])
            if history_delta_weight > 0.0:
                query_features = np.column_stack([query_features, delta])
            
            trac_star = _cohesive_physical_from_effective_cfg(trac_eff, d_new, delta, self.cfg)
            states = np.column_stack([delta, trac_star, d_new])
            self.coh_databases.append(MetricKDTree.build(query_features, states, metric, self.cfg.kdtree_leafsize))

    def _cohesive_history_path(self) -> Path:
        if not self.cfg.coh_history_data_path:
            raise ValueError("coh_history_database_source='file' requires coh_history_data_path.")
        path = Path(str(self.cfg.coh_history_data_path)).expanduser()
        if not path.is_absolute():
            path = Path(self.cfg.source_root) / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"coh_history_data_path does not exist: {path}")
        return path

    def _load_cohesive_history_rows(self, path: Path) -> np.ndarray:
        required = (
            "old_damage_index",
            "old_damage",
            "delta_t",
            "delta_n",
            "traction_t",
            "traction_n",
            "damage",
        )
        optional = ("prev_delta_t", "prev_delta_n", "path_position")
        if path.suffix.lower() == ".npz":
            with np.load(path) as data:
                if "rows" in data:
                    rows = np.asarray(data["rows"], dtype=np.float64)
                else:
                    missing = [name for name in required if name not in data]
                    if missing:
                        raise ValueError(f"coh_history_data_path missing arrays {missing}: {path}")
                    columns = list(required) + [name for name in optional if name in data]
                    rows = np.column_stack([np.asarray(data[name], dtype=np.float64) for name in columns])
        else:
            meta_path = path.with_suffix(".json")
            has_meta_columns = False
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    has_meta_columns = list(meta.get("columns", []))[: len(required)] == list(required)
                except Exception:
                    has_meta_columns = False
            if has_meta_columns:
                rows = np.loadtxt(path, dtype=np.float64)
            else:
                try:
                    data = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
                    if data.dtype.names:
                        data = np.atleast_1d(data)
                        names = set(data.dtype.names or ())
                        missing = [name for name in required if name not in names]
                        if missing:
                            raise ValueError(f"coh_history_data_path missing columns {missing}: {path}")
                        columns = list(required) + [name for name in optional if name in names]
                        rows = np.column_stack([np.asarray(data[name], dtype=np.float64) for name in columns])
                    else:
                        rows = np.asarray(data, dtype=np.float64)
                except Exception:
                    rows = np.loadtxt(path, dtype=np.float64)
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        if rows.ndim != 2 or rows.shape[1] < len(required):
            raise ValueError(f"coh_history_data_path rows must have at least 7 columns, got {rows.shape}: {path}")
        finite = np.all(np.isfinite(rows), axis=1)
        rows = rows[finite]
        if rows.size == 0:
            raise ValueError(f"coh_history_data_path has no finite rows: {path}")
        return rows

    def _build_cohesive_history_slice_databases_from_path(self) -> None:
        path = self._cohesive_history_path()
        rows = self._load_cohesive_history_rows(path)
        if path.suffix.lower() == ".npz":
            with np.load(path) as data:
                if (
                    "local_centers" in data
                    and "local_stencil_states" in data
                ):
                    centers = np.asarray(
                        data["local_centers"], dtype=np.float64
                    )
                    stencils = np.asarray(
                        data["local_stencil_states"], dtype=np.float64
                    )
                    if (
                        centers.ndim != 2
                        or centers.shape[1] != 3
                        or stencils.ndim != 3
                        or stencils.shape[0] != centers.shape[0]
                        or stencils.shape[1:] != (5, 5)
                    ):
                        raise ValueError(
                            "Cohesive local stencil arrays must have shapes "
                            f"(n, 3) and (n, 5, 5), got {centers.shape} and "
                            f"{stencils.shape}: {path}"
                        )
                    self.coh_local_centers = centers
                    self.coh_local_stencil_states = stencils
        metric = _cohesive_damage_metric_matrix(self.cfg)
        damage_weight = _cohesive_damage_feature_weight(self.cfg)
        drive_weight = _cohesive_drive_feature_weight(self.cfg)
        history_delta_weight = _cohesive_history_delta_feature_weight(self.cfg)

        old_idx = np.rint(rows[:, 0]).astype(np.int64)
        old_d = rows[:, 1]
        valid = (
            (old_idx >= 0)
            & (old_idx < self.coh_damage_grid.size)
            & (old_d >= -1.0e-12)
            & (old_d <= 1.0 + 1.0e-12)
        )
        rows = rows[valid]
        old_idx = old_idx[valid]
        if rows.size == 0:
            raise ValueError(f"coh_history_data_path has no valid damage-slice rows: {path}")
        if (
            str(
                getattr(
                    self.cfg,
                    "kdtree_rebalance_cohesive_response_mode",
                    "local_regression",
                )
            ).strip().lower()
            == "frozen_secant_data"
        ):
            (
                self.coh_frozen_secant_damage,
                self.coh_frozen_secant_kt,
                self.coh_frozen_secant_kn,
                self.coh_frozen_secant_kp,
            ) = _frozen_secant_tables_from_history_rows(
                rows,
                self.coh_damage_grid,
            )

        order = np.argsort(old_idx, kind="stable")
        rows = rows[order]
        old_idx = old_idx[order]
        unique_idx, starts = np.unique(old_idx, return_index=True)
        ends = np.r_[starts[1:], old_idx.size]

        self.coh_databases = []
        self.coh_slice_damage_indices = unique_idx.astype(np.int64)
        self.coh_slice_damage_grid = self.coh_damage_grid[self.coh_slice_damage_indices]
        for damage_index, start, end in zip(unique_idx, starts, ends):
            chunk = rows[start:end]
            delta = np.ascontiguousarray(chunk[:, 2:4], dtype=np.float64)
            states_damage = np.maximum(chunk[:, 6], chunk[:, 1])
            states_damage = np.clip(states_damage, 0.0, 1.0)
            states = np.column_stack([delta, chunk[:, 4:6], states_damage])

            traction_feature_mode = str(
                getattr(
                    self.cfg,
                    "coh_history_feature_traction_mode",
                    "old_damage_predictor",
                )
            ).strip().lower()
            if traction_feature_mode == "stored":
                # A strict file-backed material graph is indexed by the
                # measured/stored state itself.  No cohesive constitutive law
                # is evaluated while building the online search structure.
                feature_traction = np.ascontiguousarray(
                    chunk[:, 4:6],
                    dtype=np.float64,
                )
            elif traction_feature_mode == "old_damage_predictor":
                # Backward-compatible transition-predictor indexing.  This
                # reconstructs the pre-update traction from the configured
                # law and is intentionally rejected by strict_model_free.
                old_d_slice = np.clip(chunk[:, 1], 0.0, 1.0)
                trac_eff = _cohesive_elastic_effective(delta, self.physics)
                scale_old = _cohesive_damage_scales_cfg(
                    delta,
                    old_d_slice,
                    self.cfg,
                )
                feature_traction = scale_old * trac_eff
            else:
                raise ValueError(
                    "Unsupported coh_history_feature_traction_mode="
                    f"{traction_feature_mode!r}."
                )
            query_features = np.concatenate(
                [delta, feature_traction],
                axis=1,
            )
            if damage_weight > 0.0:
                query_features = np.column_stack([query_features, states_damage])
            if drive_weight > 0.0:
                query_features = np.column_stack([query_features, _cohesive_drive_feature(delta, self.cfg, self.physics)])
            if history_delta_weight > 0.0:
                if chunk.shape[1] < 9:
                    raise ValueError(
                        "coh_projected_history_delta_metric_weight requires file-backed cohesive rows "
                        "with prev_delta_t and prev_delta_n columns."
                    )
                previous_delta = np.ascontiguousarray(chunk[:, 7:9], dtype=np.float64)
                query_features = np.column_stack([query_features, previous_delta])
            self.coh_databases.append(MetricKDTree.build(query_features, states, metric, self.cfg.kdtree_leafsize))

        if not self.coh_databases:
            raise ValueError(f"coh_history_data_path did not build any cohesive KDTree slices: {path}")

    def _as_batch64(self, data: np.ndarray, width: int) -> np.ndarray:
        arr = np.asarray(data, dtype=np.float64)
        if arr.size == 0:
            return np.zeros((0, width), dtype=np.float64)
        if arr.shape[-1] != width:
            raise ValueError(f"Expected last dimension width={width}, got shape={arr.shape}.")
        return np.ascontiguousarray(arr.reshape(-1, width))

    def _analytic_projection_options(self) -> dict[str, int | float]:
        return {
            "max_iter": int(getattr(self.cfg, "analytic_projection_max_iter", 12)),
            "tolerance": float(getattr(self.cfg, "analytic_projection_tol", 1.0e-10)),
            "fd_eps": float(getattr(self.cfg, "analytic_projection_fd_eps", 1.0e-6)),
            "line_search_steps": int(getattr(self.cfg, "analytic_projection_line_search_steps", 8)),
        }

    def _project_bulk_analytic_side(self, query: np.ndarray, side: str) -> np.ndarray:
        if query.shape[0] == 0:
            return np.zeros((0, 8), dtype=np.float64)
        e_mod, nu, safe_modulus = self._bulk_material_values(side)
        metric = _bulk_metric_matrix_from(
            nu,
            safe_modulus,
            str(getattr(self.cfg, "bulk_metric_mode", "full_f")),
            float(getattr(self.cfg, "bulk_metric_skew_factor", 1.0)),
        )
        law = str(self.cfg.bulk_kdtree_law).lower()

        def validity(f_value: np.ndarray) -> np.ndarray:
            return f_value[:, 0] * f_value[:, 3] - f_value[:, 1] * f_value[:, 2] > 1.0e-8

        def response(f_value: np.ndarray) -> np.ndarray:
            valid = validity(f_value)
            safe_f = np.asarray(f_value, dtype=np.float64).copy()
            if not np.all(valid):
                safe_f[~valid] = np.asarray([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
            out = _bulk_pk_response_batch(safe_f, e_mod, nu, law)
            if not np.all(valid):
                out[~valid] = 1.0e20
            return out

        f_star, p_star = _project_analytic_material_graph(
            query[:, :4],
            query[:, 4:8],
            metric,
            response,
            validity=validity,
            **self._analytic_projection_options(),
        )
        return np.concatenate([f_star, p_star], axis=1)

    def _project_bulk_local_affine_side(
        self,
        query: np.ndarray,
        side: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project bulk trial pairs onto stored local affine data charts."""

        if query.shape[0] == 0:
            return (
                np.zeros((0, 8), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
            )
        local_tree = getattr(self, f"bulk_local_center_tree_{side}")
        transform = getattr(self, f"bulk_local_center_transform_{side}")
        centers_all = getattr(self, f"bulk_local_centers_{side}")
        stencils_all = getattr(
            self,
            f"bulk_local_stencil_states_{side}",
        )
        database = getattr(self, f"bulk_db_{side}")
        if (
            local_tree is None
            or transform is None
            or centers_all is None
            or stencils_all is None
            or database is None
        ):
            raise RuntimeError(
                "bulk_kdtree_graph_projection='local_affine' requires "
                f"file-backed {side} bulk data with local stencil arrays."
            )

        deformation_query = np.asarray(query[:, :4], dtype=np.float64)
        stress_query = np.asarray(query[:, 4:8], dtype=np.float64)
        chart_neighbors = max(
            1,
            min(
                int(
                    getattr(
                        self.cfg,
                        "bulk_kdtree_graph_chart_neighbors",
                        1,
                    )
                ),
                int(centers_all.shape[0]),
            ),
        )
        workers = database._effective_workers(
            deformation_query.shape[0],
            self.cfg.kdtree_workers,
        )
        distance, chart_index = local_tree.query(
            np.ascontiguousarray(deformation_query @ transform),
            k=chart_neighbors,
            eps=float(self.cfg.kdtree_query_eps),
            workers=workers,
        )
        distance = np.asarray(distance, dtype=np.float64)
        chart_index = np.asarray(chart_index, dtype=np.int64)
        if distance.ndim == 1:
            distance = distance[:, None]
            chart_index = chart_index[:, None]
        centers = centers_all[chart_index]
        stencils = stencils_all[chart_index]
        chart_tangent = np.zeros(
            (deformation_query.shape[0], chart_neighbors, 4, 4),
            dtype=np.float64,
        )
        for component in range(4):
            delta_component = (
                stencils[:, :, 1 + 2 * component, component]
                - stencils[:, :, 2 + 2 * component, component]
            )
            chart_tangent[:, :, :, component] = (
                stencils[:, :, 1 + 2 * component, 4:8]
                - stencils[:, :, 2 + 2 * component, 4:8]
            ) / delta_component[:, :, None]
        chart_stress = stencils[:, :, 0, 4:8] + np.einsum(
            "nkij,nkj->nki",
            chart_tangent,
            deformation_query[:, None, :] - centers,
        )
        power = float(
            getattr(
                self.cfg,
                "bulk_kdtree_graph_chart_weight_power",
                2.0,
            )
        )
        blended_stress, blended_tangent = _blend_local_affine_charts(
            deformation_query,
            centers,
            chart_stress,
            chart_tangent,
            distance,
            transform,
            power=power,
            active_dimensions=4,
        )
        _, nu, safe_modulus = self._bulk_material_values(side)
        metric = _bulk_metric_matrix_from(
            nu,
            safe_modulus,
            str(getattr(self.cfg, "bulk_metric_mode", "full_f")),
            float(getattr(self.cfg, "bulk_metric_skew_factor", 1.0)),
        )
        projected_f, projected_p = _project_affine_material_graph(
            deformation_query,
            stress_query,
            metric,
            deformation_query,
            blended_stress,
            blended_tangent,
        )

        determinant = (
            projected_f[:, 0] * projected_f[:, 3]
            - projected_f[:, 1] * projected_f[:, 2]
        )
        invalid = (~np.all(np.isfinite(projected_f), axis=1)) | (
            determinant <= 1.0e-8
        )
        if np.any(invalid):
            accepted = ~invalid
            alpha = np.ones(projected_f.shape[0], dtype=np.float64)
            safe_f = deformation_query.copy()
            for _ in range(12):
                candidate = deformation_query + alpha[:, None] * (
                    projected_f - deformation_query
                )
                candidate_det = (
                    candidate[:, 0] * candidate[:, 3]
                    - candidate[:, 1] * candidate[:, 2]
                )
                take = (
                    (~accepted)
                    & np.all(np.isfinite(candidate), axis=1)
                    & (candidate_det > 1.0e-8)
                )
                if np.any(take):
                    safe_f[take] = candidate[take]
                    accepted[take] = True
                if np.all(accepted):
                    break
                alpha[~accepted] *= 0.5
            projected_f[invalid] = safe_f[invalid]
            projected_p[invalid] = blended_stress[invalid] + np.einsum(
                "nij,nj->ni",
                blended_tangent[invalid],
                projected_f[invalid] - deformation_query[invalid],
            )

        chart_hash = np.bitwise_xor.reduce(
            chart_index
            * (
                np.arange(
                    1,
                    chart_index.shape[1] + 1,
                    dtype=np.int64,
                )[None, :]
                * np.int64(1_000_003)
            ),
            axis=1,
        )
        trust_radius = getattr(
            self.cfg,
            "bulk_kdtree_graph_trust_radius",
            None,
        )
        fallback_mask = np.zeros(
            deformation_query.shape[0],
            dtype=bool,
        )
        if trust_radius is not None:
            fallback_mask = distance[:, 0] > float(trust_radius)
            if np.any(fallback_mask):
                fallback_state, fallback_index = (
                    database.query_weighted_with_idx(
                        query[fallback_mask],
                        self.cfg.bulk_query_k,
                        workers=self.cfg.kdtree_workers,
                        query_eps=self.cfg.kdtree_query_eps,
                        cache_tol=0.0,
                    )
                )
                fallback_policy = str(
                    getattr(
                        self.cfg,
                        "bulk_kdtree_graph_trust_fallback_state_policy",
                        "full_state",
                    )
                ).strip().lower()
                if fallback_policy == "stress_only":
                    fallback_state = np.asarray(
                        fallback_state,
                        dtype=np.float64,
                    ).copy()
                    fallback_state[:, :4] = query[fallback_mask, :4]
                elif fallback_policy == "relaxed":
                    relaxation = float(
                        getattr(
                            self.cfg,
                            "bulk_kdtree_f_relaxation",
                            1.0,
                        )
                    )
                    if not 0.0 <= relaxation <= 1.0:
                        raise ValueError(
                            "bulk_kdtree_f_relaxation must lie in [0, 1] "
                            "for trust-region relaxed fallback."
                        )
                    fallback_state = np.asarray(
                        fallback_state,
                        dtype=np.float64,
                    ).copy()
                    fallback_state[:, :4] = (
                        query[fallback_mask, :4]
                        + relaxation
                        * (
                            fallback_state[:, :4]
                            - query[fallback_mask, :4]
                        )
                    )
                elif fallback_policy != "full_state":
                    raise ValueError(
                        "Unsupported bulk local-chart trust fallback policy "
                        f"{fallback_policy!r}."
                    )
                projected_f[fallback_mask] = fallback_state[:, :4]
                projected_p[fallback_mask] = fallback_state[:, 4:8]
                chart_hash[fallback_mask] = fallback_index
        setattr(
            self,
            f"bulk_local_fallback_mask_{side}",
            fallback_mask,
        )
        setattr(
            self,
            f"bulk_local_nearest_center_distance_{side}",
            distance[:, 0].copy(),
        )
        return np.concatenate([projected_f, projected_p], axis=1), chart_hash

    def _project_bulk_local_regression_side(
        self,
        query: np.ndarray,
        side: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project onto a local affine graph fitted only from database rows.

        Unlike ``local_affine``, this mode does not require trajectory-centred
        derivative stencils.  Stress and tangent are reconstructed from the
        nearest file-backed deformation/stress pairs, after which the full
        phase-space query is projected onto that frozen local chart.
        """

        if query.shape[0] == 0:
            return (
                np.zeros((0, 8), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
            )
        deformation_query = np.asarray(query[:, :4], dtype=np.float64)
        stress_query = np.asarray(query[:, 4:8], dtype=np.float64)
        chart_stress, chart_tangent = self.predict_bulk_local_affine(
            deformation_query,
            side,
            neighbors=int(
                getattr(
                    self.cfg,
                    "bulk_kdtree_graph_regression_neighbors",
                    32,
                )
            ),
        )
        _, nu, safe_modulus = self._bulk_material_values(side)
        metric = _bulk_metric_matrix_from(
            nu,
            safe_modulus,
            str(getattr(self.cfg, "bulk_metric_mode", "full_f")),
            float(getattr(self.cfg, "bulk_metric_skew_factor", 1.0)),
        )
        projected_f, projected_p = _project_affine_material_graph(
            deformation_query,
            stress_query,
            metric,
            deformation_query,
            chart_stress,
            chart_tangent,
        )

        determinant = (
            projected_f[:, 0] * projected_f[:, 3]
            - projected_f[:, 1] * projected_f[:, 2]
        )
        invalid = (~np.all(np.isfinite(projected_f), axis=1)) | (
            determinant <= 1.0e-8
        )
        database = getattr(self, f"bulk_db_{side}")
        if database is None:
            raise RuntimeError(
                f"Bulk database is not initialized for side={side!r}."
            )
        if np.any(invalid):
            fallback, _ = database.query_weighted_with_idx(
                query[invalid],
                self.cfg.bulk_query_k,
                workers=self.cfg.kdtree_workers,
                query_eps=self.cfg.kdtree_query_eps,
                cache_tol=0.0,
            )
            projected_f[invalid] = fallback[:, :4]
            projected_p[invalid] = fallback[:, 4:8]

        if getattr(self, f"bulk_kinematic_tree_{side}") is None:
            self._build_bulk_kinematic_indices()
        tree = getattr(self, f"bulk_kinematic_tree_{side}")
        transform = getattr(self, f"bulk_kinematic_transform_{side}")
        if tree is None or transform is None:
            raise RuntimeError(
                f"Bulk kinematic index is not initialized for side={side!r}."
            )
        workers = database._effective_workers(
            deformation_query.shape[0],
            self.cfg.kdtree_workers,
        )
        _, chart_index = tree.query(
            np.ascontiguousarray(deformation_query @ transform),
            k=1,
            eps=float(self.cfg.kdtree_query_eps),
            workers=workers,
        )
        return (
            np.concatenate([projected_f, projected_p], axis=1),
            np.asarray(chart_index, dtype=np.int64),
        )

    def _apply_bulk_kdtree_state_policy(self, query: np.ndarray, projected: np.ndarray) -> np.ndarray:
        mode = str(getattr(self.cfg, "bulk_kdtree_state_policy", "full_state")).lower()
        if mode in {"full_state", "state", "default", "off"}:
            return projected
        if mode in {"stress_only", "query_f", "query_deformation", "query_deformation_gradient"}:
            out = np.array(projected, dtype=np.float64, copy=True)
            out[:, :4] = query[:, :4]
            return out
        if mode in {"relaxed", "relaxed_f", "blend", "f_blend"}:
            relaxation = float(getattr(self.cfg, "bulk_kdtree_f_relaxation", 1.0))
            if not np.isfinite(relaxation):
                raise ValueError("bulk_kdtree_f_relaxation must be finite.")
            out = np.array(projected, dtype=np.float64, copy=True)
            out[:, :4] = query[:, :4] + relaxation * (projected[:, :4] - query[:, :4])
            return out
        raise ValueError(f"Unsupported bulk_kdtree_state_policy={mode!r}.")

    def predict_bulk_pair(
        self,
        strong_data: np.ndarray,
        weak_data: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        strong = self._as_batch64(strong_data, 8)
        weak = self._as_batch64(weak_data, 8)
        mode = str(self.cfg.bulk_projection_mode).strip().lower()

        if mode == "analytic":
            strong_projected = self._project_bulk_analytic_side(strong, "strong")
            weak_projected = self._project_bulk_analytic_side(weak, "weak")
            return (
                strong_projected,
                weak_projected,
                np.zeros(strong.shape[0], dtype=np.int64),
                np.zeros(weak.shape[0], dtype=np.int64),
            )

        if mode in {"analytic_strong_kdtree_weak", "hybrid_weak", "strong_analytic_weak_kdtree"}:
            if self.bulk_db_weak is None:
                raise RuntimeError("Weak bulk KDTree database is not initialized.")
            e_s, nu_s, _ = self._bulk_material_values("strong")
            F_s = strong[:, :4]
            P_s = _bulk_pk_response_batch(F_s, e_s, nu_s, str(self.cfg.bulk_kdtree_law))
            weak_res, weak_idx = self.bulk_db_weak.query_weighted_with_idx(
                weak,
                self.cfg.bulk_query_k,
                workers=self.cfg.kdtree_workers,
                query_eps=self.cfg.kdtree_query_eps,
                cache_tol=self.cfg.kdtree_cache_tol,
            )
            weak_res = self._apply_bulk_kdtree_state_policy(weak, weak_res)
            return (
                np.concatenate([F_s, P_s], axis=1),
                weak_res,
                np.zeros(strong.shape[0], dtype=np.int64),
                weak_idx,
            )

        if self.bulk_db_strong is None or self.bulk_db_weak is None:
            raise RuntimeError("Bulk KDTree database is not initialized.")

        graph_projection = str(
            getattr(
                self.cfg,
                "bulk_kdtree_graph_projection",
                "nearest",
            )
        ).strip().lower()
        if graph_projection == "local_affine":
            strong_res, strong_idx = self._project_bulk_local_affine_side(
                strong,
                "strong",
            )
            weak_res, weak_idx = self._project_bulk_local_affine_side(
                weak,
                "weak",
            )
            return strong_res, weak_res, strong_idx, weak_idx
        if graph_projection == "local_regression":
            strong_res, strong_idx = (
                self._project_bulk_local_regression_side(
                    strong,
                    "strong",
                )
            )
            weak_res, weak_idx = (
                self._project_bulk_local_regression_side(
                    weak,
                    "weak",
                )
            )
            return strong_res, weak_res, strong_idx, weak_idx
        if graph_projection != "nearest":
            raise ValueError(
                "Unsupported bulk_kdtree_graph_projection="
                f"{graph_projection!r}."
            )

        if self.bulk_db_strong is self.bulk_db_weak:
            merged = np.concatenate([strong, weak], axis=0)
            merged_res, merged_idx = self.bulk_db_strong.query_weighted_with_idx(
                merged,
                self.cfg.bulk_query_k,
                workers=self.cfg.kdtree_workers,
                query_eps=self.cfg.kdtree_query_eps,
                cache_tol=self.cfg.kdtree_cache_tol,
            )
            merged_res = self._apply_bulk_kdtree_state_policy(merged, merged_res)
            split = strong.shape[0]
            return (
                merged_res[:split],
                merged_res[split:],
                merged_idx[:split],
                merged_idx[split:],
            )

        strong_res, strong_idx = self.bulk_db_strong.query_weighted_with_idx(
            strong,
            self.cfg.bulk_query_k,
            workers=self.cfg.kdtree_workers,
            query_eps=self.cfg.kdtree_query_eps,
            cache_tol=self.cfg.kdtree_cache_tol,
        )
        weak_res, weak_idx = self.bulk_db_weak.query_weighted_with_idx(
            weak,
            self.cfg.bulk_query_k,
            workers=self.cfg.kdtree_workers,
            query_eps=self.cfg.kdtree_query_eps,
            cache_tol=self.cfg.kdtree_cache_tol,
        )
        strong_res = self._apply_bulk_kdtree_state_policy(strong, strong_res)
        weak_res = self._apply_bulk_kdtree_state_policy(weak, weak_res)
        return strong_res, weak_res, strong_idx, weak_idx

        if str(self.cfg.bulk_projection_mode).lower() == "analytic":
            merged = np.concatenate([strong, weak], axis=0)
            F = merged[:, :4]
            if str(self.cfg.bulk_kdtree_law).lower() == "neo_hookean_abaqus":
                P = _bulk_pk_neo_hookean_abaqus_batch(F, self.cfg.E_mod, self.cfg.nu)
            else:
                mu, lam = _bulk_lame(self.cfg.E_mod, self.cfg.nu)
                P = _bulk_pk_neo_hookean_batch(F, mu, lam)
            merged_res = np.concatenate([F, P], axis=1)
            # Analytic mode: no discrete idx — return zeros so the idx-equality
            # check in solver always reports "converged" (analytic is bit-exact).
            zero_idx = np.zeros(merged.shape[0], dtype=np.int64)
            return (
                merged_res[: strong.shape[0]],
                merged_res[strong.shape[0]:],
                zero_idx[: strong.shape[0]],
                zero_idx[strong.shape[0]:],
            )

        if self.bulk_db is None:
            raise RuntimeError("Bulk KDTree database is not initialized.")

        merged = np.concatenate([strong, weak], axis=0)
        merged_res, merged_idx = self.bulk_db.query_weighted_with_idx(
            merged,
            self.cfg.bulk_query_k,
            workers=self.cfg.kdtree_workers,
            query_eps=self.cfg.kdtree_query_eps,
            cache_tol=self.cfg.kdtree_cache_tol,
        )
        return (
            merged_res[: strong.shape[0]],
            merged_res[strong.shape[0]:],
            merged_idx[: strong.shape[0]],
            merged_idx[strong.shape[0]:],
        )

    def predict_cohesive_batch(
        self,
        delta_trial: np.ndarray,
        d_old: np.ndarray,
        delta_history: np.ndarray | None = None,
        traction_trial: np.ndarray | None = None,
        reference_metric_weight: float | np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project cohesive states with an optional query-dependent metric.

        ``reference_metric_weight`` may be a positive scalar or one value per
        flattened cohesive sample.  For a sample weight ``w``, the opening
        part of the graph metric is multiplied by ``w`` and the traction part
        is divided by ``w``.  Analytic projection uses the weighted objective
        directly.  KDTree projection uses an exact bounded-ball search followed
        by dynamic-distance re-ranking.
        """
        delta = self._as_batch64(delta_trial, 2)
        old_damage = np.asarray(d_old, dtype=np.float64).reshape(-1)
        reference_weights = _reference_metric_weight_array(
            reference_metric_weight,
            delta.shape[0],
        )
        traction_mode = str(
            getattr(self.cfg, "coh_history_query_traction_mode", "dd_trial")
        ).strip().lower()
        if traction_mode == "legacy_constitutive" or traction_trial is None:
            if _cohesive_uses_series_failure_plane(self.cfg):
                traction_query, _, _ = _cohesive_series_split_from_damage(
                    delta,
                    old_damage,
                    self.cfg,
                )
            else:
                traction_query = _cohesive_physical_from_effective_cfg(
                    _cohesive_elastic_effective(delta, self.physics),
                    old_damage,
                    delta,
                    self.cfg,
                )
        elif traction_mode == "dd_trial":
            traction_query = self._as_batch64(traction_trial, 2)
            if traction_query.shape[0] != delta.shape[0]:
                raise ValueError(
                    "traction_trial must have the same flattened length as delta_trial, "
                    f"got {traction_query.shape[0]} and {delta.shape[0]}."
                )
        else:
            raise ValueError(
                "Unsupported coh_history_query_traction_mode="
                f"{getattr(self.cfg, 'coh_history_query_traction_mode', None)!r}."
            )
        history_delta_weight = _cohesive_history_delta_feature_weight(self.cfg)
        if history_delta_weight > 0.0:
            if delta_history is None:
                raise ValueError(
                    "coh_projected_history_delta_metric_weight requires delta_history "
                    "from the previous committed cohesive opening."
                )
            else:
                history_delta = self._as_batch64(delta_history, 2)
                if history_delta.shape[0] != delta.shape[0]:
                    raise ValueError(
                        "delta_history must have the same flattened length as delta_trial, "
                        f"got {history_delta.shape[0]} and {delta.shape[0]}."
                    )
        else:
            history_delta = None
        n = delta.shape[0]
        zero_idx = np.zeros(n, dtype=np.int64)

        if str(self.cfg.coh_projection_mode).lower() == "analytic":
            metric = np.diag(
                [
                    max(float(self.cfg.Safe_Modulus_Coh_t), 1.0e-12),
                    max(float(self.cfg.Safe_Modulus_Coh_n), 1.0e-12),
                ]
            ).astype(np.float64)

            if not self.cfg.damage_enabled:
                response = lambda value: _cohesive_elastic_effective(value, self.physics)
            else:
                def response(value: np.ndarray) -> np.ndarray:
                    traction, _ = _cohesive_physical_response_batch(
                        value,
                        old_damage,
                        self.cfg,
                        self.physics,
                        self.coh_damage_grid,
                    )
                    return traction

            delta_star, trac_star = _project_analytic_material_graph(
                delta,
                traction_query,
                metric,
                response,
                reference_metric_weight=reference_weights,
                **self._analytic_projection_options(),
            )
            if not self.cfg.damage_enabled:
                return delta_star, trac_star, old_damage, zero_idx
            trac_star, d_new = _cohesive_physical_response_batch(
                delta_star,
                old_damage,
                self.cfg,
                self.physics,
                self.coh_damage_grid,
            )
            return delta_star, trac_star, np.maximum(d_new, old_damage), zero_idx

        if not self.cfg.damage_enabled:
            query = np.concatenate([delta, traction_query], axis=1)
            if reference_weights.size and not np.all(reference_weights == 1.0):
                states, idx, _, _, _ = (
                    self.coh_eff_db.query_dynamic_metric_neighbors_with_idx_dist(
                        query,
                        self.cfg.coh_history_query_k,
                        reference_weights,
                        kinematic_dimensions=2,
                        force_dimensions=2,
                        workers=self.cfg.kdtree_workers,
                        query_eps=self.cfg.kdtree_query_eps,
                    )
                )
            else:
                states, idx = self.coh_eff_db.query_weighted_with_idx(
                    query,
                    self.cfg.coh_history_query_k,
                    workers=self.cfg.kdtree_workers,
                    query_eps=self.cfg.kdtree_query_eps,
                    cache_tol=self.cfg.kdtree_cache_tol,
                )
            return states[:, :2], states[:, 2:4], old_damage, idx

        damage_feature_weight = _cohesive_damage_feature_weight(self.cfg)
        drive_feature_weight = _cohesive_drive_feature_weight(self.cfg)
        damage_agg_mode = str(getattr(self.cfg, "coh_knn_damage_aggregation", "weighted")).strip().lower()
        d_target = None
        if damage_feature_weight > 0.0:
            d_target, _, _ = _cohesive_damage_update_batch(
                delta,
                old_damage,
                self.cfg,
                self.physics,
                self.coh_damage_grid,
            )

        mode = str(getattr(self.cfg, "coh_history_slice_mode", "ceil")).strip().lower()
        slice_grid = np.asarray(self.coh_slice_damage_grid, dtype=np.float64)
        slice_global_indices = np.asarray(self.coh_slice_damage_indices, dtype=np.int64)
        if slice_grid.size == 0 or len(self.coh_databases) != slice_grid.size:
            raise RuntimeError("Cohesive history-slice KDTree databases are not initialized consistently.")
        upper_idx = np.searchsorted(slice_grid, old_damage, side="left")
        upper_idx = np.clip(upper_idx, 0, slice_grid.size - 1).astype(np.int64)
        lower_idx = np.clip(upper_idx - 1, 0, slice_grid.size - 1).astype(np.int64)

        def query_k_for_slice(old_d: float) -> int:
            query_k = int(self.cfg.coh_damage_query_k)
            high_damage_k = getattr(self.cfg, "coh_damage_query_k_high_damage", None)
            if high_damage_k is not None:
                high_damage_k = int(high_damage_k)
                high_damage_min = float(getattr(self.cfg, "coh_damage_query_k_high_damage_min", 1.0))
                if high_damage_k > 0 and float(old_d) >= high_damage_min:
                    query_k = high_damage_k
            return max(1, query_k)

        def aggregation_mode_for_slice(old_d: float) -> str:
            high_mode = getattr(self.cfg, "coh_knn_damage_aggregation_high_damage", None)
            if high_mode:
                high_min = float(getattr(self.cfg, "coh_knn_damage_aggregation_high_damage_min", 1.0))
                if float(old_d) >= high_min:
                    return str(high_mode).strip().lower()
            return damage_agg_mode

        def query_features_for_slice(mask: np.ndarray, _s_idx: int) -> np.ndarray:
            query_features = np.column_stack([delta[mask], traction_query[mask]])
            if damage_feature_weight > 0.0:
                query_features = np.column_stack([query_features, d_target[mask]])
            if drive_feature_weight > 0.0:
                drive_feature = _cohesive_drive_feature(delta[mask], self.cfg, self.physics)
                query_features = np.column_stack([query_features, drive_feature])
            if history_delta_weight > 0.0:
                query_features = np.column_stack([query_features, history_delta[mask]])
            return query_features

        def apply_damage_aggregation(
            states: np.ndarray,
            neighbors: np.ndarray,
            weights: np.ndarray,
            mask: np.ndarray,
            agg_mode: str,
        ) -> np.ndarray:
            if agg_mode == "weighted":
                return np.asarray(states, dtype=np.float64)
            out = np.asarray(states, dtype=np.float64).copy()
            out[:, 4] = _aggregate_knn_damage(
                neighbors,
                weights,
                agg_mode,
                query_delta=delta[mask],
                cfg=self.cfg,
                physics=self.physics,
            )
            return out

        def query_slices(active_slice_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            query_results = np.zeros((n, 5), dtype=np.float64)
            query_local_idx = np.zeros(n, dtype=np.int64)
            for s_idx in np.unique(active_slice_indices):
                mask = active_slice_indices == s_idx
                if not np.any(mask):
                    continue
                old_d = float(slice_grid[s_idx])
                query_k = query_k_for_slice(old_d)
                agg_mode = aggregation_mode_for_slice(old_d)
                query_features = query_features_for_slice(mask, int(s_idx))
                dynamic_metric = not np.all(reference_weights[mask] == 1.0)
                if dynamic_metric:
                    states, q_idx, neighbors, weights, _ = self.coh_databases[
                        s_idx
                    ].query_dynamic_metric_neighbors_with_idx_dist(
                        query_features,
                        query_k,
                        reference_weights[mask],
                        kinematic_dimensions=2,
                        force_dimensions=2,
                        workers=self.cfg.kdtree_workers,
                        query_eps=self.cfg.kdtree_query_eps,
                    )
                    states = apply_damage_aggregation(
                        states,
                        neighbors,
                        weights,
                        mask,
                        agg_mode,
                    )
                elif agg_mode == "weighted":
                    states, q_idx = self.coh_databases[s_idx].query_weighted_with_idx(
                        query_features,
                        query_k,
                        workers=self.cfg.kdtree_workers,
                        query_eps=self.cfg.kdtree_query_eps,
                        cache_tol=self.cfg.kdtree_cache_tol,
                    )
                else:
                    states, q_idx, neighbors, weights = self.coh_databases[s_idx].query_weighted_neighbors_with_idx(
                        query_features,
                        query_k,
                        workers=self.cfg.kdtree_workers,
                        query_eps=self.cfg.kdtree_query_eps,
                    )
                    states = apply_damage_aggregation(states, neighbors, weights, mask, agg_mode)
                query_results[mask] = states
                query_local_idx[mask] = q_idx
            return query_results, query_local_idx

        def query_window_slices(upper_only: bool) -> tuple[np.ndarray, np.ndarray]:
            radius = max(int(getattr(self.cfg, "coh_history_slice_window_radius", 1)), 0)
            raw_weight = getattr(self.cfg, "coh_history_slice_window_damage_weight", None)
            if raw_weight is None:
                raw_weight = getattr(self.cfg, "coh_history_damage_weight", 0.0)
            damage_weight = float(raw_weight or 0.0)
            if not np.isfinite(damage_weight) or damage_weight < 0.0:
                damage_weight = 0.0
            offsets = range(0, radius + 1) if upper_only else range(-radius, radius + 1)
            best_dist = np.full(n, np.inf, dtype=np.float64)
            best_results = np.zeros((n, 5), dtype=np.float64)
            best_local_idx = np.zeros(n, dtype=np.int64)
            best_slice_idx = np.zeros(n, dtype=np.int64)
            for offset in offsets:
                active_slice_indices = np.clip(upper_idx + int(offset), 0, slice_grid.size - 1).astype(np.int64)
                for s_idx in np.unique(active_slice_indices):
                    mask = active_slice_indices == s_idx
                    if not np.any(mask):
                        continue
                    old_d = float(slice_grid[s_idx])
                    query_features = query_features_for_slice(mask, int(s_idx))
                    if np.all(reference_weights[mask] == 1.0):
                        states, q_idx, neighbors, weights, dist = self.coh_databases[
                            s_idx
                        ].query_weighted_neighbors_with_idx_dist(
                            query_features,
                            query_k_for_slice(old_d),
                            workers=self.cfg.kdtree_workers,
                            query_eps=self.cfg.kdtree_query_eps,
                        )
                    else:
                        states, q_idx, neighbors, weights, dist = self.coh_databases[
                            s_idx
                        ].query_dynamic_metric_neighbors_with_idx_dist(
                            query_features,
                            query_k_for_slice(old_d),
                            reference_weights[mask],
                            kinematic_dimensions=2,
                            force_dimensions=2,
                            workers=self.cfg.kdtree_workers,
                            query_eps=self.cfg.kdtree_query_eps,
                        )
                    states = apply_damage_aggregation(
                        states,
                        neighbors,
                        weights,
                        mask,
                        aggregation_mode_for_slice(old_d),
                    )
                    nearest_dist = np.asarray(dist[:, 0], dtype=np.float64)
                    if damage_weight > 0.0:
                        nearest_dist = np.sqrt(
                            nearest_dist * nearest_dist
                            + damage_weight * (float(old_d) - old_damage[mask]) ** 2
                        )
                    active_idx = np.flatnonzero(mask)
                    replace = nearest_dist < best_dist[active_idx]
                    if np.any(replace):
                        rows = active_idx[replace]
                        best_dist[rows] = nearest_dist[replace]
                        best_results[rows] = states[replace]
                        best_local_idx[rows] = q_idx[replace]
                        best_slice_idx[rows] = int(s_idx)
            global_idx = slice_global_indices[best_slice_idx] * np.int64(1_000_000_000) + best_local_idx
            return best_results, global_idx

        if mode in {"window", "candidate", "multi_slice"}:
            results, global_idx = query_window_slices(upper_only=False)
        elif mode in {"window_upper", "upper_window"}:
            results, global_idx = query_window_slices(upper_only=True)
        elif mode in {"ceil", "upper", "legacy"}:
            slice_indices = upper_idx
            interp_alpha = None
            results, local_idx_arr = query_slices(slice_indices)
            global_idx = slice_global_indices[slice_indices] * np.int64(1_000_000_000) + local_idx_arr
        elif mode == "nearest":
            dist_lower = np.abs(old_damage - slice_grid[lower_idx])
            dist_upper = np.abs(slice_grid[upper_idx] - old_damage)
            slice_indices = np.where(dist_upper < dist_lower, upper_idx, lower_idx).astype(np.int64)
            interp_alpha = None
            results, local_idx_arr = query_slices(slice_indices)
            global_idx = slice_global_indices[slice_indices] * np.int64(1_000_000_000) + local_idx_arr
        elif mode in {"linear", "interp", "interpolate"}:
            slice_indices = lower_idx
            denom = slice_grid[upper_idx] - slice_grid[lower_idx]
            interp_alpha = np.zeros(n, dtype=np.float64)
            active = denom > 1.0e-14
            interp_alpha[active] = (old_damage[active] - slice_grid[lower_idx[active]]) / denom[active]
            interp_alpha = np.clip(interp_alpha, 0.0, 1.0)
            results, local_idx_arr = query_slices(slice_indices)
            global_idx = slice_global_indices[slice_indices] * np.int64(1_000_000_000) + local_idx_arr
            if np.any(upper_idx != lower_idx):
                upper_results, upper_local_idx = query_slices(upper_idx)
                alpha = interp_alpha[:, None]
                results = (1.0 - alpha) * results + alpha * upper_results
                # Mixed slice projections are not a single database point. Keep a
                # deterministic compact hash of both endpoint choices for convergence.
                global_idx = (
                    (slice_global_indices[slice_indices].astype(np.int64) * np.int64(1_000_003))
                    ^ (slice_global_indices[upper_idx].astype(np.int64) * np.int64(917_629))
                    ^ (local_idx_arr.astype(np.int64) * np.int64(1_009))
                    ^ upper_local_idx.astype(np.int64)
                )
        else:
            raise ValueError(
                "Unsupported coh_history_slice_mode="
                f"{getattr(self.cfg, 'coh_history_slice_mode', None)!r}. "
                "Expected 'ceil', 'nearest', 'linear', 'window', or 'window_upper'."
            )

        if not self.cfg.coh_damage_use_projected_delta:
            d_new, _, _ = _cohesive_damage_update_batch(
                delta,
                old_damage,
                self.cfg,
                self.physics,
                self.coh_damage_grid,
            )
            trac_eff_trial = _cohesive_elastic_effective(delta, self.physics)
            trac_trial = _cohesive_physical_from_effective_cfg(trac_eff_trial, d_new, delta, self.cfg)
            return delta, trac_trial, np.maximum(d_new, old_damage), global_idx

        delta_star = np.asarray(results[:, :2], dtype=np.float64)
        damage_star = _cohesive_apply_damage_controls(
            results[:, 4],
            old_damage,
            self.cfg,
            self.coh_damage_grid,
        )
        graph_projection = str(
            getattr(
                self.cfg,
                "coh_kdtree_graph_projection",
                "nearest",
            )
        ).strip().lower()
        if graph_projection == "local_regression":
            if mode not in {
                "ceil",
                "upper",
                "legacy",
                "nearest",
                "linear",
                "interp",
                "interpolate",
            }:
                raise ValueError(
                    "cohesive local_regression currently requires a "
                    "ceil, nearest, or linear history-slice mode."
                )

            regression_neighbors = int(
                getattr(
                    self.cfg,
                    "coh_kdtree_graph_regression_neighbors",
                    16,
                )
            )
            damage_regression_mode = str(
                getattr(
                    self.cfg,
                    "coh_local_regression_damage_mode",
                    "affine",
                )
            ).strip().lower()
            metric = np.diag(
                [
                    max(
                        float(self.cfg.Safe_Modulus_Coh_t),
                        1.0e-12,
                    ),
                    max(
                        float(self.cfg.Safe_Modulus_Coh_n),
                        1.0e-12,
                    ),
                ]
            ).astype(np.float64)

            def regress_active_slices(
                active_slices: np.ndarray,
            ) -> tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
            ]:
                projected_delta = np.zeros((n, 2), dtype=np.float64)
                projected_traction = np.zeros((n, 2), dtype=np.float64)
                projected_damage = np.zeros(n, dtype=np.float64)
                primary_index = np.zeros(n, dtype=np.int64)
                for active_slice in np.unique(active_slices):
                    mask = active_slices == int(active_slice)
                    if not np.any(mask):
                        continue
                    database = self.coh_databases[int(active_slice)]
                    query_features = query_features_for_slice(
                        mask,
                        int(active_slice),
                    )
                    if np.all(reference_weights[mask] == 1.0):
                        (
                            _,
                            local_primary,
                            neighbors,
                            _,
                            distance,
                        ) = database.query_weighted_neighbors_with_idx_dist(
                            query_features,
                            regression_neighbors,
                            workers=self.cfg.kdtree_workers,
                            query_eps=self.cfg.kdtree_query_eps,
                        )
                    else:
                        (
                            _,
                            local_primary,
                            neighbors,
                            _,
                            distance,
                        ) = (
                            database.query_dynamic_metric_neighbors_with_idx_dist(
                                query_features,
                                regression_neighbors,
                                reference_weights[mask],
                                kinematic_dimensions=2,
                                force_dimensions=2,
                                workers=self.cfg.kdtree_workers,
                                query_eps=self.cfg.kdtree_query_eps,
                            )
                        )

                    anchor = neighbors[:, 0, :]
                    delta_neighbor = (
                        neighbors[..., :2] - anchor[:, None, :2]
                    )
                    traction_neighbor = (
                        neighbors[..., 2:4] - anchor[:, None, 2:4]
                    )
                    damage_neighbor = (
                        neighbors[..., 4] - anchor[:, None, 4]
                    )
                    bandwidth = np.maximum(distance[:, -1], 1.0e-12)
                    fit_weights = np.exp(
                        -np.square(distance / bandwidth[:, None])
                    )
                    normal = np.einsum(
                        "nki,nk,nkj->nij",
                        delta_neighbor,
                        fit_weights,
                        delta_neighbor,
                        optimize=True,
                    )
                    traction_rhs = np.einsum(
                        "nki,nk,nkp->nip",
                        delta_neighbor,
                        fit_weights,
                        traction_neighbor,
                        optimize=True,
                    )
                    scale = np.maximum(
                        np.trace(normal, axis1=1, axis2=2) / 2.0,
                        1.0,
                    )
                    normal += (
                        np.eye(2, dtype=np.float64)[None, :, :]
                        * (1.0e-12 * scale)[:, None, None]
                    )
                    traction_coefficients = np.linalg.solve(
                        normal,
                        traction_rhs,
                    )
                    tangent = np.transpose(
                        traction_coefficients,
                        (0, 2, 1),
                    )
                    local_delta, local_traction = (
                        _project_affine_material_graph(
                            delta[mask],
                            traction_query[mask],
                            metric,
                            anchor[:, :2],
                            anchor[:, 2:4],
                            tangent,
                            reference_metric_weight=reference_weights[mask],
                        )
                    )
                    if damage_regression_mode == "nearest_row":
                        local_damage = anchor[:, 4]
                    elif damage_regression_mode == "kinematic_nearest":
                        local_damage = (
                            self._kinematic_nearest_cohesive_damage(
                                database,
                                local_delta,
                                int(active_slice),
                            )
                        )
                    elif damage_regression_mode == "kinematic_weighted":
                        local_damage = (
                            self._kinematic_weighted_cohesive_damage(
                                database,
                                local_delta,
                                int(active_slice),
                            )
                        )
                    else:
                        damage_rhs = np.einsum(
                            "nki,nk,nk->ni",
                            delta_neighbor,
                            fit_weights,
                            damage_neighbor,
                            optimize=True,
                        )
                        damage_gradient = np.linalg.solve(
                            normal,
                            damage_rhs[..., None],
                        )[..., 0]
                        local_damage = anchor[:, 4] + np.einsum(
                            "ni,ni->n",
                            damage_gradient,
                            local_delta - anchor[:, :2],
                        )
                        if damage_regression_mode == "bounded_affine":
                            local_damage = np.clip(
                                local_damage,
                                np.min(neighbors[..., 4], axis=1),
                                np.max(neighbors[..., 4], axis=1),
                            )
                    projected_delta[mask] = local_delta
                    projected_traction[mask] = local_traction
                    projected_damage[mask] = np.maximum(
                        np.clip(local_damage, 0.0, 1.0),
                        old_damage[mask],
                    )
                    primary_index[mask] = local_primary
                return (
                    projected_delta,
                    projected_traction,
                    projected_damage,
                    primary_index,
                )

            (
                lower_delta,
                lower_traction,
                lower_damage,
                lower_primary,
            ) = regress_active_slices(slice_indices)
            if interp_alpha is not None and np.any(upper_idx != slice_indices):
                (
                    upper_delta,
                    upper_traction,
                    upper_damage,
                    upper_primary,
                ) = regress_active_slices(upper_idx)
                alpha = interp_alpha[:, None]
                lower_delta = (
                    (1.0 - alpha) * lower_delta + alpha * upper_delta
                )
                lower_traction = (
                    (1.0 - alpha) * lower_traction
                    + alpha * upper_traction
                )
                lower_damage = (
                    (1.0 - interp_alpha) * lower_damage
                    + interp_alpha * upper_damage
                )
                local_hash = (
                    (
                        slice_global_indices[slice_indices].astype(
                            np.int64
                        )
                        * np.int64(1_000_003)
                    )
                    ^ (
                        slice_global_indices[upper_idx].astype(np.int64)
                        * np.int64(917_629)
                    )
                    ^ (lower_primary.astype(np.int64) * np.int64(1_009))
                    ^ upper_primary.astype(np.int64)
                )
            else:
                local_hash = (
                    slice_global_indices[slice_indices]
                    * np.int64(1_000_000_000)
                    + lower_primary
                )
            return (
                lower_delta,
                lower_traction,
                _cohesive_apply_damage_controls(
                    lower_damage,
                    old_damage,
                    self.cfg,
                    self.coh_damage_grid,
                ),
                local_hash,
            )
        if graph_projection == "local_affine":
            (
                delta_star,
                traction_star,
                damage_star,
                chart_index,
            ) = self.project_cohesive_local_affine_graph(
                delta,
                traction_query,
                damage_star,
                old_damage,
                reference_metric_weight=reference_weights,
                damage_weight=float(
                    getattr(
                        self.cfg,
                        "kdtree_rebalance_damage_weight",
                        1000.0,
                    )
                ),
            )
            # Track both the history-transition row and the frozen data chart.
            # Stable chart identities are required before the outer DD
            # iteration may be declared converged.
            chart_index_array = np.asarray(chart_index, dtype=np.int64)
            if chart_index_array.ndim == 1:
                chart_index_array = chart_index_array[:, None]
            chart_hash = np.bitwise_xor.reduce(
                chart_index_array
                * (
                    np.arange(
                        1,
                        chart_index_array.shape[1] + 1,
                        dtype=np.int64,
                    )[None, :]
                    * np.int64(1_000_003)
                ),
                axis=1,
            )
            global_idx = (
                np.asarray(global_idx, dtype=np.int64) ^ chart_hash
            )
            return (
                delta_star,
                traction_star,
                _cohesive_apply_damage_controls(
                    damage_star,
                    old_damage,
                    self.cfg,
                    self.coh_damage_grid,
                ),
                global_idx,
            )
        if graph_projection != "nearest":
            raise ValueError(
                "Unsupported coh_kdtree_graph_projection="
                f"{graph_projection!r}."
            )
        consistency_mode = str(
            getattr(self.cfg, "coh_projected_state_consistency_mode", "off")
        ).strip().lower()
        if consistency_mode in {"off", "none", "false", "0", ""}:
            return delta_star, results[:, 2:4], damage_star, global_idx
        if consistency_mode in {"recompute_trac", "recompute_traction", "traction"}:
            trac_eff_star = _cohesive_elastic_effective(delta_star, self.physics)
            trac_star = _cohesive_physical_from_effective_cfg(trac_eff_star, damage_star, delta_star, self.cfg)
            return delta_star, trac_star, damage_star, global_idx
        if consistency_mode in {
            "recompute_damage_trac",
            "recompute_damage_traction",
            "energy",
            "damage_trac",
            "damage_traction",
        }:
            d_new, _, _ = _cohesive_damage_update_batch(
                delta_star,
                old_damage,
                self.cfg,
                self.physics,
                self.coh_damage_grid,
            )
            d_new = np.maximum(d_new, old_damage)
            trac_eff_star = _cohesive_elastic_effective(delta_star, self.physics)
            trac_star = _cohesive_physical_from_effective_cfg(trac_eff_star, d_new, delta_star, self.cfg)
            return delta_star, trac_star, d_new, global_idx
        raise ValueError(
            "Unsupported coh_projected_state_consistency_mode="
            f"{getattr(self.cfg, 'coh_projected_state_consistency_mode', None)!r}. "
            "Expected off, recompute_trac, or recompute_damage_trac."
        )

    def predict_membrane(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_in = self._as_batch64(data, 4)
        if str(self.cfg.memb_mode).strip().lower() == "analytic":
            metric = np.eye(2, dtype=np.float64) * max(
                float(self.cfg.Safe_Modulus_memb), 1.0e-12
            )

            def validity(f_value: np.ndarray) -> np.ndarray:
                return np.sum(f_value * f_value, axis=1) > 1.0e-10

            def response(f_value: np.ndarray) -> np.ndarray:
                valid = validity(f_value)
                safe_f = np.asarray(f_value, dtype=np.float64).copy()
                if not np.all(valid):
                    safe_f[~valid] = np.asarray([1.0, 0.0], dtype=np.float64)
                out = _membrane_oracle_batch(
                    safe_f,
                    self.physics.membrane_mu,
                    self.physics.membrane_lambda,
                )
                if not np.all(valid):
                    out[~valid] = 1.0e20
                return out

            f_star, p_star = _project_analytic_material_graph(
                x_in[:, :2],
                x_in[:, 2:4],
                metric,
                response,
                validity=validity,
                **self._analytic_projection_options(),
            )
            return np.concatenate([f_star, p_star], axis=1), np.zeros(
                x_in.shape[0], dtype=np.int64
            )
        if self.memb_db is None:
            raise RuntimeError("Membrane KDTree database is not initialized.")
        states, idx = self.memb_db.query_weighted_with_idx(
            x_in,
            self.cfg.memb_query_k,
            workers=self.cfg.kdtree_workers,
            query_eps=self.cfg.kdtree_query_eps,
            cache_tol=self.cfg.kdtree_cache_tol,
        )
        return np.asarray(states, dtype=np.float64), idx
