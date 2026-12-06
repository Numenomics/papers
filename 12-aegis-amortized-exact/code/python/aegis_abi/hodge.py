"""Discrete Hodge decomposition, cycle-holonomy audit, and identifiable edge-fault localization
for Aegis-ABI Layer 4 (Cycle-Consistent Pairwise Model Comparison).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class PairwiseGraphHodge:
    """Validated connected pairwise log-Bayes-factor graph with discrete Hodge operators.

    Validates custom graphs on construction (vertex bounds, no self-loops, no duplicate
    edges, connectivity, and optional 2-edge-connectivity / bridge exclusion).

    Single-edge fault localization is uniquely identifiable if and only if every projected
    cycle-matrix column C e_j is nonzero (no bridges) AND no two distinct columns C e_j,
    C e_k are collinear. In particular, complete graphs K_M are uniquely identifiable for
    M >= 4, whereas a triangle K_3 has rank-1 cycle projector C with collinear columns
    yielding tied localization scores (1/3, 1/3, 1/3) for any single-edge fault.
    """

    def __init__(
        self,
        k_models: int = 5,
        edges: Optional[List[Tuple[int, int]]] = None,
        allow_bridges: bool = False,
    ) -> None:
        if k_models < 2:
            raise ValueError(f"k_models must be >= 2, got {k_models}")
        self.k = int(k_models)

        if edges is None:
            self.edges: List[Tuple[int, int]] = [
                (i, j) for i in range(self.k) for j in range(i + 1, self.k)
            ]
            self.is_complete = True
        else:
            if len(edges) == 0:
                raise ValueError("Custom edge list cannot be empty.")
            seen = set()
            cleaned: List[Tuple[int, int]] = []
            for raw_e in edges:
                if len(raw_e) != 2:
                    raise ValueError(f"Edge must be a 2-tuple, got {raw_e}")
                u, v = int(raw_e[0]), int(raw_e[1])
                if u < 0 or u >= self.k or v < 0 or v >= self.k:
                    raise ValueError(f"Edge ({u}, {v}) out of range for k_models={self.k}")
                if u == v:
                    raise ValueError(f"Self-loop ({u}, {v}) is not allowed.")
                e_canon = (min(u, v), max(u, v))
                if e_canon in seen:
                    raise ValueError(f"Duplicate edge {e_canon} is not allowed.")
                seen.add(e_canon)
                cleaned.append(e_canon)
            self.edges = cleaned
            self.is_complete = len(self.edges) == self.k * (self.k - 1) // 2

        self.edge_to_idx = {e: idx for idx, e in enumerate(self.edges)}
        self.n_edges = len(self.edges)

        # Signed incidence / discrete gradient matrix B (|E| x K): (B s)_{ij} = s_i - s_j
        B = np.zeros((self.n_edges, self.k), dtype=np.float64)
        for idx, (i, j) in enumerate(self.edges):
            B[idx, i] = 1.0
            B[idx, j] = -1.0
        self.B = B

        # Graph Laplacian L = B^T B and connectivity validation (rank(L) == K - 1)
        L = B.T @ B
        eigvals = np.linalg.eigvalsh(L)
        if eigvals[1] <= 1e-10:
            raise ValueError("Graph is disconnected; pairwise model graph must be connected.")
        self.L = L
        self.L_pinv = np.linalg.pinv(L)

        # Orthogonal projectors: R^|E| = im(B) + ker(B^T)
        self.P_grad = B @ self.L_pinv @ B.T
        self.C = np.eye(self.n_edges, dtype=np.float64) - self.P_grad
        self._C_col_norm_sq = np.sum(self.C**2, axis=0)

        # Bridge detection: edge e is a bridge iff C_{:, e} == 0
        self.bridge_edges: List[int] = [
            idx for idx in range(self.n_edges) if self._C_col_norm_sq[idx] <= 1e-12
        ]
        self.is_two_edge_connected = len(self.bridge_edges) == 0
        if (not allow_bridges) and (not self.is_two_edge_connected):
            bridge_pairs = [self.edges[idx] for idx in self.bridge_edges]
            raise ValueError(
                f"Graph contains bridge edge(s) {bridge_pairs} and is not 2-edge-connected. "
                "Pass allow_bridges=True to override."
            )

        # Single-edge fault identifiability check:
        # Requires 2-edge-connectivity AND pairwise non-collinear columns C_{:, e}.
        self.collinear_edge_groups: List[List[int]] = []
        visited = set()
        col_norms = np.sqrt(np.maximum(self._C_col_norm_sq, 0.0))
        for i in range(self.n_edges):
            if i in visited or col_norms[i] <= 1e-12:
                continue
            grp = [i]
            visited.add(i)
            for j in range(i + 1, self.n_edges):
                if j in visited or col_norms[j] <= 1e-12:
                    continue
                cos_sim = abs(float(np.dot(self.C[:, i], self.C[:, j]))) / (
                    col_norms[i] * col_norms[j]
                )
                if cos_sim >= 1.0 - 1e-9:
                    grp.append(j)
                    visited.add(j)
            self.collinear_edge_groups.append(grp)

        self.is_single_edge_identifiable = self.is_two_edge_connected and all(
            len(g) == 1 for g in self.collinear_edge_groups
        )

        # Enumerate all triangles present in the graph
        edge_set = set(self.edges)
        self.triangles: List[Tuple[int, int, int]] = [
            (i, j, k)
            for i in range(self.k)
            for j in range(i + 1, self.k)
            for k in range(j + 1, self.k)
            if (i, j) in edge_set and (j, k) in edge_set and (i, k) in edge_set
        ]
        self.n_triangles = len(self.triangles)

        # Triangle curl operator D (|T| x |E|): (D r)_{ijk} = r_{ij} + r_{jk} - r_{ik}
        D = np.zeros((self.n_triangles, self.n_edges), dtype=np.float64)
        for t_idx, (i, j, k) in enumerate(self.triangles):
            D[t_idx, self.edge_to_idx[(i, j)]] = 1.0
            D[t_idx, self.edge_to_idx[(j, k)]] = 1.0
            D[t_idx, self.edge_to_idx[(i, k)]] = -1.0
        self.D = D

    def exact_log_bfs(self, log_z: np.ndarray) -> np.ndarray:
        """Map log marginal likelihoods (N, K) to exact gradient log-BFs (N, |E|)."""
        return np.asarray(log_z, dtype=np.float64) @ self.B.T

    def hodge_project(
        self,
        r_hat: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project pairwise log-BF estimates (N, |E|) onto im(B).

        Unweighted projection minimizes total Euclidean squared error ||r_grad - r*||_2^2.
        Passing diagonal positive `weights` minimizes diagonal weighted squared error
        (this is a diagonal weighted least-squares projection, not full correlated-error GLS).

        Returns:
            s_hat: (N, K) zero-sum-centered reconciled log-evidences
            r_grad: (N, |E|) curl-free projected log-BFs = s_hat @ B.T
            r_curl: (N, |E|) cycle-space residual = r_hat - r_grad
        """
        r = np.asarray(r_hat, dtype=np.float64)
        if r.ndim == 1:
            r = r[None, :]

        if weights is None:
            s_hat = (r @ self.B) @ self.L_pinv.T
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.ndim == 1:
                W = np.diag(w)
                Lw_pinv = np.linalg.pinv(self.B.T @ W @ self.B)
                s_hat = (r * w[None, :]) @ self.B @ Lw_pinv.T
            else:
                s_hat = np.zeros((r.shape[0], self.k), dtype=np.float64)
                for n in range(r.shape[0]):
                    W = np.diag(w[n])
                    Lw_pinv = np.linalg.pinv(self.B.T @ W @ self.B)
                    s_hat[n] = Lw_pinv @ (self.B.T @ (w[n] * r[n]))

        r_grad = s_hat @ self.B.T
        r_curl = r - r_grad
        return s_hat, r_grad, r_curl

    def cycle_holonomy(self, r_hat: np.ndarray) -> np.ndarray:
        """Absolute cycle-holonomy residual H(y) = ||C r_hat(y)||_2."""
        r = np.asarray(r_hat, dtype=np.float64)
        if r.ndim == 1:
            r = r[None, :]
        r_curl = r @ self.C.T
        return np.linalg.norm(r_curl, axis=1)

    def relative_holonomy(self, r_hat: np.ndarray, eps: float = 1.0) -> np.ndarray:
        """Scale-normalized cycle-holonomy H_rel(y) = ||C r_hat||_2 / (||r_hat||_2 + eps)."""
        r = np.asarray(r_hat, dtype=np.float64)
        if r.ndim == 1:
            r = r[None, :]
        h = self.cycle_holonomy(r)
        norm = np.linalg.norm(r, axis=1)
        return h / (norm + eps)

    def triangle_residuals(self, r_hat: np.ndarray) -> np.ndarray:
        """All triangle holonomies c_{ijk} = r_{ij} + r_{jk} - r_{ik}."""
        r = np.asarray(r_hat, dtype=np.float64)
        if r.ndim == 1:
            r = r[None, :]
        return r @ self.D.T

    def posteriors_from_s(
        self,
        s_hat: np.ndarray,
        log_model_priors: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Convert reconciled log-evidences (N, K) to coherent model probabilities.

        Assumes equal model priors by default unless `log_model_priors` (K,) is supplied.
        """
        s = np.asarray(s_hat, dtype=np.float64)
        if log_model_priors is not None:
            s = s + np.asarray(log_model_priors, dtype=np.float64)[None, :]
        shifted = s - np.max(s, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def localize_single_edge_fault(
        self, r_hat: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """1-sparse cycle-space matched filter for single-edge fault localization.

        Since C is symmetric idempotent (C^T C = C),
            S_e(y) = <C r_hat, C_{:, e}>^2 / ||C_{:, e}||_2^2 = (C r_hat)_e^2 / ||C_{:, e}||_2^2.

        Uniquely identifies the faulty edge in the noiseless limit if and only if
        `self.is_single_edge_identifiable` is True (e.g., K_M with M >= 4).
        For non-identifiable graphs (such as K_3), use `localize_single_edge_fault_detailed`
        to inspect tied/ambiguous edge candidates.
        """
        r = np.asarray(r_hat, dtype=np.float64)
        if r.ndim == 1:
            r = r[None, :]
        r_curl = r @ self.C.T
        scores = np.where(
            self._C_col_norm_sq[None, :] > 1e-12,
            (r_curl**2) / np.maximum(self._C_col_norm_sq[None, :], 1e-12),
            0.0,
        )
        pred_edge = np.argmax(scores, axis=1)
        return pred_edge, scores

    def localize_single_edge_fault_detailed(
        self, r_hat: np.ndarray, tie_tol: float = 1e-9
    ) -> Dict[str, Any]:
        """Detailed single-edge localization that exposes ties and graph identifiability."""
        pred_edge, scores = self.localize_single_edge_fault(r_hat)
        max_scores = np.max(scores, axis=1, keepdims=True)
        # Relative tolerance around maximum score
        tol = np.maximum(tie_tol * np.maximum(max_scores, 1.0), tie_tol)
        tied_mask = (max_scores - scores) <= tol
        tied_edges = [np.where(tied_mask[i])[0].tolist() for i in range(scores.shape[0])]
        ambiguous = np.array([len(te) > 1 for te in tied_edges], dtype=bool)
        return {
            "pred_edge": pred_edge,
            "scores": scores,
            "tied_edges": tied_edges,
            "ambiguous": ambiguous,
            "graph_identifiable": self.is_single_edge_identifiable,
        }

    def robust_hodge_drop_localized_edge(
        self, r_hat: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Drop the localized faulty edge per dataset and re-project on G \\ {e*}."""
        r = np.asarray(r_hat, dtype=np.float64)
        if r.ndim == 1:
            r = r[None, :]
        pred_edge, _ = self.localize_single_edge_fault(r)
        weights = np.ones((r.shape[0], self.n_edges), dtype=np.float64)
        weights[np.arange(r.shape[0]), pred_edge] = 0.0
        s_hat, r_grad, _ = self.hodge_project(r, weights=weights)
        return s_hat, r_grad
