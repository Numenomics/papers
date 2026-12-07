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

    def sherman_morrison_loeo_blame(
        self,
        r_hat: np.ndarray,
        var_hat: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Weighted Graph Laplacian MLE and exact Sherman-Morrison LOEO blame z-scores.

        Solves s_hat = L_W^+ B^T W r_hat with L_W = B^T W B and W = diag(1 / var_hat).
        The hat-matrix diagonal is H_ee = w_e * (B L_W^+ B^T)_ee = w_e * R_eff(e).
        The exact Leave-One-Edge-Out studentized blame score is
            t_e^blame = |resid_e| / sqrt(var_hat_e * (1 - H_ee)).
        When var_hat = 1 (unweighted), 1 - H_ee = C_ee = ||C_{:, e}||_2^2 and
        (t_e^blame)^2 reduces identically to the 1-sparse matched filter S_e(y).
        """
        r = np.asarray(r_hat, dtype=np.float64)
        if r.ndim == 1:
            r = r[None, :]
        if var_hat is None:
            v = np.ones(self.n_edges, dtype=np.float64)
        else:
            v = np.maximum(np.asarray(var_hat, dtype=np.float64), 1e-8)
            if v.shape != (self.n_edges,):
                raise ValueError(f"var_hat must have shape ({self.n_edges},), got {v.shape}")

        w_e = 1.0 / v
        L_w = (self.B.T * w_e[None, :]) @ self.B
        eigvals, eigvecs = np.linalg.eigh(L_w)
        tol = 1e-10 * max(float(np.max(eigvals)), 1.0)
        inv_eigs = np.where(eigvals > tol, 1.0 / np.maximum(eigvals, 1e-12), 0.0)
        L_w_pinv = (eigvecs * inv_eigs[None, :]) @ eigvecs.T

        s_hat = ((r * w_e[None, :]) @ self.B) @ L_w_pinv.T
        r_grad = s_hat @ self.B.T
        resid = r - r_grad
        q_cycle = np.sum(w_e[None, :] * (resid**2), axis=1)

        BLp = self.B @ L_w_pinv
        h_diag = w_e * np.sum(BLp * self.B, axis=1)
        one_minus_h = np.maximum(1.0 - h_diag, 1e-12)
        blame_scores = np.where(
            one_minus_h[None, :] > 1e-10,
            np.abs(resid) / np.sqrt(v[None, :] * one_minus_h[None, :]),
            0.0,
        )
        pred_edge = np.argmax(blame_scores, axis=1)
        return {
            "s_hat": s_hat,
            "r_grad": r_grad,
            "resid": resid,
            "q_cycle": q_cycle,
            "h_diag": h_diag,
            "blame_scores": blame_scores,
            "pred_edge": pred_edge,
        }

    def robust_weighted_drop_localized_edge(
        self,
        r_hat: np.ndarray,
        var_hat: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Drop the highest Sherman-Morrison LOEO blame edge per dataset and re-project."""
        r = np.asarray(r_hat, dtype=np.float64)
        if r.ndim == 1:
            r = r[None, :]
        diag = self.sherman_morrison_loeo_blame(r, var_hat=var_hat)
        pred_edge = diag["pred_edge"]
        base_w = (
            np.ones(self.n_edges, dtype=np.float64)
            if var_hat is None
            else 1.0 / np.maximum(np.asarray(var_hat, dtype=np.float64), 1e-8)
        )
        weights = np.tile(base_w[None, :], (r.shape[0], 1))
        weights[np.arange(r.shape[0]), pred_edge] = 0.0
        s_hat, r_grad, _ = self.hodge_project(r, weights=weights)
        return s_hat, r_grad, pred_edge


def _tree_path_edges(
    tree_adj: Dict[int, List[Tuple[int, int, int]]], src: int, dst: int
) -> List[Tuple[int, int]]:
    """Find the unique simple path in a spanning tree from src to dst as (edge_idx, sign)."""
    stack: List[Tuple[int, int, List[Tuple[int, int]]]] = [(src, -1, [])]
    while stack:
        u, parent, path = stack.pop()
        if u == dst:
            return path
        for v, e_idx, sgn in tree_adj[u]:
            if v != parent:
                stack.append((v, u, path + [(e_idx, sgn)]))
    return []


def build_sparse_2connected_graph(
    cost_matrix: np.ndarray,
    extra_chords_ratio: float = 0.65,
    ensure_identifiable: bool = True,
) -> Tuple[List[Tuple[int, int]], List[int], List[List[Tuple[int, int]]]]:
    """Construct a sparse O(K) 2-edge-connected model comparison graph (Harlequin #110).

    1. Kruskal MST (K - 1 edges) minimizing pairwise model distance cost_matrix[i, j].
    2. Pass A: Greedy short low-cost chords covering every tree edge in >= 1 cycle.
    3. Pass B: Extra low-cost chords up to ceil(extra_chords_ratio * K) for overlapping cycles.
    4. Pass C (if ensure_identifiable and K >= 4): Add lowest-cost chords breaking any remaining
       collinear cycle-projector column pairs so single-edge faults are uniquely identifiable.

    Returns:
        edges: list of canonical (i, j) pairs with i < j
        tree_indices: indices of MST edges in `edges`
        cycles: fundamental cycles as lists of (edge_idx, sign)
    """
    C_mat = np.asarray(cost_matrix, dtype=np.float64)
    K = C_mat.shape[0]
    if C_mat.shape != (K, K) or K < 3:
        raise ValueError(f"cost_matrix must be square with K >= 3, got {C_mat.shape}")

    cand_edges: List[Tuple[float, int, int]] = []
    for i in range(K):
        for j in range(i + 1, K):
            cand_edges.append((float(0.5 * (C_mat[i, j] + C_mat[j, i])), i, j))
    cand_edges.sort(key=lambda t: t[0])

    # 1. Kruskal MST
    parent = list(range(K))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges: List[Tuple[int, int]] = []
    non_tree: List[Tuple[float, int, int]] = []
    tree_adj: Dict[int, List[Tuple[int, int, int]]] = {m: [] for m in range(K)}

    for cost, i, j in cand_edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            e_idx = len(edges)
            edges.append((i, j))
            tree_adj[i].append((j, e_idx, +1))
            tree_adj[j].append((i, e_idx, -1))
        else:
            non_tree.append((cost, i, j))

    tree_indices = list(range(len(edges)))
    tree_cov_count = np.zeros(len(tree_indices), dtype=int)
    cycles: List[List[Tuple[int, int]]] = []
    target_chords = max(2, int(np.ceil(extra_chords_ratio * K)))
    used_chords = set()

    # 2. Pass A: Ensure every tree edge lies in >= 1 cycle (2-edge-connectivity)
    while np.any(tree_cov_count == 0) and non_tree:
        best_score, best_item, best_path = -1.0, None, []
        for cost, u, v in non_tree:
            if (u, v) in used_chords:
                continue
            path = _tree_path_edges(tree_adj, u, v)
            uncovered = sum(1 for e_idx, _ in path if tree_cov_count[e_idx] == 0)
            if uncovered == 0:
                continue
            score = float(uncovered) / (1.0 + max(cost, 0.0) + 0.15 * len(path))
            if score > best_score:
                best_score, best_item, best_path = score, (cost, u, v), path
        if best_item is None:
            break
        _, u, v = best_item
        used_chords.add((u, v))
        chord_idx = len(edges)
        edges.append((u, v))
        cycles.append(list(best_path) + [(chord_idx, -1)])
        for e_idx, _ in best_path:
            tree_cov_count[e_idx] += 1

    # 3. Pass B: Add extra low-cost chords for overlapping cycles
    for cost, u, v in non_tree:
        if len(used_chords) >= target_chords:
            break
        if (u, v) in used_chords:
            continue
        path = _tree_path_edges(tree_adj, u, v)
        if not path:
            continue
        used_chords.add((u, v))
        chord_idx = len(edges)
        edges.append((u, v))
        cycles.append(list(path) + [(chord_idx, -1)])
        for e_idx, _ in path:
            tree_cov_count[e_idx] += 1

    # 4. Pass C: Guarantee 1-sparse fault identifiability for K >= 4
    if ensure_identifiable and K >= 4:
        while True:
            g_tmp = PairwiseGraphHodge(k_models=K, edges=edges, allow_bridges=False)
            if g_tmp.is_single_edge_identifiable:
                break
            # Find the lowest-cost unused chord that reduces collinear edge groups
            cur_ambig = sum(len(grp) - 1 for grp in g_tmp.collinear_edge_groups)
            added = False
            for cost, u, v in non_tree:
                if (u, v) in used_chords:
                    continue
                g_cand = PairwiseGraphHodge(
                    k_models=K, edges=edges + [(u, v)], allow_bridges=False
                )
                new_ambig = sum(len(grp) - 1 for grp in g_cand.collinear_edge_groups)
                if new_ambig < cur_ambig:
                    used_chords.add((u, v))
                    chord_idx = len(edges)
                    edges.append((u, v))
                    path = _tree_path_edges(tree_adj, u, v)
                    if path:
                        cycles.append(list(path) + [(chord_idx, -1)])
                    added = True
                    break
            if not added:
                break

    return edges, tree_indices, cycles


class AnchoredPairwiseGraphHodge:
    """Pairwise model graph augmented with an external broad-reference anchor vertex M_0.

    Candidate models occupy vertices 0..K-1 with candidate edges E; the anchor vertex M_0
    occupies vertex index K and connects to every candidate model k via edge (k, K) carrying
    an independent predictive-density / broad-reference log-ratio r_{k,0}(y) = log p(y|M_k) - log p_0(y).

    Any non-constant coherent gradient shift delta_r_E = B b on candidate edges E (with anchor
    edges uncorrupted, delta_r_anc = 0) lies strictly outside ker(C_anc) = im(B_anc), with exact
    weighted cycle-residual squared norm:
        ||C_anc delta_r_aug||_{W_anc}^2 = w_0 * b^T L_G (L_G + w_0 I_K)^{-1} b > 0,
    reducing on K_K with w_0 = 1 to (1 / (K + 1)) ||B b||_2^2.
    """

    def __init__(
        self,
        k_models: int = 5,
        cand_edges: Optional[List[Tuple[int, int]]] = None,
        anchor_weight: float = 1.0,
    ) -> None:
        if anchor_weight <= 0.0:
            raise ValueError(f"anchor_weight must be > 0, got {anchor_weight}")
        self.cand_graph = PairwiseGraphHodge(
            k_models=k_models, edges=cand_edges, allow_bridges=False
        )
        self.k = self.cand_graph.k
        self.anchor_vertex = self.k
        self.anchor_weight = float(anchor_weight)
        self.cand_edges = list(self.cand_graph.edges)
        self.anchor_edges = [(k_idx, self.anchor_vertex) for k_idx in range(self.k)]
        self.aug_edges = self.cand_edges + self.anchor_edges
        self.aug_graph = PairwiseGraphHodge(
            k_models=self.k + 1, edges=self.aug_edges, allow_bridges=False
        )
        self.edge_weights = np.concatenate(
            [
                np.ones(len(self.cand_edges), dtype=np.float64),
                np.full(self.k, self.anchor_weight, dtype=np.float64),
            ]
        )
        # Precompute weighted Laplacian pseudoinverse for fast batch evaluation
        W = self.edge_weights
        L_w = (self.aug_graph.B.T * W[None, :]) @ self.aug_graph.B
        eigvals, eigvecs = np.linalg.eigh(L_w)
        tol = 1e-10 * max(float(np.max(eigvals)), 1.0)
        inv_eigs = np.where(eigvals > tol, 1.0 / np.maximum(eigvals, 1e-12), 0.0)
        self._L_w_pinv = (eigvecs * inv_eigs[None, :]) @ eigvecs.T

    def project_and_holonomy(
        self, r_cand: np.ndarray, r_anc: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Compute anchored Hodge potentials and weighted anchored cycle holonomy."""
        rc = np.asarray(r_cand, dtype=np.float64)
        ra = np.asarray(r_anc, dtype=np.float64)
        if rc.ndim == 1:
            rc = rc[None, :]
        if ra.ndim == 1:
            ra = ra[None, :]
        r_aug = np.concatenate([rc, ra], axis=1)
        w = self.edge_weights
        s_aug = ((r_aug * w[None, :]) @ self.aug_graph.B) @ self._L_w_pinv.T
        r_grad = s_aug @ self.aug_graph.B.T
        r_curl = r_aug - r_grad
        h_anc = np.sqrt(np.sum(w[None, :] * (r_curl**2), axis=1))
        # Candidate potentials centered to zero-sum
        s_cand = s_aug[:, : self.k]
        s_cand = s_cand - np.mean(s_cand, axis=1, keepdims=True)
        return {
            "s_cand": s_cand,
            "s_aug": s_aug,
            "r_curl": r_curl,
            "h_anc": h_anc,
            "probs_cand": self.cand_graph.posteriors_from_s(s_cand),
        }

    def theoretical_coherent_shift_holonomy(self, b: np.ndarray) -> float:
        """Exact closed-form anchored holonomy norm for candidate shift delta_r_E = B b."""
        b_vec = np.asarray(b, dtype=np.float64).reshape(-1)
        b_c = b_vec - np.mean(b_vec)
        L_G = self.cand_graph.L
        w0 = self.anchor_weight
        val = float(w0 * (b_c @ (L_G @ np.linalg.solve(L_G + w0 * np.eye(self.k), b_c))))
        return float(np.sqrt(max(val, 0.0)))
