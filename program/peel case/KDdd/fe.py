from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .config import RunConfig
from .mesh import MeshData
from .projectors import PhysicsParams

class SparseLinearSolver(Protocol):
    def solve(self, rhs: np.ndarray) -> np.ndarray:
        ...


@dataclass(slots=True)
class MaterialParams:
    E_mod: float
    nu: float
    C10: float
    D1: float
    Kref_s: np.ndarray
    Kref_w: np.ndarray
    Kref_int: np.ndarray
    Kref_s_inv: np.ndarray
    Kref_w_inv: np.ndarray
    Kref_int_inv: np.ndarray
    K_mem: np.ndarray
    K_mem_inv: np.ndarray
    F_ref_memb: np.ndarray
    P_res_memb: np.ndarray
    physics: PhysicsParams


@dataclass(slots=True)
class BulkPrecomp:
    en_pos: np.ndarray
    edof: np.ndarray
    xy_elem: np.ndarray
    Bm: np.ndarray
    Bm_t: np.ndarray
    F_ref: np.ndarray
    vol: np.ndarray
    elem_ids: np.ndarray


@dataclass(slots=True)
class InterfacePrecomp:
    en_pos: np.ndarray
    edof: np.ndarray
    xy_elem: np.ndarray
    Bm_coh: np.ndarray
    Bm_coh_t: np.ndarray
    Bm_m: np.ndarray
    Bm_m_t: np.ndarray
    mat_gtol: np.ndarray
    F_ref_global: np.ndarray
    F_ref_local: np.ndarray
    vol: np.ndarray
    elem_ids: np.ndarray


@dataclass(slots=True)
class FEPrecomp:
    PHI: np.ndarray
    detJcbn: np.ndarray
    bulk_strong: BulkPrecomp
    bulk_weak: BulkPrecomp
    interface: InterfacePrecomp
    barK_M: sp.csc_matrix


@dataclass(slots=True)
class CouplingInfo:
    mode: str
    T_cpl: sp.csr_matrix
    rep_eff: np.ndarray
    ndof_full: int
    ndof_eff: int
    barK_eff: sp.csc_matrix
    pmu: np.ndarray
    fmu: np.ndarray
    flu: np.ndarray
    prescribed_right_dofs_eff: np.ndarray


@dataclass(slots=True)
class StateBundle:
    F_s: np.ndarray
    P_s: np.ndarray
    F_w: np.ndarray
    P_w: np.ndarray
    delta: np.ndarray
    trac: np.ndarray
    F_m: np.ndarray
    P_m: np.ndarray
    d_int: np.ndarray
    kappa_int: np.ndarray
    damage_driver_int: np.ndarray
    # KDTree nearest-neighbour indices (flattened over [elem, gp]).
    # Initialized to -1 → first iteration always reports "changed" so all
    # integration points are flagged unconverged on iter 1, matching prior behaviour.
    idx_s: np.ndarray
    idx_w: np.ndarray
    idx_int: np.ndarray
    idx_m: np.ndarray

    def copy(self) -> "StateBundle":
        """
        创建当前状态包的深拷贝。

        Returns:
            StateBundle: 包含相同数据的新状态包实例。
        """
        return StateBundle(
            F_s=self.F_s.copy(),
            P_s=self.P_s.copy(),
            F_w=self.F_w.copy(),
            P_w=self.P_w.copy(),
            delta=self.delta.copy(),
            trac=self.trac.copy(),
            F_m=self.F_m.copy(),
            P_m=self.P_m.copy(),
            d_int=self.d_int.copy(),
            kappa_int=self.kappa_int.copy(),
            damage_driver_int=self.damage_driver_int.copy(),
            idx_s=self.idx_s.copy(),
            idx_w=self.idx_w.copy(),
            idx_int=self.idx_int.copy(),
            idx_m=self.idx_m.copy(),
        )


def build_material_params(cfg: RunConfig, physics: PhysicsParams) -> MaterialParams:
    """
    根据运行配置和物理参数计算有限元所需的材料刚度和预计算矩阵。

    Args:
        cfg (RunConfig): 运行配置对象。
        physics (PhysicsParams): 从配置文件加载的物理参数。

    Returns:
        MaterialParams: 包含各向同性参考刚度、膜刚度及其逆矩阵的参数对象。
    """
    # 供 oracle 和后处理使用的 Neo-Hookean 参数：
    #   mu = E / (2(1+nu)),  K = E / (3(1-2nu))
    #   C10 = mu / 2,        D1 = 2 / K
    mu_val = cfg.E_mod / (2.0 * (1.0 + cfg.nu))
    bulk_k_val = cfg.E_mod / (3.0 * (1.0 - 2.0 * cfg.nu))
    c10 = mu_val / 2.0
    d1 = 2.0 / bulk_k_val

    # 各向同性 DD 参考度量，向量化顺序为 [11, 12, 21, 22]。
    def _bulk_ref_matrix(nu_val: float, safe_modulus: float) -> np.ndarray:
        k_11 = (1.0 - nu_val) / ((1.0 + nu_val) * (1.0 - 2.0 * nu_val))
        k_12 = nu_val / ((1.0 + nu_val) * (1.0 - 2.0 * nu_val))
        k_33 = 1.0 / (2.0 * (1.0 + nu_val))
        k_bulk = np.zeros((4, 4), dtype=np.float64)
        k_bulk[0, 0] = k_11
        k_bulk[0, 3] = k_12
        k_bulk[3, 0] = k_12
        k_bulk[3, 3] = k_11
        metric_mode = str(getattr(cfg, "bulk_metric_mode", "full_f")).strip().lower()
        if metric_mode in {"symmetric_strain", "symmetric", "objective_small_strain"}:
            regularization = max(float(getattr(cfg, "bulk_metric_skew_factor", 1.0)), 1.0e-8)
            k_bulk[1, 1] = k_33 * (1.0 + regularization)
            k_bulk[1, 2] = k_33 * (1.0 - regularization)
            k_bulk[2, 1] = k_33 * (1.0 - regularization)
            k_bulk[2, 2] = k_33 * (1.0 + regularization)
        else:
            k_bulk[1, 1] = k_33
            k_bulk[2, 2] = k_33
        return k_bulk * safe_modulus

    nu_s = cfg.nu if cfg.nu_strong is None else float(cfg.nu_strong)
    nu_w = cfg.nu if cfg.nu_weak is None else float(cfg.nu_weak)
    safe_s = cfg.Safe_Modulus_bulk if cfg.Safe_Modulus_bulk_strong is None else float(cfg.Safe_Modulus_bulk_strong)
    safe_w = cfg.Safe_Modulus_bulk if cfg.Safe_Modulus_bulk_weak is None else float(cfg.Safe_Modulus_bulk_weak)

    kref_s = _bulk_ref_matrix(nu_s, safe_s)
    kref_w = _bulk_ref_matrix(nu_w, safe_w)
    if cfg.cohesive_kref_mode == "physical":
        kref_int = np.diag([physics.cohesive_kt, physics.cohesive_kn]).astype(np.float64)
    else:
        kt_ref = cfg.Safe_Modulus_Coh_t if cfg.Safe_Modulus_Coh_t is not None else cfg.Safe_Modulus_Coh
        kn_ref = cfg.Safe_Modulus_Coh_n if cfg.Safe_Modulus_Coh_n is not None else cfg.Safe_Modulus_Coh
        kref_int = np.diag([kt_ref, kn_ref]).astype(np.float64)

    # 膜层度量只激活面内自由度 [0, 2]。
    # memb_mode="off" 是严格无 membrane 工况：不把 membrane 参考刚度装入全局线性系统。
    k_mem = np.zeros((4, 4), dtype=np.float64)
    if cfg.memb_mode != "off" and cfg.Safe_Modulus_memb > 0.0:
        k_mem[0, 0] = cfg.Safe_Modulus_memb
        k_mem[2, 2] = cfg.Safe_Modulus_memb
        k_mem[1, 1] = 1.0e-6
        k_mem[3, 3] = 1.0e-6

    k_mem_inv = np.zeros((4, 4), dtype=np.float64)
    if cfg.memb_mode != "off" and cfg.Safe_Modulus_memb > 1.0e-12:
        k_mem_inv[0, 0] = 1.0 / cfg.Safe_Modulus_memb
        k_mem_inv[2, 2] = 1.0 / cfg.Safe_Modulus_memb

    f_ref_memb = np.zeros(4, dtype=np.float64)
    f_ref_memb[0] = 1.0
    f_ref_memb[3] = 1.0
    p_res_memb = np.zeros(4, dtype=np.float64)
    if cfg.memb_mode != "off" and cfg.Safe_Modulus_memb > 0.0 and abs(float(cfg.memb_prestretch) - 1.0) > 1.0e-14:
        p_res_memb[[0, 2]] = membrane_oracle(
            np.asarray([float(cfg.memb_prestretch), 0.0], dtype=np.float64),
            physics.membrane_mu,
            physics.membrane_lambda,
        )

    return MaterialParams(
        E_mod=cfg.E_mod,
        nu=cfg.nu,
        C10=c10,
        D1=d1,
        Kref_s=kref_s,
        Kref_w=kref_w,
        Kref_int=kref_int,
        Kref_s_inv=np.linalg.inv(kref_s),
        Kref_w_inv=np.linalg.inv(kref_w),
        Kref_int_inv=np.diag([1.0 / max(kref_int[0, 0], 1.0e-12), 1.0 / max(kref_int[1, 1], 1.0e-12)]),
        K_mem=k_mem,
        K_mem_inv=k_mem_inv,
        F_ref_memb=f_ref_memb,
        P_res_memb=p_res_memb,
        physics=physics,
    )


def gauss_quadrature(ngp: int, ngp_int: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    生成单元和界面的高斯积分点及其权重。

    Args:
        ngp (int): 体单元的高斯点总数（需为平方数，如 4, 9, 16）。
        ngp_int (int): 界面（一维）的高斯点数。

    Returns:
        tuple: (体单元积分点, 体单元权重, 界面积分点, 界面权重)。
    """
    if ngp == 4:
        a = 0.577350269189626
        glz = np.asarray([[-a, -a], [a, -a], [a, a], [-a, a]], dtype=np.float64)
        glw = np.ones(4, dtype=np.float64)
    else:
        n1d = int(round(math.sqrt(ngp)))
        if n1d * n1d != ngp:
            raise ValueError(f"Unsupported ngp={ngp}. Expected a square number.")
        pts, wts = np.polynomial.legendre.leggauss(n1d)
        glz_list = []
        glw_list = []
        for eta_idx, eta in enumerate(pts):
            for xi_idx, xi in enumerate(pts):
                glz_list.append([xi, eta])
                glw_list.append(wts[xi_idx] * wts[eta_idx])
        glz = np.asarray(glz_list, dtype=np.float64)
        glw = np.asarray(glw_list, dtype=np.float64)

    if ngp_int == 2:
        gp = np.asarray([0.577350269189626, -0.577350269189626], dtype=np.float64)
        gw = np.ones(2, dtype=np.float64)
    else:
        gp, gw = np.polynomial.legendre.leggauss(ngp_int)
        gp = gp.astype(np.float64)
        gw = gw.astype(np.float64)
    return glz, glw, gp, gw


def shape_functions(glz: np.ndarray, gp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    计算所有高斯积分点处的 Q4 单元形函数值及其偏导数。

    Args:
        glz (np.ndarray): 体单元的高斯积分点。
        gp (np.ndarray): 界面高斯积分点。

    Returns:
        tuple: (形函数矩阵 PHI, 形函数导数矩阵 dPHI)。
    """
    ngp = glz.shape[0]
    phi = np.zeros((ngp, 4), dtype=np.float64)
    dphi = np.zeros((ngp, 4, 2), dtype=np.float64)
    for gs in range(ngp):
        z = glz[gs, 0]
        e = glz[gs, 1]
        phi[gs, 0] = 0.25 * (1.0 - z) * (1.0 - e)
        phi[gs, 1] = 0.25 * (1.0 + z) * (1.0 - e)
        phi[gs, 2] = 0.25 * (1.0 + z) * (1.0 + e)
        phi[gs, 3] = 0.25 * (1.0 - z) * (1.0 + e)

        dphi[gs, 0, 0] = -0.25 * (1.0 - e)
        dphi[gs, 0, 1] = -0.25 * (1.0 - z)
        dphi[gs, 1, 0] = 0.25 * (1.0 - e)
        dphi[gs, 1, 1] = -0.25 * (1.0 + z)
        dphi[gs, 2, 0] = 0.25 * (1.0 + e)
        dphi[gs, 2, 1] = 0.25 * (1.0 + z)
        dphi[gs, 3, 0] = -0.25 * (1.0 + e)
        dphi[gs, 3, 1] = 0.25 * (1.0 - z)
    return phi, dphi


def classify_elements(mesh: MeshData) -> tuple[np.ndarray, np.ndarray]:
    """
    根据网格定义，将单元分类为强侧、弱侧或界面单元。

    Args:
        mesh (MeshData): 网格数据。

    Returns:
        tuple: (单元类型数组, 单元在各自集合中的局部索引数组)。
               类型定义：1-强侧体, 2-弱侧体, 3-界面。
    """
    ele_type = np.zeros(mesh.tne, dtype=np.int64)
    ele_local_idx = -np.ones(mesh.tne, dtype=np.int64)
    strong_ids = set(int(val) for val in mesh.ele_left.tolist())
    weak_ids = set(int(val) for val in mesh.ele_right.tolist())
    int_ids = set(int(val) for val in mesh.ele_int.tolist())

    num_strong = 0
    num_weak = 0
    num_int = 0
    for en, eid in enumerate(mesh.element_ids.tolist()):
        if eid in strong_ids:
            ele_type[en] = 1
            ele_local_idx[en] = num_strong
            num_strong += 1
        elif eid in weak_ids:
            ele_type[en] = 2
            ele_local_idx[en] = num_weak
            num_weak += 1
        elif eid in int_ids:
            ele_type[en] = 3
            ele_local_idx[en] = num_int
            num_int += 1
    return ele_type, ele_local_idx


def edof_from_node_pos(node_pos: np.ndarray) -> np.ndarray:
    """
    从单元节点位置计算对应的自由度（DOF）索引。
    假设每个节点有 2 个自由度（u_x, u_y）。

    Args:
        node_pos (np.ndarray): 单元节点在全局节点数组中的偏移量。

    Returns:
        np.ndarray: 自由度索引序列。
    """
    edof = np.zeros(2 * node_pos.size, dtype=np.int64)
    edof[0::2] = 2 * node_pos
    edof[1::2] = 2 * node_pos + 1
    return edof


def mesh_xy_vector(xy_nodes: np.ndarray) -> np.ndarray:
    """
    将网格节点坐标数组展开为向量，顺序为全局自由度顺序 [x1, y1, x2, y2, ...]。

    Args:
        xy_nodes (np.ndarray): 节点坐标数组 (N, 2)。

    Returns:
        np.ndarray: 展开后的坐标向量。
    """
    return np.reshape(xy_nodes.T, -1, order="F")


def build_bulk_bm(bc: np.ndarray) -> np.ndarray:
    """
    构造用于计算变形梯度向量化分量 [F11, F12, F21, F22] 的 B 矩阵。
    F_vec = B_m^T * x_ele.

    Args:
        bc (np.ndarray): 形函数对物理坐标的导数矩阵 dN/dX (4, 2)。

    Returns:
        np.ndarray: B 矩阵 (8, 4)。
    """
    # 向量化运动学：
    #   F_vec = B^T x,  F_vec = [F11, F12, F21, F22]
    bm = np.zeros((8, 4), dtype=np.float64)
    bm[0::2, 0] = bc[:, 0]
    bm[0::2, 1] = bc[:, 1]
    bm[1::2, 2] = bc[:, 0]
    bm[1::2, 3] = bc[:, 1]
    return bm


def build_fe_precomp(mesh: MeshData, cfg: RunConfig, mats: MaterialParams, ele_type: np.ndarray, ele_local_idx: np.ndarray) -> FEPrecomp:
    """
    预计算所有单元的几何信息、B 矩阵、体积（面积）积分权重以及参考刚度矩阵。
    构造全局线性刚度矩阵 barK_M。

    Args:
        mesh (MeshData): 网格数据。
        cfg (RunConfig): 运行配置。
        mats (MaterialParams): 材料参数。
        ele_type (np.ndarray): 单元分类。
        ele_local_idx (np.ndarray): 单元局部索引。

    Returns:
        FEPrecomp: 包含所有预计算数据和全局参考刚度矩阵的对象。
    """
    glz, glw, gp, gw = gauss_quadrature(cfg.ngp, cfg.ngp_int)
    phi, dphi = shape_functions(glz, gp)
    alpha_m = float(cfg.alpha) if cfg.alpha_m is None else float(cfg.alpha_m)

    strong_count = int(np.sum(ele_type == 1))
    weak_count = int(np.sum(ele_type == 2))
    int_count = int(np.sum(ele_type == 3))

    strong_bm = np.zeros((strong_count, cfg.ngp, 8, 4), dtype=np.float64)
    weak_bm = np.zeros((weak_count, cfg.ngp, 8, 4), dtype=np.float64)
    strong_vol = np.zeros((strong_count, cfg.ngp), dtype=np.float64)
    weak_vol = np.zeros((weak_count, cfg.ngp), dtype=np.float64)
    strong_xy = np.zeros((strong_count, 8), dtype=np.float64)
    weak_xy = np.zeros((weak_count, 8), dtype=np.float64)
    strong_edof = np.zeros((strong_count, 8), dtype=np.int64)
    weak_edof = np.zeros((weak_count, 8), dtype=np.int64)
    strong_en_pos = np.zeros(strong_count, dtype=np.int64)
    weak_en_pos = np.zeros(weak_count, dtype=np.int64)

    int_xy = np.zeros((int_count, 8), dtype=np.float64)
    int_edof = np.zeros((int_count, 8), dtype=np.int64)
    int_en_pos = np.zeros(int_count, dtype=np.int64)
    bm_coh = np.zeros((int_count, cfg.ngp_int, 8, 2), dtype=np.float64)
    bm_m = np.zeros((int_count, cfg.ngp_int, 8, 4), dtype=np.float64)
    mat_gtol = np.zeros((int_count, cfg.ngp_int, 4, 4), dtype=np.float64)
    int_vol = np.zeros((int_count, cfg.ngp_int), dtype=np.float64)

    detJcbn = np.zeros((mesh.tne, max(cfg.ngp, cfg.ngp_int)), dtype=np.float64)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    dN_der = np.asarray([-0.5, 0.5], dtype=np.float64)
    ll = np.asarray(
        [
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    d_mid_shape = np.asarray([[-0.5, 0.0, 0.5, 0.0], [0.0, -0.5, 0.0, 0.5]], dtype=np.float64)

    for en in range(mesh.tne):
        gnn_pos = mesh.element_node_pos[en]
        xy_nodes = mesh.xy[gnn_pos, :]
        xy_vec = mesh_xy_vector(xy_nodes)
        edof = edof_from_node_pos(gnn_pos)
        local_idx = int(ele_local_idx[en])
        ke = np.zeros((8, 8), dtype=np.float64)

        if ele_type[en] in {1, 2}:
            target_bm = strong_bm if ele_type[en] == 1 else weak_bm
            target_vol = strong_vol if ele_type[en] == 1 else weak_vol
            target_xy = strong_xy if ele_type[en] == 1 else weak_xy
            target_edof = strong_edof if ele_type[en] == 1 else weak_edof
            target_en = strong_en_pos if ele_type[en] == 1 else weak_en_pos
            kref = mats.Kref_s if ele_type[en] == 1 else mats.Kref_w

            target_xy[local_idx] = xy_vec
            target_edof[local_idx] = edof
            target_en[local_idx] = en

            for gs in range(cfg.ngp):
                jcbn = xy_nodes.T @ dphi[gs]
                det_j = float(np.linalg.det(jcbn))
                # 形函数空间导数：dN/dX = dN/dxi * J^{-1}
                bc = dphi[gs] @ np.linalg.inv(jcbn)
                bm = build_bulk_bm(bc)
                vol = glw[gs] * det_j
                target_bm[local_idx, gs] = bm
                target_vol[local_idx, gs] = vol
                detJcbn[en, gs] = det_j
                # 参考刚度块：
                #   K_e = \int B K_ref B^T dV
                ke += bm @ kref @ bm.T * vol

        if ele_type[en] == 3:
            int_xy[local_idx] = xy_vec
            int_edof[local_idx] = edof
            int_en_pos[local_idx] = en

            rm = np.zeros((4, 8), dtype=np.float64)
            rm[0, 0] = 1.0 - alpha_m
            rm[0, 6] = alpha_m
            rm[1, 1] = 1.0 - alpha_m
            rm[1, 7] = alpha_m
            rm[2, 2] = 1.0 - alpha_m
            rm[2, 4] = alpha_m
            rm[3, 3] = 1.0 - alpha_m
            rm[3, 5] = alpha_m

            d_n_1 = (1.0 - alpha_m) * xy_nodes[0, 0] + alpha_m * xy_nodes[3, 0]
            d_n_2 = (1.0 - alpha_m) * xy_nodes[0, 1] + alpha_m * xy_nodes[3, 1]
            d_n_3 = (1.0 - alpha_m) * xy_nodes[1, 0] + alpha_m * xy_nodes[2, 0]
            d_n_4 = (1.0 - alpha_m) * xy_nodes[1, 1] + alpha_m * xy_nodes[2, 1]
            d_x = d_n_3 - d_n_1
            d_y = d_n_4 - d_n_2
            el_length = math.hypot(d_x, d_y)
            cos_a = d_x / el_length
            sin_a = d_y / el_length

            # 从整体坐标系旋转到局部切向-法向坐标系。
            r2 = np.asarray([[cos_a, sin_a], [-sin_a, cos_a]], dtype=np.float64)
            n_shear = np.asarray([[cos_a**2, sin_a * cos_a], [sin_a * cos_a, sin_a**2]], dtype=np.float64)
            i_ebar = np.zeros((4, 4), dtype=np.float64)
            i_ebar[0:2, 0:2] = n_shear
            i_ebar[2:4, 2:4] = n_shear

            rr = np.zeros((8, 8), dtype=np.float64)
            for i_node in range(4):
                rr[2 * i_node : 2 * i_node + 2, 2 * i_node : 2 * i_node + 2] = r2

            for gs in range(cfg.ngp_int):
                z = gp[gs]
                n1 = 0.5 * (1.0 - z)
                n2 = 0.5 * (1.0 + z)
                nn = np.asarray([[n1, 0.0, n2, 0.0], [0.0, n1, 0.0, n2]], dtype=np.float64)
                dXdeta = d_mid_shape @ rm @ xy_vec
                aa1 = dXdeta[0]
                aa2 = dXdeta[1]
                # 一维界面映射：dN/dX = dN/deta * deta/dX
                detadX = np.asarray([aa1 / (aa1**2 + aa2**2), aa2 / (aa1**2 + aa2**2)], dtype=np.float64)
                dNdX = dN_der[:, None] * detadX[None, :]

                dNebardXebar = np.zeros((4, 4), dtype=np.float64)
                dNebardXebar[0, 0] = dNdX[0, 0]
                dNebardXebar[0, 2] = dNdX[1, 0]
                dNebardXebar[1, 0] = dNdX[0, 1]
                dNebardXebar[1, 2] = dNdX[1, 1]
                dNebardXebar[2, 1] = dNdX[0, 0]
                dNebardXebar[2, 3] = dNdX[1, 0]
                dNebardXebar[3, 1] = dNdX[0, 1]
                dNebardXebar[3, 3] = dNdX[1, 1]

                d_mid_x = -0.5 * d_n_1 + 0.5 * d_n_3
                d_mid_y = -0.5 * d_n_2 + 0.5 * d_n_4
                det_j = math.hypot(d_mid_x, d_mid_y)

                tt = (nn @ ll @ rr).T
                b_bend = None
                if cfg.interface_bending_modulus_t > 0.0 or cfg.interface_bending_modulus_n > 0.0:
                    dnn_ds = np.asarray(
                        [
                            [dN_der[0] / det_j, 0.0, dN_der[1] / det_j, 0.0],
                            [0.0, dN_der[0] / det_j, 0.0, dN_der[1] / det_j],
                        ],
                        dtype=np.float64,
                    )
                    b_bend = (dnn_ds @ ll @ rr).T

                # 作用在向量化 2x2 膜张量上的旋转矩阵。
                # 映射计算 F_local(vec) = Rot * F_global(vec)
                rot = np.asarray(
                    [
                        [cos_a**2, cos_a * sin_a, cos_a * sin_a, sin_a**2],
                        [-sin_a * cos_a, cos_a**2, -sin_a**2, cos_a * sin_a],
                        [-sin_a * cos_a, -sin_a**2, cos_a**2, cos_a * sin_a],
                        [sin_a**2, -cos_a * sin_a, -cos_a * sin_a, cos_a**2],
                    ],
                    dtype=np.float64,
                )

                if cfg.membrane_tangent_projector_enabled:
                    tt2 = (i_ebar @ dNebardXebar @ rm).T
                else:
                    tt2 = (dNebardXebar @ rm).T # 已经移除 i_ebar，Bm 在全局系下

                bm_coh[local_idx, gs] = tt
                bm_m[local_idx, gs] = tt2
                mat_gtol[local_idx, gs] = rot
                int_vol[local_idx, gs] = gw[gs] * det_j
                detJcbn[en, gs] = det_j

                # 界面刚度：
                #   K_e = \int B_coh K_coh B_coh^T dS
                #       + \int B_mem R^T K_mem R B_mem^T dS
                ke += tt @ mats.Kref_int @ tt.T * int_vol[local_idx, gs]
                if b_bend is not None:
                    k_bend = np.diag(
                        [
                            max(float(cfg.interface_bending_modulus_t), 0.0),
                            max(float(cfg.interface_bending_modulus_n), 0.0),
                        ]
                    )
                    ke += b_bend @ k_bend @ b_bend.T * int_vol[local_idx, gs]
                ke += tt2 @ rot.T @ mats.K_mem @ rot @ tt2.T * int_vol[local_idx, gs]

        row_idx = np.repeat(edof, edof.size)
        col_idx = np.tile(edof, edof.size)
        rows.append(row_idx)
        cols.append(col_idx)
        vals.append(ke.reshape(-1))

    strong_bm_t = np.transpose(strong_bm, (0, 1, 3, 2))
    weak_bm_t = np.transpose(weak_bm, (0, 1, 3, 2))
    bm_coh_t = np.transpose(bm_coh, (0, 1, 3, 2))
    bm_m_t = np.transpose(bm_m, (0, 1, 3, 2))

    strong_f_ref = np.einsum("egki,ei->egk", strong_bm_t, strong_xy) if strong_count else np.zeros((0, cfg.ngp, 4))
    weak_f_ref = np.einsum("egki,ei->egk", weak_bm_t, weak_xy) if weak_count else np.zeros((0, cfg.ngp, 4))
    int_f_ref_global = np.einsum("egki,ei->egk", bm_m_t, int_xy) if int_count else np.zeros((0, cfg.ngp_int, 4))
    int_f_ref_local = np.einsum("egab,egb->ega", mat_gtol, int_f_ref_global) if int_count else np.zeros((0, cfg.ngp_int, 4))

    barK = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(2 * mesh.tnn, 2 * mesh.tnn),
    )

    return FEPrecomp(
        PHI=phi,
        detJcbn=detJcbn,
        bulk_strong=BulkPrecomp(strong_en_pos, strong_edof, strong_xy, strong_bm, strong_bm_t, strong_f_ref, strong_vol, mesh.element_ids[strong_en_pos] if strong_count else np.zeros(0, dtype=np.int64)),
        bulk_weak=BulkPrecomp(weak_en_pos, weak_edof, weak_xy, weak_bm, weak_bm_t, weak_f_ref, weak_vol, mesh.element_ids[weak_en_pos] if weak_count else np.zeros(0, dtype=np.int64)),
        interface=InterfacePrecomp(int_en_pos, int_edof, int_xy, bm_coh, bm_coh_t, bm_m, bm_m_t, mat_gtol, int_f_ref_global, int_f_ref_local, int_vol, mesh.element_ids[int_en_pos] if int_count else np.zeros(0, dtype=np.int64)),
        barK_M=barK,
    )


def reduce_full_vector(vec: np.ndarray, rep_eff: np.ndarray, ndof_eff: int) -> np.ndarray:
    """
    根据节点耦合缩并矩阵，将完整自由度向量映射（缩减）到有效自由度向量。
    常用于处理 y 方向位移耦合。

    Args:
        vec (np.ndarray): 完整自由度向量。
        rep_eff (np.ndarray): 全局自由度到有效自由度的索引映射。
        ndof_eff (int): 有效自由度总数。

    Returns:
        np.ndarray: 缩减后的向量。
    """
    reduced = np.zeros(ndof_eff, dtype=np.float64)
    if vec.size:
        np.add.at(reduced, rep_eff, vec)
    return reduced


def add_element_forces(global_vec: np.ndarray, edof: np.ndarray, elem_force: np.ndarray) -> None:
    """
    将单元力矢量累加到全局力矢量中。

    Args:
        global_vec (np.ndarray): 全局力矢量（原地修改）。
        edof (np.ndarray): 单元自由度索引。
        elem_force (np.ndarray): 单元力矢量。
    """
    if edof.size == 0:
        return
    np.add.at(global_vec, edof.reshape(-1), elem_force.reshape(-1))


def vector_norm_last(a: np.ndarray) -> np.ndarray:
    """
    计算数组最后一维的欧几里得范数。

    Args:
        a (np.ndarray): 输入数组。

    Returns:
        np.ndarray: 范数结果，维度比输入少一维。
    """
    return np.sqrt(np.sum(a * a, axis=-1))


# =============================================================================
# 运动学与物理量计算 (Kinematics & Physics)
# =============================================================================

def quantize_damage_up(d: float, grid_n: int) -> float:
    d = float(np.clip(d, 0.0, 1.0))
    if grid_n <= 1:
        return d
    grid = np.linspace(0.0, 1.0, int(grid_n), dtype=np.float64)
    idx = int(np.searchsorted(grid, d, side="left"))
    idx = min(idx, grid.size - 1)
    return float(grid[idx])


def matlab_damage_energy(delta: np.ndarray, kt: float, kn: float, damage_in_compression: bool) -> np.ndarray:
    dt = delta[..., 0]
    dn = delta[..., 1]
    dn_eff = dn if damage_in_compression else np.maximum(dn, 0.0)
    return 0.5 * kt * dt * dt + 0.5 * kn * dn_eff * dn_eff


def matlab_energy_damage_update(
    delta: np.ndarray,
    d_old: float,
    d_lb: float,# 下限损伤值，计算方式为：d_lb = 1.0 - (Y0 / (b * psi_max)) ** (1.0 / (b - 1.0))，其中 psi_max 是预设的最大损伤能量。
    Y0: float,
    b: float,
    kt: float,
    kn: float,
    damage_in_compression: bool,
    quantize: bool,
    grid_n: int,
) -> tuple[float, float, float]:
    psi = float(matlab_damage_energy(delta[None, :], kt, kn, damage_in_compression)[0])
    if psi <= 1.0e-16 or psi <= Y0 / b:
        d_req = 0.0
    else:
        d_req = 1.0 - (Y0 / (b * psi)) ** (1.0 / (b - 1.0))
    d_new = min(1.0, max(float(d_lb), float(d_old), float(d_req)))
    if quantize:
        d_new = quantize_damage_up(d_new, grid_n)
    F_dam = b * max(1.0 - d_new, 0.0) ** (b - 1.0) * psi
    return d_new, psi, F_dam


def cohesive_damage_scales(
    delta: np.ndarray,
    d: np.ndarray,
    exponent: float,
    damage_in_compression: bool,
) -> np.ndarray:
    base = np.power(np.maximum(1.0 - d, 0.0), exponent)
    scale_t = base
    if damage_in_compression:
        scale_n = base
    else:
        # 法向分量索引为 1
        scale_n = np.where(delta[..., 1] > 0.0, base, 1.0)
    return np.stack([scale_t, scale_n], axis=-1)


def effective_traction_from_physical(
    trac: np.ndarray,
    d: np.ndarray,
    delta: np.ndarray,
    exponent: float,
    damage_in_compression: bool,
    eps: float,
) -> np.ndarray:
    scale = cohesive_damage_scales(delta, d, exponent, damage_in_compression)
    return trac / np.maximum(scale, eps)


def physical_traction_from_effective(
    trac_eff: np.ndarray,
    d: np.ndarray,
    delta: np.ndarray,
    exponent: float,
    damage_in_compression: bool,
) -> np.ndarray:
    scale = cohesive_damage_scales(delta, d, exponent, damage_in_compression)
    return trac_eff * scale


def compute_bulk_kinematics(U_ele: np.ndarray, pre_bulk: BulkPrecomp) -> np.ndarray:
    """
    根据当前位移计算体单元积分点的变形梯度 F。
    公式: F = B_m^T * U_e + I (或者是直接从坐标计算，这里 U_e 是位移)
    注意：在 MEDD 中，F 往往是基于全坐标或增量位移构造的。
    """
    if U_ele.size == 0:
        return np.zeros((0, pre_bulk.Bm_t.shape[1], 4))
    return np.einsum("egki,ei->egk", pre_bulk.Bm_t, U_ele)


def compute_cohesive_kinematics(U_ele: np.ndarray, pre_int: InterfacePrecomp) -> np.ndarray:
    """
    计算界面单元的开裂位移跳跃 delta。
    公式: delta = B_coh^T * U_e
    """
    if U_ele.size == 0:
        return np.zeros((0, pre_int.Bm_coh_t.shape[1], 2))
    return np.einsum("egki,ei->egk", pre_int.Bm_coh_t, U_ele)


def compute_current_corotational_cohesive_kinematics(
    mesh: MeshData,
    pre_int: InterfacePrecomp,
    displacement: np.ndarray,
    alpha_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return local gaps and the current co-rotational cohesive operator.

    The tangent/normal basis follows the current cohesive midline.  Derivatives
    of that frame are intentionally omitted, matching the secant convention
    used by the main solver rather than a fully consistent geometric tangent.
    """
    shape = pre_int.vol.shape
    delta = np.zeros((shape[0], shape[1], 2), dtype=np.float64)
    bm = np.zeros((shape[0], shape[1], 8, 2), dtype=np.float64)
    vol = pre_int.vol.copy()
    if pre_int.edof.shape[0] == 0:
        return delta, bm, vol

    gp, _ = np.polynomial.legendre.leggauss(shape[1])
    jump_operator = np.asarray(
        [
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    u_full = np.asarray(displacement, dtype=np.float64).reshape(-1)
    for local, element_position in enumerate(pre_int.en_pos.tolist()):
        node_positions = mesh.element_node_pos[int(element_position)]
        reference_xy = mesh.xy[node_positions]
        u_elem = u_full[pre_int.edof[int(local)]]
        current_xy = reference_xy + u_elem.reshape(4, 2)

        reference_tangent = (
            (1.0 - alpha_m) * (reference_xy[1] - reference_xy[0])
            + alpha_m * (reference_xy[2] - reference_xy[3])
        )
        current_tangent = (
            (1.0 - alpha_m) * (current_xy[1] - current_xy[0])
            + alpha_m * (current_xy[2] - current_xy[3])
        )
        reference_length = float(np.linalg.norm(reference_tangent))
        current_length = float(np.linalg.norm(current_tangent))
        if reference_length <= 1.0e-14 or current_length <= 1.0e-14:
            bm[int(local)] = pre_int.Bm_coh[int(local)]
            vol[int(local)] = pre_int.vol[int(local)]
            delta[int(local)] = np.einsum(
                "gki,i->gk",
                pre_int.Bm_coh_t[int(local)],
                u_elem,
            )
            continue

        tangent = current_tangent / current_length
        normal = np.asarray([-tangent[1], tangent[0]], dtype=np.float64)
        reference_normal = (
            np.asarray(
                [-reference_tangent[1], reference_tangent[0]],
                dtype=np.float64,
            )
            / reference_length
        )
        if float(np.dot(normal, reference_normal)) < 0.0:
            tangent = -tangent
            normal = -normal
        rotation_2d = np.asarray(
            [[tangent[0], tangent[1]], [normal[0], normal[1]]],
            dtype=np.float64,
        )
        rotation = np.zeros((8, 8), dtype=np.float64)
        for node in range(4):
            rotation[2 * node : 2 * node + 2, 2 * node : 2 * node + 2] = (
                rotation_2d
            )

        for gp_id, coordinate in enumerate(gp.tolist()):
            shape_1 = 0.5 * (1.0 - float(coordinate))
            shape_2 = 0.5 * (1.0 + float(coordinate))
            interpolation = np.asarray(
                [
                    [shape_1, 0.0, shape_2, 0.0],
                    [0.0, shape_1, 0.0, shape_2],
                ],
                dtype=np.float64,
            )
            current_bm = (interpolation @ jump_operator @ rotation).T
            bm[int(local), int(gp_id)] = current_bm
            delta[int(local), int(gp_id)] = current_bm.T @ u_elem
    return delta, bm, vol


def compute_membrane_kinematics(U_ele: np.ndarray, pre_int: InterfacePrecomp) -> tuple[np.ndarray, np.ndarray]:
    """
    计算膜层单元的变形梯度（全局与局部）。
    公式: F_global = B_m^T * U_e, F_local = R * F_global
    """
    if U_ele.size == 0:
        return np.zeros((0, pre_int.Bm_m_t.shape[1], 4)), np.zeros((0, pre_int.Bm_m_t.shape[1], 4))
    f_global = np.einsum("egki,ei->egk", pre_int.Bm_m_t, U_ele)
    f_local = np.einsum("egab,egb->ega", pre_int.mat_gtol, f_global)
    return f_global, f_local


def membrane_oracle(active_state: np.ndarray, mu: float, lam: float) -> np.ndarray:
    """
    膜层解析解（Oracle）。使用 Neo-Hookean 本构关系计算膜层的第一类 Piola-Kirchhoff 应力。
    由于膜层是降维后的，仅计算活跃的面上方向分量。

    Args:
        active_state (np.ndarray): 活跃的变形梯度分量 [F11, F21]。
        mu (float): 剪切模量。
        lam (float): 拉梅常数 Lambda。

    Returns:
        np.ndarray: 膜层的 PK1 应力 [P11, P21]。
    """
    # 降维后的膜 Neo-Hookean 本构：
    #   P = mu (F - F^{-T}) + lambda ln J F^{-T}
    # 活跃分量为 [F11, F21]，其中 J = sqrt(F11^2 + F21^2)。
    f11 = active_state[..., 0]
    f21 = active_state[..., 1]
    j_sq = np.maximum(f11 * f11 + f21 * f21, 1.0e-10)
    j_val = np.sqrt(j_sq)
    log_j = np.log(np.maximum(j_val, 1.0e-10))
    finv_t_11 = f11 / j_sq
    finv_t_21 = f21 / j_sq
    p11 = mu * (f11 - finv_t_11) + lam * log_j * finv_t_11
    p21 = mu * (f21 - finv_t_21) + lam * log_j * finv_t_21
    return np.stack([p11, p21], axis=-1)


def bulk_pk_neo_hookean_single(F_vec: np.ndarray, c10: float, d1: float) -> np.ndarray:
    """
    单个积分点的 Neo-Hookean PK1 应力计算（解析解）。主要用于后处理验证。

    Args:
        F_vec (np.ndarray): 向量化的变形梯度 [F11, F12, F21, F22]。
        c10 (float): Neo-Hookean 参数 C10。
        d1 (float): Neo-Hookean 参数 D1。

    Returns:
        np.ndarray: 向量化的 PK1 应力 [P11, P12, P21, P22]。
    """
    # 平面应变 Neo-Hookean 后处理：
    #   sigma = (2 C10 / J) dev(\bar B) + (2 / D1) (J - 1) I
    #   P = J sigma F^{-T}
    f_mat = np.reshape(F_vec, (2, 2), order="F").T
    f11 = f_mat[0, 0]
    f12 = f_mat[0, 1]
    f21 = f_mat[1, 0]
    f22 = f_mat[1, 1]
    j_val = max(f11 * f22 - f12 * f21, 1.0e-10)

    b11 = f11 * f11 + f12 * f12
    b22 = f21 * f21 + f22 * f22
    b12 = f11 * f21 + f12 * f22
    scale = j_val ** (-2.0 / 3.0)
    bbar11 = scale * b11
    bbar22 = scale * b22
    bbar12 = scale * b12
    bbar33 = scale
    tr_bbar = bbar11 + bbar22 + bbar12 * 0.0 + bbar33
    dev11 = bbar11 - tr_bbar / 3.0
    dev22 = bbar22 - tr_bbar / 3.0
    dev12 = bbar12

    coeff_dev = (2.0 * c10) / j_val
    sig11 = coeff_dev * dev11 + (2.0 / d1) * (j_val - 1.0)
    sig22 = coeff_dev * dev22 + (2.0 / d1) * (j_val - 1.0)
    sig12 = coeff_dev * dev12

    p11 = sig11 * f22 - sig12 * f12
    p12 = -sig11 * f21 + sig12 * f11
    p21 = sig12 * f22 - sig22 * f12
    p22 = -sig12 * f21 + sig22 * f11
    return np.asarray([p11, p12, p21, p22], dtype=np.float64)


def initialize_states(strong_count: int, weak_count: int, int_count: int, ngp: int, ngp_int: int) -> StateBundle:
    """
    初始化所有积分点的状态变量（F, P, delta, trac）。
    将变形梯度初始化为单位矩阵。

    Args:
        strong_count (int): 强侧单元数。
        weak_count (int): 弱侧单元数。
        int_count (int): 界面单元数。
        ngp (int): 体单元积分点数。
        ngp_int (int): 界面积分点数。

    Returns:
        StateBundle: 初始化后的状态。
    """
    eye_state = np.asarray([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    membrane_identity = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return StateBundle(
        F_s=np.tile(eye_state, (strong_count, ngp, 1)),
        P_s=np.zeros((strong_count, ngp, 4), dtype=np.float64),
        F_w=np.tile(eye_state, (weak_count, ngp, 1)),
        P_w=np.zeros((weak_count, ngp, 4), dtype=np.float64),
        delta=np.zeros((int_count, ngp_int, 2), dtype=np.float64),
        trac=np.zeros((int_count, ngp_int, 2), dtype=np.float64),
        F_m=np.tile(membrane_identity, (int_count, ngp_int, 1)),
        P_m=np.zeros((int_count, ngp_int, 4), dtype=np.float64),
        d_int=np.zeros((int_count, ngp_int), dtype=np.float64),
        kappa_int=np.zeros((int_count, ngp_int), dtype=np.float64),
        damage_driver_int=np.zeros((int_count, ngp_int), dtype=np.float64),
        idx_s=np.full(strong_count * ngp, -1, dtype=np.int64),
        idx_w=np.full(weak_count * ngp, -1, dtype=np.int64),
        idx_int=np.full(int_count * ngp_int, -1, dtype=np.int64),
        idx_m=np.full(int_count * ngp_int, -1, dtype=np.int64),
    )


def assemble_initial_force_vectors(states: StateBundle, pre: FEPrecomp, mats: MaterialParams) -> tuple[np.ndarray, np.ndarray]:
    """
    为第一步迭代准备初始力矢量。计算由于参考变形和初始应力引起的内部力分量。

    Args:
        states (StateBundle): 初始状态。
        pre (FEPrecomp): 预计算数据。
        mats (MaterialParams): 材料参数。

    Returns:
        tuple: (修正位移项 barFu, 修正力项 barFf)。
    """
    ndof = int(pre.barK_M.get_shape()[0])
    barFu = np.zeros(ndof, dtype=np.float64)
    barFf = np.zeros(ndof, dtype=np.float64)

    if states.F_s.shape[0]:
        # 强侧 bulk：
        #   \bar f_u = \int B K_ref (F - F_ref) dV
        #   \bar f_f = -\int B P dV
        elem_u = np.sum(
            np.einsum("egik,kl,egl->egi", pre.bulk_strong.Bm, mats.Kref_s, states.F_s - pre.bulk_strong.F_ref)
            * pre.bulk_strong.vol[..., None],
            axis=1,
        )
        elem_f = np.sum(-np.einsum("egik,egk->egi", pre.bulk_strong.Bm, states.P_s) * pre.bulk_strong.vol[..., None], axis=1)
        add_element_forces(barFu, pre.bulk_strong.edof, elem_u)
        add_element_forces(barFf, pre.bulk_strong.edof, elem_f)

    if states.F_w.shape[0]:
        # 弱侧 bulk 的组装形式完全相同。
        elem_u = np.sum(
            np.einsum("egik,kl,egl->egi", pre.bulk_weak.Bm, mats.Kref_w, states.F_w - pre.bulk_weak.F_ref)
            * pre.bulk_weak.vol[..., None],
            axis=1,
        )
        elem_f = np.sum(-np.einsum("egik,egk->egi", pre.bulk_weak.Bm, states.P_w) * pre.bulk_weak.vol[..., None], axis=1)
        add_element_forces(barFu, pre.bulk_weak.edof, elem_u)
        add_element_forces(barFf, pre.bulk_weak.edof, elem_f)

    if states.delta.shape[0]:
        # Cohesive 贡献：
        #   \bar f_u = \int B_coh K_ref delta dS
        #   \bar f_f = -\int B_coh t dS
        elem_u_coh = np.sum(
            np.einsum("egik,kl,egl->egi", pre.interface.Bm_coh, mats.Kref_int, states.delta) * pre.interface.vol[..., None],
            axis=1,
        )
        elem_f_coh = np.sum(-np.einsum("egik,egk->egi", pre.interface.Bm_coh, states.trac) * pre.interface.vol[..., None], axis=1)
        add_element_forces(barFu, pre.interface.edof, elem_u_coh)
        add_element_forces(barFf, pre.interface.edof, elem_f_coh)

        sig_stiff_global = np.einsum(
            "egab,egb->ega",
            np.transpose(pre.interface.mat_gtol, (0, 1, 3, 2)),
            np.einsum("ab,egb->ega", mats.K_mem, states.F_m),
        )
        sig_ref_global = np.einsum(
            "egab,egb->ega",
            np.transpose(pre.interface.mat_gtol, (0, 1, 3, 2)),
            np.einsum("ab,egb->ega", mats.K_mem, pre.interface.F_ref_local),
        )
        p_global = np.einsum(
            "egab,egb->ega",
            np.transpose(pre.interface.mat_gtol, (0, 1, 3, 2)),
            states.P_m + mats.P_res_memb[None, None, :],
        )
        # 膜层贡献：
        #   \bar f_u = \int B_mem (R^T K_mem F_local - R^T K_mem F_ref,local) dS
        #   \bar f_f = -\int B_mem R^T P_local dS
        elem_u_mem = np.sum(
            (
                np.einsum("egik,egk->egi", pre.interface.Bm_m, sig_stiff_global)
                - np.einsum("egik,egk->egi", pre.interface.Bm_m, sig_ref_global)
            )
            * pre.interface.vol[..., None],
            axis=1,
        )
        elem_f_mem = np.sum(-np.einsum("egik,egk->egi", pre.interface.Bm_m, p_global) * pre.interface.vol[..., None], axis=1)
        add_element_forces(barFu, pre.interface.edof, elem_u_mem)
        add_element_forces(barFf, pre.interface.edof, elem_f_mem)

    return barFu, barFf


def prepare_coupling(mesh: MeshData, cfg: RunConfig, barK_M: sp.csc_matrix) -> tuple[CouplingInfo, np.ndarray]:
    """
    根据配置准备边界约束和耦合信息。
    支持 Penalty（罚函数）模式和 Exact（精确）消元模式。

    Args:
        mesh (MeshData): 网格数据。
        cfg (RunConfig): 运行配置。
        barK_M (sp.csc_matrix): 全局参考刚度矩阵。

    Returns:
        tuple: (耦合信息对象 CouplingInfo, 右侧受载节点位置)。
    """
    ndof_full = 2 * mesh.tnn
    node_lookup = {int(node_id): idx for idx, node_id in enumerate(mesh.node_ids.tolist())}
    left_pos = np.asarray([node_lookup[int(node)] for node in mesh.left_nodes.tolist()], dtype=np.int64)
    right_pos = np.asarray([node_lookup[int(node)] for node in mesh.right_nodes.tolist()], dtype=np.int64)
    top_pos = np.asarray([node_lookup[int(node)] for node in mesh.top_nodes.tolist()], dtype=np.int64)
    bottom_pos = np.asarray([node_lookup[int(node)] for node in mesh.bottom_nodes.tolist()], dtype=np.int64)

    if bottom_pos.size == 0:
        raise ValueError("No bottom nodes found; cannot define rigid-body anchor.")
    bottom_center_x = float(np.mean(mesh.xy[bottom_pos, 0]))
    bot_master_pos = int(np.argmin(np.abs(mesh.xy[bottom_pos, 0] - bottom_center_x)))
    master_bot_dof = 2 * bottom_pos[bot_master_pos] + 1
    master_bot_x_dof = 2 * bottom_pos[bot_master_pos]
    left_x_full = 2 * left_pos
    right_x_full = 2 * right_pos
    loading_mode = str(getattr(cfg, "loading_mode", "x_right")).lower()

    def _positions_from_node_set(name: str, fallback: np.ndarray) -> np.ndarray:
        values = mesh.node_sets.get(name, np.zeros(0, dtype=np.int64))
        if values.size == 0:
            return fallback
        return np.asarray([node_lookup[int(node)] for node in values.tolist()], dtype=np.int64)

    if loading_mode == "x_tast_shear":
        top_grip_pos = _positions_from_node_set("top_grip", top_pos)
        bottom_grip_pos = _positions_from_node_set("bottom_grip", bottom_pos)
        if top_grip_pos.size == 0 or bottom_grip_pos.size == 0:
            raise ValueError(
                "loading_mode='x_tast_shear' requires non-empty top_grip/bottom_grip "
                "node sets, or non-empty top/bottom fallback node sets."
            )

        if bool(getattr(cfg, "tast_rigid_adherends", False)):
            top_body_pos = _positions_from_node_set("top_adherend", top_grip_pos)
            bottom_body_pos = _positions_from_node_set("bottom_adherend", bottom_grip_pos)

            def _nearest_to_centroid(positions: np.ndarray, candidates: np.ndarray) -> int:
                centroid = np.mean(mesh.xy[positions], axis=0)
                dist2 = np.sum((mesh.xy[candidates] - centroid[None, :]) ** 2, axis=1)
                return int(candidates[int(np.argmin(dist2))])

            top_master = _nearest_to_centroid(top_body_pos, top_grip_pos)
            bottom_master = _nearest_to_centroid(bottom_body_pos, bottom_grip_pos)
            top_master_x = int(2 * top_master)
            top_master_y = int(2 * top_master + 1)
            bottom_master_x = int(2 * bottom_master)
            bottom_master_y = int(2 * bottom_master + 1)

            rep_dof = np.arange(ndof_full, dtype=np.int64)
            top_body_ux = 2 * top_body_pos
            top_body_uy = 2 * top_body_pos + 1
            bottom_body_ux = 2 * bottom_body_pos
            bottom_body_uy = 2 * bottom_body_pos + 1
            rep_dof[top_body_ux] = top_master_x
            rep_dof[top_body_uy] = top_master_y
            rep_dof[bottom_body_ux] = bottom_master_x
            rep_dof[bottom_body_uy] = bottom_master_y

            is_slave = np.zeros(ndof_full, dtype=bool)
            slave_dofs = np.unique(
                np.concatenate([top_body_ux, top_body_uy, bottom_body_ux, bottom_body_uy])
            )
            master_dofs = np.asarray([top_master_x, top_master_y, bottom_master_x, bottom_master_y], dtype=np.int64)
            is_slave[slave_dofs] = True
            is_slave[master_dofs] = False
            indep_dofs = np.flatnonzero(~is_slave)
            full_to_eff = np.full(ndof_full, -1, dtype=np.int64)
            full_to_eff[indep_dofs] = np.arange(indep_dofs.size, dtype=np.int64)
            rep_eff = full_to_eff[rep_dof]
            t_cpl = sp.csr_matrix(
                (np.ones(ndof_full, dtype=np.float64), (np.arange(ndof_full, dtype=np.int64), rep_eff)),
                shape=(ndof_full, indep_dofs.size),
            )
            barK_eff = (t_cpl.T @ barK_M @ t_cpl).tocsc()
            pmu = np.unique(
                np.asarray(
                    [
                        int(full_to_eff[bottom_master_x]),
                        int(full_to_eff[bottom_master_y]),
                        int(full_to_eff[top_master_x]),
                        int(full_to_eff[top_master_y]),
                    ],
                    dtype=np.int64,
                )
            )
            prescribed_top_x = np.asarray([int(full_to_eff[top_master_x])], dtype=np.int64)
            fmu = np.setdiff1d(np.arange(indep_dofs.size, dtype=np.int64), pmu)
            return (
                CouplingInfo(
                    "x_tast_shear_rigid_adherends",
                    t_cpl,
                    rep_eff,
                    ndof_full,
                    indep_dofs.size,
                    barK_eff,
                    pmu,
                    fmu,
                    fmu.copy(),
                    prescribed_top_x,
                ),
                top_grip_pos,
            )

        rep_eff = np.arange(ndof_full, dtype=np.int64)
        t_cpl = sp.eye(ndof_full, format="csr")
        barK_eff = barK_M.tocsc()
        bottom_fixed = np.concatenate([2 * bottom_grip_pos, 2 * bottom_grip_pos + 1])
        top_ux = 2 * top_grip_pos
        top_uy = 2 * top_grip_pos + 1
        pmu = np.unique(np.concatenate([bottom_fixed, top_ux, top_uy]))
        prescribed_top_x = np.unique(top_ux)
        fmu = np.setdiff1d(np.arange(ndof_full, dtype=np.int64), pmu)
        return (
            CouplingInfo(
                "x_tast_shear",
                t_cpl,
                rep_eff,
                ndof_full,
                ndof_full,
                barK_eff,
                pmu,
                fmu,
                fmu.copy(),
                prescribed_top_x,
            ),
            top_grip_pos,
        )

    if loading_mode == "x_tangent_pull":
        load_grip_pos = _positions_from_node_set("load_grip", np.zeros(0, dtype=np.int64))
        if load_grip_pos.size == 0:
            load_grip_pos = _positions_from_node_set("peel_grip", right_pos)
        substrate_fixed_pos = _positions_from_node_set("substrate_fixed", bottom_pos)
        if load_grip_pos.size == 0 or substrate_fixed_pos.size == 0:
            raise ValueError(
                "loading_mode='x_tangent_pull' requires non-empty load_grip/peel_grip "
                "and substrate_fixed node sets."
            )

        rep_eff = np.arange(ndof_full, dtype=np.int64)
        t_cpl = sp.eye(ndof_full, format="csr")
        barK_eff = barK_M.tocsc()
        substrate_fixed = np.concatenate([2 * substrate_fixed_pos, 2 * substrate_fixed_pos + 1])
        grip_ux = np.unique(2 * load_grip_pos)
        grip_uy = np.unique(2 * load_grip_pos + 1)
        pmu = np.unique(np.concatenate([substrate_fixed, grip_ux, grip_uy]))
        fmu = np.setdiff1d(np.arange(ndof_full, dtype=np.int64), pmu)
        return (
            CouplingInfo(
                "x_tangent_pull",
                t_cpl,
                rep_eff,
                ndof_full,
                ndof_full,
                barK_eff,
                pmu,
                fmu,
                fmu.copy(),
                grip_ux,
            ),
            load_grip_pos,
        )

    if loading_mode == "y_peel":
        peel_grip_pos = _positions_from_node_set("peel_grip", np.zeros(0, dtype=np.int64))
        if peel_grip_pos.size == 0:
            peel_grip_pos = _positions_from_node_set("top_grip", top_pos)
        substrate_fixed_pos = _positions_from_node_set("substrate_fixed", bottom_pos)
        if peel_grip_pos.size == 0 or substrate_fixed_pos.size == 0:
            raise ValueError(
                "loading_mode='y_peel' requires non-empty peel_grip/top_grip and "
                "substrate_fixed/bottom node sets."
            )

        mode = str(getattr(cfg, "peel_grip_ux_mode", "fixed")).lower()
        rep_eff = np.arange(ndof_full, dtype=np.int64)
        substrate_fixed = np.concatenate([2 * substrate_fixed_pos, 2 * substrate_fixed_pos + 1])
        peel_ux = 2 * peel_grip_pos
        peel_uy = 2 * peel_grip_pos + 1
        y_center = float(np.mean(mesh.xy[peel_grip_pos, 1]))
        master_pos = int(peel_grip_pos[int(np.argmin(np.abs(mesh.xy[peel_grip_pos, 1] - y_center)))])
        master_x = int(2 * master_pos)
        master_y = int(2 * master_pos + 1)

        if mode == "free_master":
            slave_peel_y = np.asarray([dof for dof in peel_uy.tolist() if int(dof) != master_y], dtype=np.int64)
            rep_dof = np.arange(ndof_full, dtype=np.int64)
            rep_dof[slave_peel_y] = master_y
            is_slave = np.zeros(ndof_full, dtype=bool)
            is_slave[slave_peel_y] = True
            indep_dofs = np.flatnonzero(~is_slave)
            full_to_eff = np.full(ndof_full, -1, dtype=np.int64)
            full_to_eff[indep_dofs] = np.arange(indep_dofs.size, dtype=np.int64)
            rep_eff = full_to_eff[rep_dof]
            t_cpl = sp.csr_matrix(
                (np.ones(ndof_full, dtype=np.float64), (np.arange(ndof_full, dtype=np.int64), rep_eff)),
                shape=(ndof_full, indep_dofs.size),
            )
            barK_eff = (t_cpl.T @ barK_M @ t_cpl).tocsc()
            pmu = np.unique(full_to_eff[np.concatenate([substrate_fixed, np.asarray([master_x, master_y], dtype=np.int64)])])
            prescribed_peel_y = np.asarray([int(full_to_eff[master_y])], dtype=np.int64)
            fmu = np.setdiff1d(np.arange(indep_dofs.size, dtype=np.int64), pmu)
            return (
                CouplingInfo(
                    "y_peel_free_master",
                    t_cpl,
                    rep_eff,
                    ndof_full,
                    indep_dofs.size,
                    barK_eff,
                    pmu,
                    fmu,
                    fmu.copy(),
                    prescribed_peel_y,
                ),
                peel_grip_pos,
            )

        t_cpl = sp.eye(ndof_full, format="csr")
        barK_eff = barK_M.tocsc()
        if mode == "free_slide":
            pmu = np.unique(np.concatenate([substrate_fixed, peel_uy]))
        elif mode == "roller":
            pmu = np.unique(np.concatenate([substrate_fixed, peel_uy, np.asarray([master_x], dtype=np.int64)]))
        else:
            pmu = np.unique(np.concatenate([substrate_fixed, peel_ux, peel_uy]))
        prescribed_peel_y = np.unique(peel_uy)
        fmu = np.setdiff1d(np.arange(ndof_full, dtype=np.int64), pmu)
        return (
            CouplingInfo(
                f"y_peel_{mode}",
                t_cpl,
                rep_eff,
                ndof_full,
                ndof_full,
                barK_eff,
                pmu,
                fmu,
                fmu.copy(),
                prescribed_peel_y,
            ),
            peel_grip_pos,
        )

    if loading_mode == "y_top" and mesh.ele_int.size > 0:
        elem_lookup = {int(eid): idx for idx, eid in enumerate(mesh.element_ids.tolist())}
        centers = []
        for eid in mesh.ele_int.tolist():
            nloc = mesh.element_node_pos[elem_lookup[int(eid)]]
            centers.append(mesh.xy[nloc].mean(axis=0))
        centers_arr = np.asarray(centers, dtype=np.float64)
        interface_span = np.ptp(centers_arr, axis=0)
        if interface_span[1] > interface_span[0]:
            raise ValueError(
                "loading_mode='y_top' is inconsistent with the current mostly vertical interface. "
                "Use loading_mode='x_right' for this mesh, or switch to a horizontal-interface mesh."
            )

    if cfg.y_coupling_mode == "bottom_clamped":
        if loading_mode != "y_top":
            raise ValueError("y_coupling_mode='bottom_clamped' is only defined for loading_mode='y_top'.")
        if top_pos.size == 0:
            raise ValueError("No top nodes found; bottom_clamped requires top surface nodes.")
        top_center_x = float(np.mean(mesh.xy[top_pos, 0]))
        top_master_pos = int(np.argmin(np.abs(mesh.xy[top_pos, 0] - top_center_x)))
        master_top_dof = int(2 * top_pos[top_master_pos] + 1)
        slave_top_dofs = np.delete(2 * top_pos + 1, top_master_pos)

        rep_dof = np.arange(ndof_full, dtype=np.int64)
        rep_dof[slave_top_dofs] = master_top_dof
        is_slave = np.zeros(ndof_full, dtype=bool)
        is_slave[slave_top_dofs] = True
        indep_dofs = np.flatnonzero(~is_slave)
        full_to_eff = np.full(ndof_full, -1, dtype=np.int64)
        full_to_eff[indep_dofs] = np.arange(indep_dofs.size, dtype=np.int64)
        rep_eff = full_to_eff[rep_dof]
        t_cpl = sp.csr_matrix(
            (np.ones(ndof_full, dtype=np.float64), (np.arange(ndof_full, dtype=np.int64), rep_eff)),
            shape=(ndof_full, indep_dofs.size),
        )
        barK_eff = (t_cpl.T @ barK_M @ t_cpl).tocsc()

        bottom_fixed_full = np.unique(np.concatenate([2 * bottom_pos, 2 * bottom_pos + 1]))
        master_top_eff = int(full_to_eff[master_top_dof])
        pmu = np.unique(np.concatenate([full_to_eff[bottom_fixed_full], np.asarray([master_top_eff], dtype=np.int64)]))
        prescribed_right = np.asarray([master_top_eff], dtype=np.int64)
        fmu = np.setdiff1d(np.arange(indep_dofs.size, dtype=np.int64), pmu)
        return CouplingInfo("bottom_clamped", t_cpl, rep_eff, ndof_full, indep_dofs.size, barK_eff, pmu, fmu, fmu.copy(), prescribed_right), right_pos

    if cfg.y_coupling_mode == "abaqus_rp":
        if top_pos.size == 0 or bottom_pos.size == 0:
            raise ValueError("abaqus_rp requires both top and bottom surface nodes.")
        top_center_x = float(np.mean(mesh.xy[top_pos, 0]))
        top_master_pos = int(np.argmin(np.abs(mesh.xy[top_pos, 0] - top_center_x)))
        master_top_dof = int(2 * top_pos[top_master_pos] + 1)
        top_y_full = 2 * top_pos + 1
        bottom_y_full = 2 * bottom_pos + 1
        coupled_y = np.unique(np.concatenate([top_y_full, bottom_y_full]))
        base_indep = np.setdiff1d(np.arange(ndof_full, dtype=np.int64), coupled_y)
        base_indep = np.unique(np.concatenate([base_indep, np.asarray([master_bot_dof, master_top_dof], dtype=np.int64)]))
        full_to_eff = np.full(ndof_full, -1, dtype=np.int64)
        full_to_eff[base_indep] = np.arange(base_indep.size, dtype=np.int64)
        theta_bot_eff = int(base_indep.size)
        theta_top_eff = int(base_indep.size + 1)
        ndof_eff = int(base_indep.size + 2)

        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        rep_eff = np.zeros(ndof_full, dtype=np.int64)
        for dof in base_indep.tolist():
            eff = int(full_to_eff[dof])
            rows.append(int(dof))
            cols.append(eff)
            data.append(1.0)
            rep_eff[int(dof)] = eff

        # Abaqus kinematic coupling to far-away reference points allows a free
        # RP rotation.  In the zero-frame mesh, the original RP x=45 becomes
        # x=45.5 because the finite-thickness reference is shifted by +0.5.
        rp_x = 45.5 if getattr(cfg, "coupling_rp_x", None) is None else float(cfg.coupling_rp_x)
        master_bot_eff = int(full_to_eff[master_bot_dof])
        master_top_eff = int(full_to_eff[master_top_dof])
        for pos in bottom_pos.tolist():
            dof = int(2 * pos + 1)
            rows.extend([dof, dof])
            cols.extend([master_bot_eff, theta_bot_eff])
            data.extend([1.0, float(mesh.xy[int(pos), 0] - rp_x)])
            rep_eff[dof] = master_bot_eff
        for pos in top_pos.tolist():
            dof = int(2 * pos + 1)
            rows.extend([dof, dof])
            cols.extend([master_top_eff, theta_top_eff])
            data.extend([1.0, float(mesh.xy[int(pos), 0] - rp_x)])
            rep_eff[dof] = master_top_eff

        t_cpl = sp.csr_matrix(
            (np.asarray(data, dtype=np.float64), (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
            shape=(ndof_full, ndof_eff),
        )
        barK_eff = (t_cpl.T @ barK_M @ t_cpl).tocsc()
        if loading_mode == "y_top":
            pmu = np.unique(
                np.asarray([master_bot_eff, int(full_to_eff[master_bot_x_dof]), master_top_eff, int(full_to_eff[master_top_x_dof])], dtype=np.int64)
            )
            prescribed_right = np.asarray([master_top_eff], dtype=np.int64)
        else:
            pmu = np.unique(full_to_eff[np.concatenate([left_x_full, right_x_full, np.asarray([master_bot_dof], dtype=np.int64)])])
            prescribed_right = np.unique(full_to_eff[right_x_full])
        fmu = np.setdiff1d(np.arange(ndof_eff, dtype=np.int64), pmu)
        return CouplingInfo("abaqus_rp", t_cpl, rep_eff, ndof_full, ndof_eff, barK_eff, pmu, fmu, fmu.copy(), prescribed_right), right_pos

    if cfg.y_coupling_mode in {"off", "off_center_pins", "sides_y_fixed", "left_y_fixed", "both_y_fixed"}:
        pinned_y = np.asarray([master_bot_dof], dtype=np.int64)
        top_master_dof = None
        if cfg.y_coupling_mode == "left_y_fixed":
            if left_pos.size == 0:
                raise ValueError("left_y_fixed requires left side nodes.")
            pinned_y = np.unique(2 * left_pos + 1)
        if cfg.y_coupling_mode == "off_center_pins":
            if top_pos.size == 0:
                raise ValueError("No top nodes found; off_center_pins requires top surface nodes.")
            top_center_x = float(np.mean(mesh.xy[top_pos, 0]))
            top_master_pos = int(np.argmin(np.abs(mesh.xy[top_pos, 0] - top_center_x)))
            master_top_dof = 2 * top_pos[top_master_pos] + 1
            top_master_dof = master_top_dof
            pinned_y = np.unique(np.asarray([master_bot_dof, master_top_dof], dtype=np.int64))
        if cfg.y_coupling_mode == "sides_y_fixed":
            if left_pos.size == 0 or right_pos.size == 0:
                raise ValueError("sides_y_fixed requires both left and right side nodes.")
            left_y_full = 2 * left_pos + 1
            right_y_full = 2 * right_pos + 1
            pinned_y = np.unique(
                np.concatenate(
                    [left_y_full, right_y_full]
                )
            )
        if cfg.y_coupling_mode == "both_y_fixed":
            if top_pos.size == 0 or bottom_pos.size == 0:
                raise ValueError("both_y_fixed requires both top and bottom surface nodes.")
            top_y_full = 2 * top_pos + 1
            bottom_y_full = 2 * bottom_pos + 1
            pinned_y = np.unique(
                np.concatenate(
                    [top_y_full, bottom_y_full]
                )
            )
        if loading_mode == "y_top" and top_master_dof is None:
            if top_pos.size == 0:
                raise ValueError("No top nodes found; y_top loading requires top surface nodes.")
            top_center_x = float(np.mean(mesh.xy[top_pos, 0]))
            top_master_pos = int(np.argmin(np.abs(mesh.xy[top_pos, 0] - top_center_x)))
            top_master_dof = int(2 * top_pos[top_master_pos] + 1)
        top_master_x_dof = None
        if loading_mode == "y_top":
            if top_pos.size == 0:
                raise ValueError("No top nodes found; y_top loading requires top surface nodes.")
            top_center_x = float(np.mean(mesh.xy[top_pos, 0]))
            top_master_pos = int(np.argmin(np.abs(mesh.xy[top_pos, 0] - top_center_x)))
            top_master_x_dof = int(2 * top_pos[top_master_pos])
        rep_dof = np.arange(ndof_full, dtype=np.int64)
        rep_eff = rep_dof.copy()
        t_cpl = sp.eye(ndof_full, format="csr")
        barK_eff = barK_M.tocsc()
        if loading_mode == "y_top":
            pmu = np.unique(
                np.concatenate(
                    [
                        pinned_y,
                        np.asarray([master_bot_x_dof], dtype=np.int64),
                        np.asarray([int(top_master_x_dof)], dtype=np.int64),
                        np.asarray([int(top_master_dof)], dtype=np.int64),
                    ]
                )
            )
            prescribed_right = np.asarray([int(top_master_dof)], dtype=np.int64)
        else:
            pmu = np.unique(np.concatenate([left_x_full, right_x_full, pinned_y]))
            prescribed_right = np.unique(right_x_full)
        fmu = np.setdiff1d(np.arange(ndof_full, dtype=np.int64), pmu)
        return CouplingInfo(str(cfg.y_coupling_mode), t_cpl, rep_eff, ndof_full, ndof_full, barK_eff, pmu, fmu, fmu.copy(), prescribed_right), right_pos

    if top_pos.size == 0:
        raise ValueError("No top nodes found; exact y-coupling requires top surface nodes.")
    top_center_x = float(np.mean(mesh.xy[top_pos, 0]))
    top_master_pos = int(np.argmin(np.abs(mesh.xy[top_pos, 0] - top_center_x)))
    master_top_dof = 2 * top_pos[top_master_pos] + 1
    master_top_x_dof = 2 * top_pos[top_master_pos]
    slave_top_dofs = np.delete(2 * top_pos + 1, top_master_pos)
    slave_bot_dofs = np.delete(2 * bottom_pos + 1, bot_master_pos)

    rep_dof = np.arange(ndof_full, dtype=np.int64)
    # exact mode mirrors Abaqus-style kinematic coupling in U2 on top/bottom surfaces.
    # abaqus_top_only mode mirrors Abaqus when only the top face is kinematic-coupled
    # (Constraint-4) and the bottom face has a single-node U2 pin (BC-bottom on one node):
    # we keep the top-edge slaves but leave the bottom edge fully free (only master_bot_dof pinned).
    rep_dof[slave_top_dofs] = master_top_dof
    if cfg.y_coupling_mode != "abaqus_top_only":
        rep_dof[slave_bot_dofs] = master_bot_dof
    is_slave = np.zeros(ndof_full, dtype=bool)
    is_slave[slave_top_dofs] = True
    if cfg.y_coupling_mode != "abaqus_top_only":
        is_slave[slave_bot_dofs] = True
    indep_dofs = np.flatnonzero(~is_slave)
    full_to_eff = np.full(ndof_full, -1, dtype=np.int64)
    full_to_eff[indep_dofs] = np.arange(indep_dofs.size, dtype=np.int64)
    rep_eff = full_to_eff[rep_dof]
    t_cpl = sp.csr_matrix(
        (np.ones(ndof_full, dtype=np.float64), (np.arange(ndof_full, dtype=np.int64), rep_eff)),
        shape=(ndof_full, indep_dofs.size),
    )
    barK_eff = (t_cpl.T @ barK_M @ t_cpl).tocsc()
    if loading_mode == "y_top":
        pmu = np.unique(
            full_to_eff[
                np.asarray([master_bot_dof, master_bot_x_dof, master_top_dof, master_top_x_dof], dtype=np.int64)
            ]
        )
        prescribed_right = np.unique(full_to_eff[np.asarray([master_top_dof], dtype=np.int64)])
    else:
        pmu = np.unique(full_to_eff[np.concatenate([left_x_full, right_x_full, np.asarray([master_bot_dof], dtype=np.int64)])])
        prescribed_right = np.unique(full_to_eff[right_x_full])
    fmu = np.setdiff1d(np.arange(indep_dofs.size, dtype=np.int64), pmu)
    return CouplingInfo("exact", t_cpl, rep_eff, ndof_full, indep_dofs.size, barK_eff, pmu, fmu, fmu.copy(), prescribed_right), right_pos


def factorize_free_block(coupling: CouplingInfo) -> tuple[SparseLinearSolver, sp.csr_matrix]:
    """
    对全局刚度矩阵的自由自由度子块进行 LU 分解。
    用于在迭代过程中高效求解线性方程组。

    Args:
        coupling (CouplingInfo): 耦合信息。

    Returns:
        tuple: (LU 分解后的对象, 投影到罚自由度的子块 K_fp)。
    """
    k_ff = coupling.barK_eff[coupling.fmu][:, coupling.fmu].tocsc()
    k_fp = coupling.barK_eff[coupling.fmu][:, coupling.pmu].tocsr()
    return cast(SparseLinearSolver, splu(k_ff)), k_fp


def extract_interface_profiles(mesh: MeshData, xy_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    从当前网格位置提取界面（两侧节点）的坐标。
    用于绘制变形曲线并进行结果分析。

    Args:
        mesh (MeshData): 网格。
        xy_c (np.ndarray): 当前节点坐标。

    Returns:
        tuple: (左侧 x, 左侧 y, 右侧 x, 右侧 y) 序列。
    """
    if mesh.ele_int.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty

    elem_lookup = {int(eid): idx for idx, eid in enumerate(mesh.element_ids.tolist())}
    node_lookup = {int(node_id): idx for idx, node_id in enumerate(mesh.node_ids.tolist())}
    coord_to_nodes: dict[tuple[float, float], set[int]] = {}
    coord_to_side_a_nodes: dict[tuple[float, float], set[int]] = {}
    coord_to_side_b_nodes: dict[tuple[float, float], set[int]] = {}
    adjacency: dict[tuple[float, float], set[tuple[float, float]]] = {}

    for eid in mesh.ele_int.tolist():
        en = elem_lookup[int(eid)]
        nloc = mesh.element_node_pos[en]
        keys: list[tuple[float, float]] = []
        for pos in nloc:
            key = tuple(np.round(mesh.xy[pos], 12))
            coord_to_nodes.setdefault(key, set()).add(int(mesh.node_ids[pos]))
            if key not in keys:
                keys.append(key)
        if len(keys) == 2:
            adjacency.setdefault(keys[0], set()).add(keys[1])
            adjacency.setdefault(keys[1], set()).add(keys[0])
        for pos in (int(nloc[0]), int(nloc[1])):
            key = tuple(np.round(mesh.xy[pos], 12))
            coord_to_side_a_nodes.setdefault(key, set()).add(int(mesh.node_ids[pos]))
        for pos in (int(nloc[3]), int(nloc[2])):
            key = tuple(np.round(mesh.xy[pos], 12))
            coord_to_side_b_nodes.setdefault(key, set()).add(int(mesh.node_ids[pos]))

    doubled_chain = bool(adjacency) and all(len(nodes) >= 2 for nodes in coord_to_nodes.values())
    if doubled_chain:
        endpoints = [key for key, neighbors in adjacency.items() if len(neighbors) == 1]
        start_candidates = endpoints or list(adjacency)
        start = max(start_candidates, key=lambda key: (key[1], key[0]))
        ordered_keys: list[tuple[float, float]] = []
        prev: tuple[float, float] | None = None
        cur: tuple[float, float] | None = start
        visited: set[tuple[float, float]] = set()
        while cur is not None and cur not in visited:
            ordered_keys.append(cur)
            visited.add(cur)
            nxt_candidates = [key for key in adjacency[cur] if key != prev]
            unvisited_candidates = [key for key in nxt_candidates if key not in visited]
            nxt = max(unvisited_candidates, key=lambda key: (key[1], key[0])) if unvisited_candidates else None
            prev, cur = cur, nxt

        if len(ordered_keys) == len(coord_to_nodes):
            side_a: list[np.ndarray] = []
            side_b: list[np.ndarray] = []
            for key in ordered_keys:
                node_ids_a = sorted(coord_to_side_a_nodes.get(key, set()))
                node_ids_b = sorted(coord_to_side_b_nodes.get(key, set()))
                if not node_ids_a or not node_ids_b:
                    node_ids = sorted(coord_to_nodes[key])
                    if len(node_ids) < 2:
                        continue
                    pos_a = node_lookup[node_ids[0]]
                    pos_b = node_lookup[node_ids[-1]]
                else:
                    pos_a = node_lookup[node_ids_a[0]]
                    pos_b = node_lookup[node_ids_b[-1]]
                side_a.append(xy_c[pos_a])
                side_b.append(xy_c[pos_b])
            pts_a = np.asarray(side_a, dtype=np.float64)
            pts_b = np.asarray(side_b, dtype=np.float64)
            return pts_a[:, 0], pts_a[:, 1], pts_b[:, 0], pts_b[:, 1]

    side_a_pos: list[int] = []
    side_b_pos: list[int] = []
    for eid in mesh.ele_int.tolist():
        en = elem_lookup[int(eid)]
        nloc = mesh.element_node_pos[en]
        side_a_pos.extend([int(nloc[0]), int(nloc[1])])
        side_b_pos.extend([int(nloc[3]), int(nloc[2])])

    side_a_unique = np.unique(np.asarray(side_a_pos, dtype=np.int64))
    side_b_unique = np.unique(np.asarray(side_b_pos, dtype=np.int64))
    if side_a_unique.size == 0 or side_b_unique.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty
    order_a = np.lexsort((mesh.xy[side_a_unique, 0], -mesh.xy[side_a_unique, 1]))
    order_b = np.lexsort((mesh.xy[side_b_unique, 0], -mesh.xy[side_b_unique, 1]))
    pts_a = xy_c[side_a_unique[order_a]]
    pts_b = xy_c[side_b_unique[order_b]]
    return pts_a[:, 0], pts_a[:, 1], pts_b[:, 0], pts_b[:, 1]
