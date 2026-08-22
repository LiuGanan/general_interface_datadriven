from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_SET_NAME_RE = re.compile(r"(?:nset|elset)\s*=\s*([^,\s]+)", re.IGNORECASE)


@dataclass(slots=True)
class MeshData:
    inp_path: Path
    node_ids: np.ndarray
    xy: np.ndarray
    element_ids: np.ndarray
    element_nodes: np.ndarray
    element_node_pos: np.ndarray
    node_sets: dict[str, np.ndarray]
    element_sets: dict[str, np.ndarray]
    v1: np.ndarray
    v2: np.ndarray
    v3: np.ndarray
    v4: np.ndarray
    left_nodes: np.ndarray
    bottom_nodes: np.ndarray
    right_nodes: np.ndarray
    top_nodes: np.ndarray
    ele_left: np.ndarray
    ele_int: np.ndarray
    ele_right: np.ndarray

    @property
    def tnn(self) -> int:
        """全局节点总数。"""
        return int(self.node_ids.size)

    @property
    def tne(self) -> int:
        """全局单元总数。"""
        return int(self.element_ids.size)

    @property
    def nne(self) -> int:
        """单个单元的节点数（对于 Q4 单元为 4）。"""
        return int(self.element_nodes.shape[1])


def _parse_csv_ints(line: str) -> list[int]:
    """解析以逗号分隔的整数行。"""
    values = []
    for token in line.split(","):
        token = token.strip()
        if token:
            values.append(int(token))
    return values


def _parse_csv_floats(line: str) -> list[float]:
    """解析以逗号分隔的浮点数行。"""
    values = []
    for token in line.split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    return values


def _extract_set_name(header: str) -> str:
    """从 ABAQUS 关键字行（如 *NSET）中提取集合名称。"""
    match = _SET_NAME_RE.search(header)
    if match is None:
        raise ValueError(f"Cannot parse set name from header: {header}")
    return match.group(1).strip().lower()


def _parse_set_block(lines: list[str], start_idx: int, generate: bool) -> tuple[list[int], int]:
    """解析集合块中的 ID 列表，支持 GENERATE 关键字。"""
    values: list[int] = []
    idx = start_idx
    while idx < len(lines):
        raw = lines[idx].strip()
        if not raw:
            idx += 1
            continue
        if raw.startswith("*"):
            break
        nums = _parse_csv_ints(raw)
        if generate and len(nums) >= 3:
            start, stop, step = nums[:3]
            values.extend(range(start, stop + (1 if step > 0 else -1), step))
        else:
            values.extend(nums)
        idx += 1
    return values, idx


def _orient_interface_elements_left_to_right(
    *,
    element_ids: np.ndarray,
    element_nodes: np.ndarray,
    element_node_pos: np.ndarray,
    node_ids: np.ndarray,
    xy: np.ndarray,
    interface_elements: np.ndarray,
    left_elements: np.ndarray,
    right_elements: np.ndarray,
) -> int:
    """Normalize COH2D4 local order so side A is left and side B is right."""
    if interface_elements.size == 0 or left_elements.size == 0 or right_elements.size == 0:
        return 0

    element_lookup = {int(eid): idx for idx, eid in enumerate(element_ids.tolist())}
    left_pos: set[int] = set()
    right_pos: set[int] = set()
    for eid in left_elements.tolist():
        en = element_lookup.get(int(eid))
        if en is not None:
            left_pos.update(int(pos) for pos in element_node_pos[en].tolist())
    for eid in right_elements.tolist():
        en = element_lookup.get(int(eid))
        if en is not None:
            right_pos.update(int(pos) for pos in element_node_pos[en].tolist())

    def _all_in(side: list[int], domain: set[int]) -> bool:
        return len(side) == 2 and all(int(pos) in domain for pos in side)

    def _top_to_bottom(side: list[int]) -> list[int]:
        p0, p1 = int(side[0]), int(side[1])
        y0, y1 = float(xy[p0, 1]), float(xy[p1, 1])
        if abs(y0 - y1) > 1.0e-12:
            return [p0, p1] if y0 >= y1 else [p1, p0]
        x0, x1 = float(xy[p0, 0]), float(xy[p1, 0])
        return [p0, p1] if x0 <= x1 else [p1, p0]

    def _bulk_entries(elements: np.ndarray) -> list[tuple[set[int], np.ndarray]]:
        entries: list[tuple[set[int], np.ndarray]] = []
        for eid in elements.tolist():
            en = element_lookup.get(int(eid))
            if en is None:
                continue
            pos = [int(p) for p in element_node_pos[en].tolist()]
            entries.append((set(pos), np.mean(xy[pos, :], axis=0)))
        return entries

    left_bulk = _bulk_entries(left_elements)
    right_bulk = _bulk_entries(right_elements)

    def _adjacent_centroid(side: list[int], entries: list[tuple[set[int], np.ndarray]]) -> np.ndarray | None:
        if not entries:
            return None
        side_set = {int(p) for p in side}
        matches = [centroid for positions, centroid in entries if side_set.issubset(positions)]
        if matches:
            return np.mean(np.vstack(matches), axis=0)
        side_mid = np.mean(xy[np.asarray(side, dtype=np.int64), :], axis=0)
        return min(entries, key=lambda item: float(np.linalg.norm(item[1] - side_mid)))[1]

    def _pair_to_left(left_side: list[int], right_side: list[int]) -> list[int]:
        l0, l1 = int(left_side[0]), int(left_side[1])
        r0, r1 = int(right_side[0]), int(right_side[1])
        direct = float(np.linalg.norm(xy[r0] - xy[l0]) + np.linalg.norm(xy[r1] - xy[l1]))
        crossed = float(np.linalg.norm(xy[r1] - xy[l0]) + np.linalg.norm(xy[r0] - xy[l1]))
        return [r0, r1] if direct <= crossed else [r1, r0]

    def _normal_score(left_side: list[int], right_side: list[int], desired_normal: np.ndarray) -> float | None:
        mid0 = 0.5 * (xy[int(left_side[0])] + xy[int(right_side[0])])
        mid1 = 0.5 * (xy[int(left_side[1])] + xy[int(right_side[1])])
        tangent = mid1 - mid0
        length = float(np.linalg.norm(tangent))
        if length <= 1.0e-14:
            return None
        tangent /= length
        local_normal = np.asarray([-tangent[1], tangent[0]], dtype=np.float64)
        return float(local_normal @ desired_normal)

    changed = 0
    ambiguous: list[int] = []
    for eid in interface_elements.tolist():
        en = element_lookup.get(int(eid))
        if en is None:
            continue
        pos = [int(pos) for pos in element_node_pos[en].tolist()]
        side_a = [pos[0], pos[1]]
        side_b = [pos[3], pos[2]]

        if _all_in(side_a, left_pos) and _all_in(side_b, right_pos):
            left_side = side_a
            right_side = side_b
        elif _all_in(side_a, right_pos) and _all_in(side_b, left_pos):
            left_side = side_b
            right_side = side_a
        else:
            ambiguous.append(int(eid))
            continue

        left_centroid = _adjacent_centroid(left_side, left_bulk)
        right_centroid = _adjacent_centroid(right_side, right_bulk)
        desired = None
        if left_centroid is not None and right_centroid is not None:
            desired = right_centroid - left_centroid
        if desired is None or float(np.linalg.norm(desired)) <= 1.0e-14:
            desired = np.mean(xy[np.asarray(right_side, dtype=np.int64), :], axis=0) - np.mean(
                xy[np.asarray(left_side, dtype=np.int64), :],
                axis=0,
            )

        if float(np.linalg.norm(desired)) <= 1.0e-14:
            left_side = _top_to_bottom(left_side)
            right_side = _pair_to_left(left_side, right_side)
        else:
            right_side = _pair_to_left(left_side, right_side)
            score = _normal_score(left_side, right_side, desired)
            if score is not None and score < 0.0:
                left_side = [left_side[1], left_side[0]]
                right_side = _pair_to_left(left_side, right_side)

        new_pos = np.asarray(
            [left_side[0], left_side[1], right_side[1], right_side[0]],
            dtype=np.int64,
        )
        if not np.array_equal(element_node_pos[en], new_pos):
            element_node_pos[en] = new_pos
            element_nodes[en] = node_ids[new_pos]
            changed += 1

    if ambiguous:
        sample = ", ".join(str(eid) for eid in ambiguous[:8])
        raise ValueError(
            "Cannot orient interface elements left-to-right from bulk_left/bulk_right "
            f"adjacency. Ambiguous element ids: {sample}"
        )
    return changed


def _infer_bulk_domains_from_connectivity(
    *,
    element_ids: np.ndarray,
    element_node_pos: np.ndarray,
    xy: np.ndarray,
    interface_elements: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer two disconnected bulk domains when Abaqus did not export bulk elsets."""
    interface_ids = set(int(eid) for eid in interface_elements.tolist())
    bulk_en = [idx for idx, eid in enumerate(element_ids.tolist()) if int(eid) not in interface_ids]
    if not bulk_en:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    node_to_elements: dict[int, list[int]] = {}
    for en in bulk_en:
        for pos in element_node_pos[en].tolist():
            node_to_elements.setdefault(int(pos), []).append(int(en))

    remaining = set(int(en) for en in bulk_en)
    components: list[list[int]] = []
    while remaining:
        start = remaining.pop()
        stack = [start]
        comp = [start]
        while stack:
            en = stack.pop()
            for pos in element_node_pos[en].tolist():
                for nxt in node_to_elements.get(int(pos), []):
                    if nxt in remaining:
                        remaining.remove(nxt)
                        stack.append(nxt)
                        comp.append(nxt)
        components.append(comp)

    if len(components) < 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    components.sort(key=len, reverse=True)
    major = components[:2]
    centroids = []
    for comp in major:
        node_pos = np.unique(element_node_pos[np.asarray(comp, dtype=np.int64)].reshape(-1))
        centroids.append(np.mean(xy[node_pos, :], axis=0))

    if float(centroids[0][0]) <= float(centroids[1][0]):
        left_comp, right_comp = major[0], major[1]
    else:
        left_comp, right_comp = major[1], major[0]

    left = np.asarray([int(element_ids[en]) for en in left_comp], dtype=np.int64)
    right = np.asarray([int(element_ids[en]) for en in right_comp], dtype=np.int64)
    return np.unique(left), np.unique(right)


def resolve_inp_path(source_root: Path, filename: str) -> Path:
    """
    在多个可能的路径中搜索指定的 INP 文件。

    Args:
        source_root (Path): 搜索根目录。
        filename (str): 文件基准名或相对路径。

    Returns:
        Path: 解析出的绝对路径。
    """
    candidate = Path(filename)
    suffix = candidate.suffix.lower()
    if suffix != ".inp":
        candidate = candidate.with_suffix(".inp")

    search_roots = [
        source_root,
        source_root / "ABAQUS_FILE",
        source_root / "PreProcessing_abaqus",
        source_root / "result_compare" / "stress",
    ]

    if candidate.parent != Path("."):
        for root in search_roots:
            path = root / candidate
            if path.exists():
                return path.resolve()

    for root in search_roots:
        path = root / candidate.name
        if path.exists():
            return path.resolve()

    needle = candidate.name.lower()
    for root in search_roots:
        if not root.exists():
            continue
        for path in root.glob("*.inp"):
            if path.name.lower() == needle:
                return path.resolve()

    raise FileNotFoundError(f"Unable to locate inp file '{candidate.name}' under {source_root}.")


def read_inp_mesh(source_root: str | Path, filename: str, scale: float = 1.0) -> MeshData:
    """
    读取并解析 ABAQUS .inp 文件，提取几何、拓扑和集合信息。

    Args:
        source_root (str | Path): 搜索根目录。
        filename (str): INP 文件名。
        scale (float): 长度缩放因子（默认 1.0）。

    Returns:
        MeshData: 网格数据对象。
    """
    source_root = Path(source_root).expanduser().resolve()
    inp_path = resolve_inp_path(source_root, filename)
    lines = inp_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    nodes: list[list[float]] = []
    elements: list[list[int]] = []
    node_sets: dict[str, list[int]] = {}
    element_sets: dict[str, list[int]] = {}

    idx = 0
    while idx < len(lines):
        raw = lines[idx].strip()
        line = raw.lower()
        if not raw or raw.startswith("**"):
            idx += 1
            continue

        if line == "*node" or line.startswith("*node,"):
            idx += 1
            while idx < len(lines):
                raw = lines[idx].strip()
                if not raw:
                    idx += 1
                    continue
                if raw.startswith("*"):
                    break
                values = _parse_csv_floats(raw)
                if len(values) >= 3:
                    nodes.append([int(values[0]), values[1], values[2]])
                idx += 1
            continue

        if line == "*element" or line.startswith("*element,"):
            idx += 1
            while idx < len(lines):
                raw = lines[idx].strip()
                if not raw:
                    idx += 1
                    continue
                if raw.startswith("*"):
                    break
                values = _parse_csv_ints(raw)
                if len(values) >= 5:
                    elements.append(values[:5])
                idx += 1
            continue

        if line.startswith("*nset") or line.startswith("*elset"):
            name = _extract_set_name(raw)
            generate = "generate" in line
            values, idx = _parse_set_block(lines, idx + 1, generate)
            target = node_sets if line.startswith("*nset") else element_sets
            target.setdefault(name, []).extend(values)
            continue

        idx += 1

    if not nodes or not elements:
        raise ValueError(f"Failed to parse nodes/elements from {inp_path}.")

    node_arr = np.asarray(nodes, dtype=np.float64)
    element_arr = np.asarray(elements, dtype=np.int64)

    node_ids = node_arr[:, 0].astype(np.int64)
    xy = node_arr[:, 1:3].astype(np.float64) * float(scale)
    element_ids = element_arr[:, 0].astype(np.int64)
    element_nodes = element_arr[:, 1:5].astype(np.int64)

    referenced_node_ids = np.unique(element_nodes.reshape(-1))
    used_node_mask = np.isin(node_ids, referenced_node_ids)
    node_ids = node_ids[used_node_mask]
    xy = xy[used_node_mask]

    node_lookup = {int(node_id): idx for idx, node_id in enumerate(node_ids.tolist())}
    try:
        element_node_pos = np.asarray(
            [[node_lookup[int(node_id)] for node_id in elem] for elem in element_nodes],
            dtype=np.int64,
        )
    except KeyError as exc:
        raise ValueError(f"Element references unknown node id: {exc}") from exc

    valid_node_ids = set(int(node_id) for node_id in node_ids.tolist())
    valid_element_ids = set(int(element_id) for element_id in element_ids.tolist())

    def _set_array(container: dict[str, list[int]], name: str, valid_ids: set[int] | None = None) -> np.ndarray:
        values = container.get(name.lower(), [])
        if not values:
            return np.zeros(0, dtype=np.int64)
        if valid_ids is not None:
            values = [val for val in values if int(val) in valid_ids]
            if not values:
                return np.zeros(0, dtype=np.int64)
        return np.unique(np.asarray(values, dtype=np.int64))

    def _set_first(container: dict[str, list[int]], *names: str, valid_ids: set[int] | None = None) -> np.ndarray:
        for name in names:
            values = container.get(name.lower(), [])
            if values:
                if valid_ids is not None:
                    values = [val for val in values if int(val) in valid_ids]
                    if not values:
                        continue
                return np.unique(np.asarray(values, dtype=np.int64))
        return np.zeros(0, dtype=np.int64)

    def _set_matching(
        container: dict[str, list[int]],
        pattern: re.Pattern[str],
        valid_ids: set[int] | None = None,
    ) -> np.ndarray:
        values: list[int] = []
        for name, vals in container.items():
            if pattern.fullmatch(name.lower()):
                values.extend(vals)
        if not values:
            return np.zeros(0, dtype=np.int64)
        if valid_ids is not None:
            values = [val for val in values if int(val) in valid_ids]
            if not values:
                return np.zeros(0, dtype=np.int64)
        return np.unique(np.asarray(values, dtype=np.int64))

    node_sets_np = {
        name: _set_array(node_sets, name, valid_ids=valid_node_ids)
        for name in node_sets
    }
    element_sets_np = {
        name: _set_array(element_sets, name, valid_ids=valid_element_ids)
        for name in element_sets
    }

    x = xy[:, 0]
    y = xy[:, 1]
    eps_tol = 1.0e-4

    left_nodes = _set_array(node_sets, "left", valid_ids=valid_node_ids)
    right_nodes = _set_array(node_sets, "right", valid_ids=valid_node_ids)
    top_nodes = _set_array(node_sets, "top", valid_ids=valid_node_ids)
    bottom_nodes = _set_first(node_sets, "bottom", "bpttom", valid_ids=valid_node_ids)

    if left_nodes.size == 0:
        left_nodes = node_ids[np.abs(x - np.min(x)) < eps_tol]
    if right_nodes.size == 0:
        right_nodes = node_ids[np.abs(x - np.max(x)) < eps_tol]
    if top_nodes.size == 0:
        top_nodes = node_ids[np.abs(y - np.max(y)) < eps_tol]
    if bottom_nodes.size == 0:
        bottom_nodes = node_ids[np.abs(y - np.min(y)) < eps_tol]

    interface_elements = _set_first(
        element_sets,
        "interface",
        "coh",
        "cohesiveseam-3-elements",
        "cohesiveseam-2-elements",
        "cohesiveseam-1-elements",
        valid_ids=valid_element_ids,
    )
    if interface_elements.size == 0:
        interface_elements = _set_matching(
            element_sets,
            re.compile(r"cohesiveseam-\d+-elements"),
            valid_ids=valid_element_ids,
        )

    ele_left = _set_array(element_sets, "bulk_left", valid_ids=valid_element_ids)
    ele_right = _set_first(element_sets, "bulk_right", "buk_right", valid_ids=valid_element_ids)
    if (ele_left.size == 0 or ele_right.size == 0) and interface_elements.size:
        inferred_left, inferred_right = _infer_bulk_domains_from_connectivity(
            element_ids=element_ids,
            element_node_pos=element_node_pos,
            xy=xy,
            interface_elements=interface_elements,
        )
        if ele_left.size == 0:
            ele_left = inferred_left
        if ele_right.size == 0:
            ele_right = inferred_right
    _orient_interface_elements_left_to_right(
        element_ids=element_ids,
        element_nodes=element_nodes,
        element_node_pos=element_node_pos,
        node_ids=node_ids,
        xy=xy,
        interface_elements=interface_elements,
        left_elements=ele_left,
        right_elements=ele_right,
    )

    return MeshData(
        inp_path=inp_path,
        node_ids=node_ids,
        xy=xy,
        element_ids=element_ids,
        element_nodes=element_nodes,
        element_node_pos=element_node_pos,
        node_sets=node_sets_np,
        element_sets=element_sets_np,
        v1=_set_array(node_sets, "v1", valid_ids=valid_node_ids),
        v2=_set_array(node_sets, "v2", valid_ids=valid_node_ids),
        v3=_set_array(node_sets, "v3", valid_ids=valid_node_ids),
        v4=_set_array(node_sets, "v4", valid_ids=valid_node_ids),
        left_nodes=left_nodes,
        bottom_nodes=bottom_nodes,
        right_nodes=right_nodes,
        top_nodes=top_nodes,
        ele_left=ele_left,
        ele_int=interface_elements,
        ele_right=ele_right,
    )
