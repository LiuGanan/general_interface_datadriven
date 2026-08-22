# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import json
import math
import os
import runpy
import sys
import time
from collections import OrderedDict


def get_script_path():
    script_path = globals().get("__file__", "")
    if script_path:
        return os.path.abspath(script_path)
    for value in sys.argv:
        if value.lower().endswith(".py") and os.path.basename(value).lower() == "build_submit_zero_thickness.py":
            return os.path.abspath(value)
    return os.path.abspath("build_submit_zero_thickness.py")


# Typical run from the project root:
#   abaqus cae noGUI=ABAQUS_FILE/build_submit_zero_thickness.py
#
# On this Abaqus 2023 installation, noGUI may not forward command-line
# arguments to the script. Environment variables are therefore also supported:
#   ABAQUS_ZERO_OVERWRITE=1
#   ABAQUS_ZERO_JOB_NAME=Job-0409-zero-neo-bd005
#   ABAQUS_ZERO_BULK_MODEL=neo_hooke
#   ABAQUS_ZERO_NLGEOM=YES
#   ABAQUS_ZERO_BD=0.005
#
# Default job is a convergent comparison baseline:
# linear elastic bulk, nlgeom=NO, same zero-thickness COH2D4 mesh and BCs.
SCRIPT_DIR = os.path.dirname(get_script_path())
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))

DEFAULT_SOURCE_INP = os.path.join(SCRIPT_DIR, "Job-0409.inp")
DEFAULT_WORK_DIR = os.path.join(SCRIPT_DIR, "zero_thickness_abaqus")
DEFAULT_JOB_NAME = "Job-0409-zero-linear-smallgeom"
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "job_0409_full_editable.json")
PHYSICS_JSON = os.path.join(PROJECT_ROOT, "Python_Model", "interface_physics.json")

DEFAULT_E_MOD = 1000.0
DEFAULT_NU = 0.3
DEFAULT_BD = 0.01
DEFAULT_TOTAL_TIME = 1.0
DEFAULT_INITIAL_INC = 1.0e-3
DEFAULT_MIN_INC = 1.0e-9
DEFAULT_MAX_INC = 0.1
DEFAULT_MAX_NUM_INC = 10000

DEFAULT_KT = 21000.0
DEFAULT_KN = 54700.0
DEFAULT_KP = 54700.0
DEFAULT_COH_DAMAGE_MODE = "python_equiv"
DEFAULT_COH_DAMAGE_Y0 = 0.3
DEFAULT_COH_DAMAGE_B = 1.6
DEFAULT_COH_DAMAGE_POWER = 1.0
DEFAULT_COH_DAMAGE_SOFTENING = "linear"

INSTANCE_NAME = "Part-1-1"
PART_NAME = "Part-1"


def parse_float_list(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = text.replace(";", ",").replace("\n", ",")
    values = []
    for token in text.split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    if len(values) < 2:
        raise ValueError("load path factors must contain at least two values.")
    if abs(values[0]) > 1.0e-12:
        raise ValueError("load path factors must start from 0.0 for a total-time Abaqus amplitude.")
    return values


def write_load_path_amplitude(fp, name, load_factors, total_time):
    fp.write("*Amplitude, name={}, time=TOTAL TIME\n".format(name))
    denom = float(len(load_factors) - 1)
    pairs = []
    for idx, factor in enumerate(load_factors):
        step_time = float(total_time) * float(idx) / denom
        pairs.append((step_time, float(factor)))
    for start in range(0, len(pairs), 4):
        row = []
        for step_time, factor in pairs[start : start + 4]:
            row.append("{:.12g}".format(step_time))
            row.append("{:.12g}".format(factor))
        fp.write(", ".join(row) + "\n")


def _split_abaqus_args(argv):
    """Return only arguments after Abaqus' optional '--' separator."""
    if "--" in argv:
        return argv[argv.index("--") + 1 :]
    for idx, value in enumerate(argv):
        if value.lower().endswith(".py") and os.path.basename(value).lower() == "build_submit_zero_thickness.py":
            return argv[idx + 1 :]
    return argv[1:]


def env_flag(name):
    value = os.environ.get(name, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=(
            "Build and submit an Abaqus zero-thickness cohesive comparison job "
            "from the current Python solver inp mesh."
        )
    )
    parser.set_defaults(submit=True, mesh_image=True, extract=True)
    parser.add_argument("--config", default=None, help="Optional MEDD JSON config used for filename, BD, E_mod, nu.")
    parser.add_argument("--source-inp", default=None, help="Input mesh file. Default: ABAQUS_FILE/Job-0409.inp.")
    parser.add_argument("--work-dir", default=DEFAULT_WORK_DIR, help="Directory for generated Abaqus files.")
    parser.add_argument("--job-name", default=os.environ.get("ABAQUS_ZERO_JOB_NAME", DEFAULT_JOB_NAME), help="Abaqus job name.")

    parser.add_argument("--bd", type=float, default=None, help="Final right-edge U1 displacement.")
    parser.add_argument("--e-mod", type=float, default=None, help="Bulk Young modulus.")
    parser.add_argument("--nu", type=float, default=None, help="Bulk Poisson ratio.")
    parser.add_argument("--bulk-model", choices=("neo_hooke", "linear_elastic"), default="linear_elastic")
    parser.add_argument("--nlgeom", choices=("YES", "NO", "yes", "no"), default="NO")
    parser.add_argument("--unsymm", action="store_true", help="Use UNSYMM=YES on the Abaqus *Step card.")
    parser.add_argument("--kt", type=float, default=None, help="Cohesive tangential stiffness.")
    parser.add_argument("--kn", type=float, default=None, help="Cohesive opening normal stiffness.")
    parser.add_argument("--kp", type=float, default=None, help="Cohesive compression normal stiffness. Written as KN in Abaqus.")
    parser.add_argument("--coh-damage-mode", choices=("off", "python_equiv"), default=None, help="Cohesive damage model for Abaqus traction-separation.")
    parser.add_argument("--coh-damage-y0", type=float, default=None, help="Python-equivalent cohesive fracture energy scale.")
    parser.add_argument("--coh-damage-b", type=float, default=None, help="Python-equivalent cohesive damage exponent.")
    parser.add_argument("--coh-damage-power", type=float, default=None, help="Power exponent for Abaqus mixed-mode power law.")
    parser.add_argument("--coh-damage-softening", choices=("linear", "exponential"), default=None, help="Abaqus cohesive softening law.")

    parser.add_argument("--time-period", type=float, default=DEFAULT_TOTAL_TIME)
    parser.add_argument("--initial-inc", type=float, default=DEFAULT_INITIAL_INC)
    parser.add_argument("--min-inc", type=float, default=DEFAULT_MIN_INC)
    parser.add_argument("--max-inc", type=float, default=DEFAULT_MAX_INC)
    parser.add_argument("--max-num-inc", type=int, default=DEFAULT_MAX_NUM_INC)
    parser.add_argument(
        "--load-path-factors",
        default=None,
        help="Comma-separated right-edge displacement factors; written as an Abaqus total-time amplitude.",
    )
    parser.add_argument("--load-path-amplitude-name", default="PY_LOAD_PATH")
    parser.add_argument("--stabilize", type=float, default=0.0, help="Optional *Static stabilization factor.")
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true", help="Delete old job files with the same job name before submit.")

    parser.add_argument("--submit", dest="submit", action="store_true")
    parser.add_argument("--no-submit", dest="submit", action="store_false")
    parser.add_argument("--mesh-image", dest="mesh_image", action="store_true")
    parser.add_argument("--no-mesh-image", dest="mesh_image", action="store_false")
    parser.add_argument("--extract", dest="extract", action="store_true")
    parser.add_argument("--no-extract", dest="extract", action="store_false")
    parser.add_argument("--extract-tag", default=None, help="Tag for extract_compare_data.py outputs.")
    parser.add_argument("--extract-alpha", type=float, default=0.5, help="COH2D4 height interpolation alpha for ODB extraction.")
    parser.add_argument("--left-interface-set", default="CohesiveSeam-1-BottomNodes")
    parser.add_argument("--right-interface-set", default="CohesiveSeam-1-TopNodes")
    args, _unknown = parser.parse_known_args(_split_abaqus_args(argv))

    if env_flag("ABAQUS_ZERO_SUBMIT"):
        args.submit = True
    if env_flag("ABAQUS_ZERO_NO_SUBMIT"):
        args.submit = False
    if env_flag("ABAQUS_ZERO_MESH_IMAGE"):
        args.mesh_image = True
    if env_flag("ABAQUS_ZERO_NO_MESH_IMAGE"):
        args.mesh_image = False
    if env_flag("ABAQUS_ZERO_EXTRACT"):
        args.extract = True
    if env_flag("ABAQUS_ZERO_NO_EXTRACT"):
        args.extract = False
    if env_flag("ABAQUS_ZERO_OVERWRITE"):
        args.overwrite = True
    if env_flag("ABAQUS_ZERO_UNSYMM"):
        args.unsymm = True
    env_bulk_model = os.environ.get("ABAQUS_ZERO_BULK_MODEL", "").strip().lower()
    if env_bulk_model in ("neo_hooke", "linear_elastic"):
        args.bulk_model = env_bulk_model
    env_nlgeom = os.environ.get("ABAQUS_ZERO_NLGEOM", "").strip().upper()
    if env_nlgeom in ("YES", "NO"):
        args.nlgeom = env_nlgeom
    env_stabilize = os.environ.get("ABAQUS_ZERO_STABILIZE", "").strip()
    if env_stabilize:
        args.stabilize = float(env_stabilize)
    env_load_path = os.environ.get("ABAQUS_ZERO_LOAD_PATH_FACTORS", "").strip()
    if env_load_path and args.load_path_factors is None:
        args.load_path_factors = env_load_path
    args.load_path_factors = parse_float_list(args.load_path_factors)
    return args


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


def resolve_source_inp(args, cfg):
    if args.source_inp:
        path = args.source_inp
        if not os.path.isabs(path):
            path = os.path.abspath(path)
        return path

    filename = cfg.get("filename") if cfg else None
    if filename:
        if not filename.lower().endswith(".inp"):
            filename = filename + ".inp"
        source_root = cfg.get("source_root", PROJECT_ROOT)
        if not os.path.isabs(source_root):
            config_path = args.config or DEFAULT_CONFIG
            source_root = os.path.abspath(os.path.join(os.path.dirname(config_path), source_root))
        candidates = [
            os.path.join(source_root, filename),
            os.path.join(source_root, "ABAQUS_FILE", filename),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return os.path.abspath(candidate)

    return DEFAULT_SOURCE_INP


def load_parameter_defaults(args):
    cfg = {}
    config_path = args.config
    if config_path is None and os.path.exists(DEFAULT_CONFIG):
        config_path = DEFAULT_CONFIG
    if config_path and os.path.exists(config_path):
        cfg = read_json(config_path)

    physics = {}
    if os.path.exists(PHYSICS_JSON):
        try:
            physics = read_json(PHYSICS_JSON).get("cohesive", {})
        except Exception:
            physics = {}

    params = {
        "source_inp": resolve_source_inp(args, cfg),
        "e_mod": float(cfg.get("E_mod", DEFAULT_E_MOD)),
        "nu": float(cfg.get("nu", DEFAULT_NU)),
        "bd": float(cfg.get("BD", DEFAULT_BD)),
        "kt": float(cfg.get("cohesive_kt_override", physics.get("kt", DEFAULT_KT))),
        "kn": float(cfg.get("cohesive_kn_override", physics.get("kn", DEFAULT_KN))),
        "kp": float(cfg.get("cohesive_kp_override", physics.get("kp", DEFAULT_KP))),
        "coh_damage_mode": str(cfg.get("coh_damage_mode", DEFAULT_COH_DAMAGE_MODE)).strip().lower(),
        "coh_damage_y0": float(cfg.get("coh_damage_Y0", DEFAULT_COH_DAMAGE_Y0)),
        "coh_damage_b": float(cfg.get("coh_damage_b", DEFAULT_COH_DAMAGE_B)),
        "coh_damage_power": float(cfg.get("coh_damage_power", DEFAULT_COH_DAMAGE_POWER)),
        "coh_damage_softening": str(cfg.get("coh_damage_softening", DEFAULT_COH_DAMAGE_SOFTENING)).strip().lower(),
    }

    if args.e_mod is not None:
        params["e_mod"] = float(args.e_mod)
    if args.nu is not None:
        params["nu"] = float(args.nu)
    if args.bd is not None:
        params["bd"] = float(args.bd)
    if args.kt is not None:
        params["kt"] = float(args.kt)
    if args.kn is not None:
        params["kn"] = float(args.kn)
    if args.kp is not None:
        params["kp"] = float(args.kp)
    if args.coh_damage_mode is not None:
        params["coh_damage_mode"] = str(args.coh_damage_mode).strip().lower()
    if args.coh_damage_y0 is not None:
        params["coh_damage_y0"] = float(args.coh_damage_y0)
    if args.coh_damage_b is not None:
        params["coh_damage_b"] = float(args.coh_damage_b)
    if args.coh_damage_power is not None:
        params["coh_damage_power"] = float(args.coh_damage_power)
    if args.coh_damage_softening is not None:
        params["coh_damage_softening"] = str(args.coh_damage_softening).strip().lower()
    env_map = {
        "ABAQUS_ZERO_E_MOD": "e_mod",
        "ABAQUS_ZERO_NU": "nu",
        "ABAQUS_ZERO_BD": "bd",
        "ABAQUS_ZERO_KT": "kt",
        "ABAQUS_ZERO_KN": "kn",
        "ABAQUS_ZERO_KP": "kp",
        "ABAQUS_ZERO_COH_DAMAGE_Y0": "coh_damage_y0",
        "ABAQUS_ZERO_COH_DAMAGE_B": "coh_damage_b",
        "ABAQUS_ZERO_COH_DAMAGE_POWER": "coh_damage_power",
    }
    for env_name, param_name in env_map.items():
        env_value = os.environ.get(env_name, "").strip()
        if env_value:
            params[param_name] = float(env_value)
    env_damage_mode = os.environ.get("ABAQUS_ZERO_COH_DAMAGE_MODE", "").strip().lower()
    if env_damage_mode in ("off", "python_equiv"):
        params["coh_damage_mode"] = env_damage_mode
    env_damage_softening = os.environ.get("ABAQUS_ZERO_COH_DAMAGE_SOFTENING", "").strip().lower()
    if env_damage_softening in ("linear", "exponential"):
        params["coh_damage_softening"] = env_damage_softening
    if params["coh_damage_mode"] not in ("off", "python_equiv"):
        params["coh_damage_mode"] = DEFAULT_COH_DAMAGE_MODE
    if params["coh_damage_softening"] not in ("linear", "exponential"):
        params["coh_damage_softening"] = DEFAULT_COH_DAMAGE_SOFTENING
    return params


def parse_keyword(line):
    tokens = [token.strip() for token in line.strip().split(",")]
    keyword = tokens[0].lower()
    params = {}
    flags = set()
    for token in tokens[1:]:
        if not token:
            continue
        if "=" in token:
            key, value = token.split("=", 1)
            params[key.strip().lower()] = value.strip()
        else:
            flags.add(token.strip().lower())
    return keyword, params, flags


def parse_csv_ints(line):
    values = []
    for token in line.split(","):
        token = token.strip()
        if token:
            values.append(int(token))
    return values


def parse_csv_floats(line):
    values = []
    for token in line.split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    return values


def normalize_name(name):
    return name.strip().lower()


def add_set(container, name, values):
    key = normalize_name(name)
    if key not in container:
        container[key] = {"name": name.strip(), "values": []}
    container[key]["values"].extend([int(value) for value in values])


def read_set_block(lines, start_idx, generate):
    values = []
    idx = start_idx
    while idx < len(lines):
        raw = lines[idx].strip()
        if not raw or raw.startswith("**"):
            idx += 1
            continue
        if raw.startswith("*"):
            break
        nums = parse_csv_ints(raw)
        if generate and len(nums) >= 3:
            start, stop, step = nums[:3]
            if step == 0:
                raise ValueError("Abaqus generate set has zero step at line {}".format(idx + 1))
            if (stop - start) * step < 0:
                raise ValueError("Abaqus generate set has inconsistent range at line {}".format(idx + 1))
            current = start
            if step > 0:
                while current <= stop:
                    values.append(current)
                    current += step
            else:
                while current >= stop:
                    values.append(current)
                    current += step
        else:
            values.extend(nums)
        idx += 1
    return values, idx


def read_inp_mesh(inp_path):
    with open(inp_path, "r") as f:
        lines = f.read().splitlines()

    nodes = OrderedDict()
    elements_by_type = OrderedDict()
    node_sets = OrderedDict()
    element_sets = OrderedDict()

    idx = 0
    while idx < len(lines):
        raw = lines[idx].strip()
        if not raw or raw.startswith("**"):
            idx += 1
            continue
        if not raw.startswith("*"):
            idx += 1
            continue

        keyword, params, flags = parse_keyword(raw)

        if keyword == "*node":
            idx += 1
            while idx < len(lines):
                raw = lines[idx].strip()
                if not raw or raw.startswith("**"):
                    idx += 1
                    continue
                if raw.startswith("*"):
                    break
                values = parse_csv_floats(raw)
                if len(values) >= 3:
                    node_id = int(values[0])
                    z = values[3] if len(values) > 3 else 0.0
                    nodes[node_id] = (float(values[1]), float(values[2]), float(z))
                idx += 1
            continue

        if keyword == "*element":
            elem_type = params.get("type", "CPE4").upper()
            if elem_type not in elements_by_type:
                elements_by_type[elem_type] = []
            idx += 1
            while idx < len(lines):
                raw = lines[idx].strip()
                if not raw or raw.startswith("**"):
                    idx += 1
                    continue
                if raw.startswith("*"):
                    break
                values = parse_csv_ints(raw)
                if len(values) >= 5:
                    elements_by_type[elem_type].append((int(values[0]), tuple(values[1:])))
                idx += 1
            continue

        if keyword in ("*nset", "*elset"):
            name_key = "nset" if keyword == "*nset" else "elset"
            if name_key in params:
                values, idx = read_set_block(lines, idx + 1, "generate" in flags)
                add_set(node_sets if keyword == "*nset" else element_sets, params[name_key], values)
                continue

        idx += 1

    if not nodes:
        raise ValueError("No nodes parsed from {}".format(inp_path))
    if not elements_by_type:
        raise ValueError("No elements parsed from {}".format(inp_path))

    for container in (node_sets, element_sets):
        for key in container:
            container[key]["values"] = sorted(set(container[key]["values"]))

    mesh = {
        "nodes": nodes,
        "elements_by_type": elements_by_type,
        "node_sets": node_sets,
        "element_sets": element_sets,
    }
    infer_boundary_sets(mesh)
    validate_mesh_sets(mesh)
    return mesh


def infer_boundary_sets(mesh):
    node_sets = mesh["node_sets"]
    nodes = mesh["nodes"]
    xs = [coord[0] for coord in nodes.values()]
    ys = [coord[1] for coord in nodes.values()]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    scale = max(xmax - xmin, ymax - ymin, 1.0)
    tol = 1.0e-8 * scale

    def infer(name, selector):
        if normalize_name(name) in node_sets:
            return
        labels = [label for label, coord in nodes.items() if selector(coord)]
        add_set(node_sets, name, labels)

    infer("left", lambda coord: abs(coord[0] - xmin) <= tol)
    infer("right", lambda coord: abs(coord[0] - xmax) <= tol)
    infer("bottom", lambda coord: abs(coord[1] - ymin) <= tol)
    infer("top", lambda coord: abs(coord[1] - ymax) <= tol)


def get_set(container, name):
    key = normalize_name(name)
    if key not in container:
        raise ValueError("Required set '{}' was not found.".format(name))
    return container[key]


def validate_mesh_sets(mesh):
    for name in ("left", "right", "top", "bottom"):
        values = get_set(mesh["node_sets"], name)["values"]
        if not values:
            raise ValueError("Node set '{}' is empty.".format(name))
    for name in ("bulk_left", "bulk_right", "interface"):
        values = get_set(mesh["element_sets"], name)["values"]
        if not values:
            raise ValueError("Element set '{}' is empty.".format(name))


def write_id_list(fp, values, per_line=16):
    values = list(values)
    for start in range(0, len(values), per_line):
        chunk = values[start : start + per_line]
        fp.write(" " + ", ".join(str(int(value)) for value in chunk) + "\n")


def write_node_set(fp, name, values, instance=None):
    if instance:
        fp.write("*Nset, nset={}, instance={}\n".format(name, instance))
    else:
        fp.write("*Nset, nset={}\n".format(name))
    write_id_list(fp, values)


def write_element_set(fp, name, values, instance=None):
    if instance:
        fp.write("*Elset, elset={}, instance={}\n".format(name, instance))
    else:
        fp.write("*Elset, elset={}\n".format(name))
    write_id_list(fp, values)


def write_element_block(fp, elem_type, rows):
    fp.write("*Element, type={}\n".format(elem_type))
    for elem_id, conn in rows:
        fp.write(" {}, {}\n".format(int(elem_id), ", ".join(str(int(node)) for node in conn)))


def set_original_name(container, preferred_name):
    key = normalize_name(preferred_name)
    if key in container:
        return container[key]["name"]
    return preferred_name


def select_y_master(mesh, set_name):
    node_set = get_set(mesh["node_sets"], set_name)["values"]
    nodes = mesh["nodes"]
    x_sum = 0.0
    for node_id in node_set:
        x_sum += nodes[node_id][0]
    mean_x = x_sum / float(len(node_set))
    return min(node_set, key=lambda node_id: (abs(nodes[node_id][0] - mean_x), node_id))


def write_y_equal_equations(fp, mesh, set_name, master_node, instance_name):
    values = get_set(mesh["node_sets"], set_name)["values"]
    slave_count = 0
    for node_id in values:
        if int(node_id) == int(master_node):
            continue
        fp.write("*Equation\n")
        fp.write("2\n")
        fp.write("{}.{}, 2, 1.\n".format(instance_name, int(node_id)))
        fp.write("{}.{}, 2, -1.\n".format(instance_name, int(master_node)))
        slave_count += 1
    return slave_count


def compute_neo_hooke(e_mod, nu):
    if abs(1.0 - 2.0 * nu) < 1.0e-12:
        raise ValueError("nu is too close to 0.5 for compressible Neo-Hookean D1.")
    mu = e_mod / (2.0 * (1.0 + nu))
    bulk_k = e_mod / (3.0 * (1.0 - 2.0 * nu))
    c10 = mu / 2.0
    d1 = 2.0 / bulk_k
    return c10, d1


def write_bulk_material(fp, name, params, bulk_model):
    fp.write("*Material, name={}\n".format(name))
    if bulk_model == "neo_hooke":
        c10, d1 = compute_neo_hooke(params["e_mod"], params["nu"])
        fp.write("*Hyperelastic, neo hooke\n")
        fp.write("{:.12g}, {:.12g}\n".format(c10, d1))
    else:
        fp.write("*Elastic\n")
        fp.write("{:.12g}, {:.12g}\n".format(params["e_mod"], params["nu"]))


def compute_python_equiv_cohesive_damage(params):
    """
    Map the Python matlab_energy cohesive law to an Abaqus traction-separation surrogate.

    Matching targets:
    1. Pure-mode damage onset:
       delta_0 = sqrt(2 * Y0 / (b * K))
       t_0 = K * delta_0 = sqrt(2 * K * Y0 / b)
    2. Pure-mode total fracture energy:
       Gc = Y0
    """
    y0 = float(params["coh_damage_y0"])
    b = float(params["coh_damage_b"])
    kt = float(params["kt"])
    kn = float(params["kn"])
    if y0 <= 0.0:
        raise ValueError("coh_damage_y0 must be positive when cohesive damage is enabled.")
    if b <= 1.0:
        raise ValueError("coh_damage_b must be greater than 1.0 when cohesive damage is enabled.")
    if kt <= 0.0 or kn <= 0.0:
        raise ValueError("kt and kn must be positive when cohesive damage is enabled.")

    tn0 = math.sqrt(2.0 * kn * y0 / b)
    ts0 = math.sqrt(2.0 * kt * y0 / b)
    return {
        "tn0": tn0,
        "ts0": ts0,
        "tt0": ts0,
        "gic": y0,
        "giic": y0,
        "giiic": y0,
    }


def write_complete_inp(mesh, params, args, out_inp):
    bottom_master = select_y_master(mesh, "bottom")
    top_master = select_y_master(mesh, "top")

    bulk_left_name = set_original_name(mesh["element_sets"], "bulk_left")
    bulk_right_name = set_original_name(mesh["element_sets"], "bulk_right")
    interface_name = set_original_name(mesh["element_sets"], "interface")

    boundary_names = OrderedDict()
    for name in (
        "left",
        "right",
        "top",
        "bottom",
        "interface",
        "CohesiveSeam-1-TopNodes",
        "CohesiveSeam-1-BottomNodes",
    ):
        key = normalize_name(name)
        if key in mesh["node_sets"]:
            boundary_names[key] = mesh["node_sets"][key]["name"]

    with open(out_inp, "w") as fp:
        fp.write("*Heading\n")
        fp.write("** Zero-thickness cohesive comparison model generated by build_submit_zero_thickness.py\n")
        fp.write("** Source inp: {}\n".format(params["source_inp"]))
        fp.write("** Generated: {}\n".format(time.strftime("%Y-%m-%d %H:%M:%S")))
        fp.write("*Preprint, echo=NO, model=NO, history=NO, contact=NO\n")
        fp.write("**\n")
        fp.write("*Part, name={}\n".format(PART_NAME))
        fp.write("*Node\n")
        for node_id, coord in mesh["nodes"].items():
            fp.write(" {}, {:.12g}, {:.12g}, {:.12g}\n".format(int(node_id), coord[0], coord[1], coord[2]))
        for elem_type, rows in mesh["elements_by_type"].items():
            write_element_block(fp, elem_type, rows)
        fp.write("** Element sets from source mesh\n")
        for key, data in mesh["element_sets"].items():
            write_element_set(fp, data["name"], data["values"])
        fp.write("** Sections\n")
        fp.write("*Solid Section, elset={}, material=BULK_LEFT\n".format(bulk_left_name))
        fp.write(",\n")
        fp.write("*Solid Section, elset={}, material=BULK_RIGHT\n".format(bulk_right_name))
        fp.write(",\n")
        fp.write("*Cohesive Section, elset={}, material=COHESIVE, response=TRACTION SEPARATION\n".format(interface_name))
        fp.write(",\n")
        fp.write("*End Part\n")
        fp.write("**\n")
        fp.write("*Assembly, name=Assembly\n")
        fp.write("*Instance, name={}, part={}\n".format(INSTANCE_NAME, PART_NAME))
        fp.write("*End Instance\n")
        fp.write("** Assembly node sets for BCs, equations, and ODB extraction\n")
        for key, original_name in boundary_names.items():
            values = mesh["node_sets"][key]["values"]
            write_node_set(fp, original_name, values, instance=INSTANCE_NAME)
        fp.write("** Assembly element sets for ODB extraction\n")
        for key, data in mesh["element_sets"].items():
            write_element_set(fp, data["name"], data["values"], instance=INSTANCE_NAME)
        write_node_set(fp, "BOTTOM_Y_MASTER", [bottom_master], instance=INSTANCE_NAME)
        write_node_set(fp, "TOP_Y_MASTER", [top_master], instance=INSTANCE_NAME)
        fp.write("** Equal-U2 equations matching the Python solver coupling\n")
        fp.write("** Bottom master node: {}\n".format(bottom_master))
        bottom_slave_count = write_y_equal_equations(fp, mesh, "bottom", bottom_master, INSTANCE_NAME)
        fp.write("** Top master node: {}\n".format(top_master))
        top_slave_count = write_y_equal_equations(fp, mesh, "top", top_master, INSTANCE_NAME)
        fp.write("** Bottom U2 slave equations: {}\n".format(bottom_slave_count))
        fp.write("** Top U2 slave equations: {}\n".format(top_slave_count))
        fp.write("*End Assembly\n")
        fp.write("**\n")
        fp.write("** Materials\n")
        write_bulk_material(fp, "BULK_LEFT", params, args.bulk_model)
        write_bulk_material(fp, "BULK_RIGHT", params, args.bulk_model)
        fp.write("*Material, name=COHESIVE\n")
        fp.write("*Elastic, type=TRACTION\n")
        fp.write("{:.12g}, {:.12g}, {:.12g}\n".format(params["kn"], params["kt"], params["kt"]))
        if params["coh_damage_mode"] != "off":
            dmg = compute_python_equiv_cohesive_damage(params)
            fp.write("** Cohesive damage surrogate: match Python onset and total fracture energy\n")
            fp.write("*Damage Initiation, criterion=QUADS\n")
            fp.write("{:.12g}, {:.12g}, {:.12g}\n".format(dmg["tn0"], dmg["ts0"], dmg["tt0"]))
            fp.write(
                "*Damage Evolution, type=ENERGY, softening={}, mode mix ratio=ENERGY, mixed mode behavior=POWER LAW, power={:.12g}\n".format(
                    params["coh_damage_softening"].upper(),
                    float(params["coh_damage_power"]),
                )
            )
            fp.write("{:.12g}, {:.12g}, {:.12g}\n".format(dmg["gic"], dmg["giic"], dmg["giiic"]))
        fp.write("**\n")
        fp.write("** Initial boundary conditions\n")
        fp.write("*Boundary\n")
        fp.write("{}, 1, 1, 0.\n".format(set_original_name(mesh["node_sets"], "left")))
        fp.write("*Boundary\n")
        fp.write("BOTTOM_Y_MASTER, 2, 2, 0.\n")
        fp.write("**\n")
        if args.load_path_factors is not None:
            fp.write("** Right-edge cyclic load path factors: {}\n".format(
                ", ".join("{:.12g}".format(float(v)) for v in args.load_path_factors)
            ))
            write_load_path_amplitude(
                fp,
                args.load_path_amplitude_name,
                args.load_path_factors,
                args.time_period,
            )
            fp.write("**\n")
        step_options = ["name=Step-1", "nlgeom={}".format(str(args.nlgeom).upper())]
        if args.unsymm:
            step_options.append("unsymm=YES")
        step_options.append("inc={}".format(int(args.max_num_inc)))
        fp.write("*Step, {}\n".format(", ".join(step_options)))
        if float(args.stabilize) > 0.0:
            fp.write("*Static, stabilize={:.12g}\n".format(float(args.stabilize)))
        else:
            fp.write("*Static\n")
        fp.write("{:.12g}, {:.12g}, {:.12g}, {:.12g}\n".format(
            args.initial_inc,
            args.time_period,
            args.min_inc,
            args.max_inc,
        ))
        if args.load_path_factors is not None:
            fp.write("** Right edge displacement, following {} amplitude\n".format(args.load_path_amplitude_name))
            fp.write("*Boundary, amplitude={}\n".format(args.load_path_amplitude_name))
        else:
            fp.write("** Right edge displacement, ramped over the static step\n")
            fp.write("*Boundary\n")
        fp.write("{}, 1, 1, {:.12g}\n".format(set_original_name(mesh["node_sets"], "right"), params["bd"]))
        fp.write("** Output requests\n")
        fp.write("*Restart, write, frequency=0\n")
        fp.write("*Output, field, variable=PRESELECT\n")
        fp.write("*Element Output, directions=YES, elset={}\n".format(interface_name))
        fp.write("S, E, SDEG, STATUS, MAXSCRT\n")
        fp.write("*Output, history, variable=PRESELECT\n")
        fp.write("*End Step\n")

    return {
        "bottom_master": bottom_master,
        "top_master": top_master,
        "bottom_slave_count": bottom_slave_count,
        "top_slave_count": top_slave_count,
    }


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def is_abaqus_available():
    try:
        import abaqus  # noqa: F401
        return True
    except Exception:
        return False


def remove_old_job_files(work_dir, job_name):
    extensions = [
        ".odb",
        ".dat",
        ".msg",
        ".sta",
        ".log",
        ".com",
        ".prt",
        ".sim",
        ".ipm",
        ".lck",
    ]
    for ext in extensions:
        path = os.path.join(work_dir, job_name + ext)
        if os.path.exists(path):
            os.remove(path)


def make_mesh_image(inp_path, work_dir, job_name):
    from abaqus import mdb, session
    from abaqusConstants import OFF, ON, PNG

    model_name = job_name + "_mesh_model"
    if model_name in mdb.models:
        del mdb.models[model_name]

    model = mdb.ModelFromInputFile(name=model_name, inputFileName=inp_path)
    cae_path = os.path.join(work_dir, job_name + ".cae")
    mdb.saveAs(pathName=cae_path)

    png_path = os.path.join(work_dir, job_name + "_mesh.png")
    try:
        viewport = session.Viewport(name="ZeroThicknessMesh", origin=(0.0, 0.0), width=220.0, height=140.0)
        viewport.setValues(displayedObject=model.rootAssembly)
        try:
            viewport.assemblyDisplay.setValues(mesh=ON, loads=OFF, bcs=ON, interactions=OFF, constraints=ON)
        except Exception:
            pass
        try:
            viewport.view.fitView()
        except Exception:
            pass
        try:
            session.pngOptions.setValues(imageSize=(2400, 1500))
        except Exception:
            pass
        session.printToFile(
            fileName=os.path.splitext(png_path)[0],
            format=PNG,
            canvasObjects=(viewport,),
        )
    except Exception as exc:
        print("WARNING: CAE model was saved, but mesh PNG export failed: {}".format(exc))
        png_path = ""
    return cae_path, png_path


def submit_job(inp_path, work_dir, job_name, cpus, overwrite):
    if not is_abaqus_available():
        raise RuntimeError("Abaqus Python modules are not available. Run this script with 'abaqus cae noGUI=...'.")

    from abaqus import mdb
    from abaqusConstants import ANALYSIS, OFF, PERCENTAGE

    ensure_dir(work_dir)
    if overwrite:
        remove_old_job_files(work_dir, job_name)

    old_cwd = os.getcwd()
    os.chdir(work_dir)
    try:
        job_kwargs = {
            "name": job_name,
            "inputFileName": inp_path,
            "type": ANALYSIS,
            "memory": 90,
            "memoryUnits": PERCENTAGE,
            "numCpus": int(cpus),
            "numDomains": int(cpus),
        }
        try:
            job = mdb.JobFromInputFile(**job_kwargs)
        except TypeError:
            job_kwargs.pop("numDomains", None)
            job = mdb.JobFromInputFile(**job_kwargs)
        print("Submitting Abaqus job '{}' from {}".format(job_name, inp_path))
        job.submit(consistencyChecking=OFF)
        job.waitForCompletion()
    finally:
        os.chdir(old_cwd)

    odb_path = os.path.join(work_dir, job_name + ".odb")
    return odb_path


def run_extractor(odb_path, tag, left_set, right_set, alpha):
    extractor = os.path.join(SCRIPT_DIR, "extract_compare_data.py")
    if not os.path.exists(extractor):
        print("WARNING: extractor not found: {}".format(extractor))
        return
    if not os.path.exists(odb_path):
        print("WARNING: ODB not found, skip extraction: {}".format(odb_path))
        return

    old_argv = list(sys.argv)
    old_path = list(sys.path)
    try:
        if SCRIPT_DIR not in sys.path:
            sys.path.insert(0, SCRIPT_DIR)
        sys.argv = [
            extractor,
            "--odb",
            odb_path,
            "--tag",
            tag,
            "--left-set",
            left_set,
            "--right-set",
            right_set,
            "--alpha",
            str(alpha),
        ]
        runpy.run_path(extractor, run_name="__main__")
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path


def count_elements(mesh):
    total = 0
    counts = OrderedDict()
    for elem_type, rows in mesh["elements_by_type"].items():
        counts[elem_type] = len(rows)
        total += len(rows)
    return total, counts


def main():
    args = parse_args(sys.argv)
    if args.bulk_model == "neo_hooke" and str(args.nlgeom).upper() != "YES":
        raise ValueError("Abaqus requires nlgeom=YES when bulk_model='neo_hooke'.")
    params = load_parameter_defaults(args)
    params["source_inp"] = os.path.abspath(params["source_inp"])
    work_dir = os.path.abspath(args.work_dir)
    ensure_dir(work_dir)

    if not os.path.exists(params["source_inp"]):
        raise IOError("Source inp not found: {}".format(params["source_inp"]))

    mesh = read_inp_mesh(params["source_inp"])
    out_inp = os.path.join(work_dir, args.job_name + ".inp")
    coupling_info = write_complete_inp(mesh, params, args, out_inp)

    total_elems, elem_counts = count_elements(mesh)
    print("=" * 72)
    print("Zero-thickness Abaqus comparison input generated")
    print("=" * 72)
    print("Source inp : {}".format(params["source_inp"]))
    print("Output inp : {}".format(out_inp))
    print("Nodes      : {}".format(len(mesh["nodes"])))
    print("Elements   : {} ({})".format(total_elems, ", ".join("{}={}".format(k, v) for k, v in elem_counts.items())))
    print("Bulk model : {}".format(args.bulk_model))
    print("E, nu      : {:.8g}, {:.8g}".format(params["e_mod"], params["nu"]))
    print("Coh K      : kt={:.8g}, kn={:.8g}, kp={:.8g}".format(params["kt"], params["kn"], params["kp"]))
    print("Coh damage : mode={}, Y0={:.8g}, b={:.8g}, softening={}, power={:.8g}".format(
        params["coh_damage_mode"],
        params["coh_damage_y0"],
        params["coh_damage_b"],
        params["coh_damage_softening"],
        params["coh_damage_power"],
    ))
    if params["coh_damage_mode"] != "off":
        dmg = compute_python_equiv_cohesive_damage(params)
        print("Damage map : tn0={:.8g}, ts0={:.8g}, Gc={:.8g}".format(dmg["tn0"], dmg["ts0"], dmg["gic"]))
    print("Final BD   : {:.8g}".format(params["bd"]))
    if args.load_path_factors is not None:
        print("Load path  : {} factors, max={:.8g}, final={:.8g}".format(
            len(args.load_path_factors),
            max(args.load_path_factors),
            args.load_path_factors[-1],
        ))
    print("U2 masters : bottom={}, top={}".format(coupling_info["bottom_master"], coupling_info["top_master"]))

    cae_path = ""
    png_path = ""
    if args.mesh_image:
        if is_abaqus_available():
            cae_path, png_path = make_mesh_image(out_inp, work_dir, args.job_name)
            print("CAE file   : {}".format(cae_path))
            if png_path:
                print("Mesh image : {}".format(png_path))
        else:
            print("Mesh image : skipped because Abaqus modules are not available in this Python.")

    odb_path = ""
    if args.submit:
        odb_path = submit_job(out_inp, work_dir, args.job_name, args.cpus, args.overwrite)
        print("ODB file   : {}".format(odb_path))

    if args.extract:
        if not odb_path:
            odb_path = os.path.join(work_dir, args.job_name + ".odb")
        tag = args.extract_tag or args.job_name
        run_extractor(
            odb_path=odb_path,
            tag=tag,
            left_set=args.left_interface_set,
            right_set=args.right_interface_set,
            alpha=args.extract_alpha,
        )


if __name__ == "__main__":
    main()
