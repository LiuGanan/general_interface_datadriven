from __future__ import print_function

import csv
import math
import os
import sys

from odbAccess import openOdb


def _argument(name, default=None):
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    for index, value in enumerate(args):
        if value == name and index + 1 < len(args):
            return args[index + 1]
    return default


def _write_csv(path, fieldnames, rows):
    with open(path, "w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _lookup_set(collection, name):
    requested = str(name).upper()
    for key in collection.keys():
        current = str(key).upper()
        if (
            current == requested
            or current.endswith("." + requested)
            or current.endswith("_" + requested)
        ):
            return collection[key]
    return None


def _assembly_set(root, kind, name):
    collection = root.nodeSets if kind == "node" else root.elementSets
    found = _lookup_set(collection, name)
    if found is not None:
        return found
    for instance in root.instances.values():
        local = instance.nodeSets if kind == "node" else instance.elementSets
        found = _lookup_set(local, name)
        if found is not None:
            return found
    raise KeyError("Cannot find %s set %s" % (kind, name))


def _flatten_entities(raw):
    if not raw:
        return []
    if hasattr(raw[0], "label"):
        return list(raw)
    values = []
    for group in raw:
        values.extend(group)
    return values


def _region_element_ids(region):
    return set(int(value.label) for value in _flatten_entities(region.elements))


def _scalar(data):
    try:
        return float(data)
    except (TypeError, ValueError):
        return float(data[0])


def _element_scalar_values(frame, field_name, region, component_index=None):
    if field_name not in frame.fieldOutputs:
        return {}
    result = {}
    values = frame.fieldOutputs[field_name].getSubset(region=region).values
    for value in values:
        data = value.data
        scalar = _scalar(data) if component_index is None else float(data[component_index])
        result.setdefault(int(value.elementLabel), []).append(scalar)
    return result


def _uvarm1_values(frame, region):
    if "UVARM1" in frame.fieldOutputs:
        return _element_scalar_values(frame, "UVARM1", region)
    if "UVARM" in frame.fieldOutputs:
        return _element_scalar_values(frame, "UVARM", region, component_index=0)
    return {}


def _common_damage_values(frame, region):
    """Return the damage variable that actually belongs to the active law."""
    for field_name in ("SDV1", "UVARM1", "SDEG"):
        values = _element_scalar_values(frame, field_name, region)
        if values:
            return values, field_name
    if "UVARM" in frame.fieldOutputs:
        values = _element_scalar_values(frame, "UVARM", region, component_index=0)
        if values:
            return values, "UVARM1"
    return {}, "NONE"


def _mean(values, default=0.0):
    if not values:
        return default
    return sum(values) / float(len(values))


def _history_region(step):
    for name, region in step.historyRegions.items():
        if str(name).upper().startswith("ASSEMBLY"):
            return region
    return None


def main():
    odb_path = os.path.abspath(_argument("--odb"))
    out_dir = os.path.abspath(_argument("--out", os.path.dirname(odb_path)))
    prefix = _argument("--prefix", os.path.splitext(os.path.basename(odb_path))[0])
    step_name = _argument("--step", "VerticalPeel")
    load_set_name = _argument("--load-set", "peel_grip")
    support_set_name = _argument("--support-set", "substrate_fixed")
    interface_set_name = _argument("--interface-set", "coh")
    bulk_left_name = _argument("--bulk-left-set", "bulk_left")
    bulk_right_name = _argument("--bulk-right-set", "bulk_right")
    target_u_raw = _argument("--target-u", None)

    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    odb = openOdb(odb_path, readOnly=True)
    try:
        root = odb.rootAssembly
        step = odb.steps[step_name]
        load_set = _assembly_set(root, "node", load_set_name)
        support_set = _assembly_set(root, "node", support_set_name)
        interface_set = _assembly_set(root, "element", interface_set_name)
        bulk_left_set = _assembly_set(root, "element", bulk_left_name)
        bulk_right_set = _assembly_set(root, "element", bulk_right_name)
        interface_ids = _region_element_ids(interface_set)
        bulk_left_ids = _region_element_ids(bulk_left_set)
        bulk_right_ids = _region_element_ids(bulk_right_set)
        instance = list(root.instances.values())[0]

        coordinates = {}
        for node in instance.nodes:
            coordinates[int(node.label)] = (
                float(node.coordinates[0]),
                float(node.coordinates[1]),
            )

        connectivity = {}
        element_types = {}
        interface_lengths = {}
        for element in instance.elements:
            label = int(element.label)
            conn = [int(value) for value in element.connectivity]
            connectivity[label] = conn
            element_types[label] = str(element.type)
            if label in interface_ids and len(conn) >= 4:
                x1, y1 = coordinates[conn[0]]
                x2, y2 = coordinates[conn[1]]
                interface_lengths[label] = math.hypot(x2 - x1, y2 - y1)

        reaction_rows = []
        damage_history_rows = []
        interface_history_rows = []
        for frame_index, frame in enumerate(step.frames):
            load_u = frame.fieldOutputs["U"].getSubset(region=load_set).values
            load_rf = frame.fieldOutputs["RF"].getSubset(region=load_set).values
            support_rf = frame.fieldOutputs["RF"].getSubset(region=support_set).values
            u1 = _mean([float(value.data[0]) for value in load_u])
            u2 = _mean([float(value.data[1]) for value in load_u])
            rf1 = sum(float(value.data[0]) for value in load_rf)
            rf2 = sum(float(value.data[1]) for value in load_rf)
            support_rf1 = sum(float(value.data[0]) for value in support_rf)
            support_rf2 = sum(float(value.data[1]) for value in support_rf)
            reaction_rows.append(
                {
                    "Frame": frame_index,
                    "StepTime": float(frame.frameValue),
                    "U1_mm": u1,
                    "U2_mm": u2,
                    "ReactionX_N": rf1,
                    "ReactionY_N": rf2,
                    "SupportReactionX_N": support_rf1,
                    "SupportReactionY_N": support_rf2,
                    "EquilibriumResidualX_N": rf1 + support_rf1,
                    "EquilibriumResidualY_N": rf2 + support_rf2,
                    "PeelForce_N": abs(rf2),
                    "PeelForce_kN": abs(rf2) / 1000.0,
                }
            )

            uvarm_by_element = _uvarm1_values(frame, interface_set)
            sdeg_by_element = _element_scalar_values(frame, "SDEG", interface_set)
            common_by_element, common_source = _common_damage_values(
                frame,
                interface_set,
            )
            uvarm_element_means = [
                _mean(uvarm_by_element.get(label, [0.0])) for label in interface_ids
            ]
            sdeg_element_means = [
                _mean(sdeg_by_element.get(label, [0.0])) for label in interface_ids
            ]
            common_element_means = [
                _mean(common_by_element.get(label, [0.0])) for label in interface_ids
            ]
            damaged_length_50 = sum(
                interface_lengths.get(label, 0.0)
                for label in interface_ids
                if _mean(common_by_element.get(label, [0.0])) >= 0.50
            )
            damaged_length_95 = sum(
                interface_lengths.get(label, 0.0)
                for label in interface_ids
                if _mean(common_by_element.get(label, [0.0])) >= 0.95
            )
            damage_history_rows.append(
                {
                    "Frame": frame_index,
                    "StepTime": float(frame.frameValue),
                    "U2_mm": u2,
                    "PeelForce_N": abs(rf2),
                    "UVARM1Mean": _mean(uvarm_element_means),
                    "UVARM1Max": max(uvarm_element_means or [0.0]),
                    "SDEGMean": _mean(sdeg_element_means),
                    "SDEGMax": max(sdeg_element_means or [0.0]),
                    "DamageCommonSource": common_source,
                    "DamageCommonMean": _mean(common_element_means),
                    "DamageCommonMax": max(common_element_means or [0.0]),
                    "DamagedLength_UVARM1_0p50_mm": damaged_length_50,
                    "DamagedLength_UVARM1_0p95_mm": damaged_length_95,
                }
            )
            for label in sorted(interface_ids):
                interface_history_rows.append(
                    {
                        "Frame": frame_index,
                        "StepTime": float(frame.frameValue),
                        "U2_mm": u2,
                        "PeelForce_N": abs(rf2),
                        "ElementID": label,
                        "CentroidX_mm": _mean(
                            [coordinates[node][0] for node in connectivity[label]]
                        ),
                        "CentroidY_mm": _mean(
                            [coordinates[node][1] for node in connectivity[label]]
                        ),
                        "UVARM1Mean": _mean(uvarm_by_element.get(label, [0.0])),
                        "UVARM1Max": max(uvarm_by_element.get(label, [0.0])),
                        "SDEGMean": _mean(sdeg_by_element.get(label, [0.0])),
                        "SDEGMax": max(sdeg_by_element.get(label, [0.0])),
                        "DamageCommonSource": common_source,
                        "DamageCommonMean": _mean(common_by_element.get(label, [0.0])),
                        "DamageCommonMax": max(common_by_element.get(label, [0.0])),
                    }
                )

        snapshot_frame_index = len(step.frames) - 1
        requested_target_u = None
        if target_u_raw is not None:
            requested_target_u = float(target_u_raw)
            snapshot_frame_index = min(
                range(len(reaction_rows)),
                key=lambda index: abs(
                    float(reaction_rows[index]["U2_mm"]) - requested_target_u
                ),
            )
            reaction_rows = [
                row
                for row in reaction_rows
                if int(row["Frame"]) <= snapshot_frame_index
            ]
            damage_history_rows = [
                row
                for row in damage_history_rows
                if int(row["Frame"]) <= snapshot_frame_index
            ]
            interface_history_rows = [
                row
                for row in interface_history_rows
                if int(row["Frame"]) <= snapshot_frame_index
            ]

        reaction_path = os.path.join(out_dir, prefix + "_reaction.csv")
        _write_csv(
            reaction_path,
            [
                "Frame",
                "StepTime",
                "U1_mm",
                "U2_mm",
                "ReactionX_N",
                "ReactionY_N",
                "SupportReactionX_N",
                "SupportReactionY_N",
                "EquilibriumResidualX_N",
                "EquilibriumResidualY_N",
                "PeelForce_N",
                "PeelForce_kN",
            ],
            reaction_rows,
        )
        _write_csv(
            os.path.join(out_dir, prefix + "_damage_history.csv"),
            [
                "Frame",
                "StepTime",
                "U2_mm",
                "PeelForce_N",
                "UVARM1Mean",
                "UVARM1Max",
                "SDEGMean",
                "SDEGMax",
                "DamageCommonSource",
                "DamageCommonMean",
                "DamageCommonMax",
                "DamagedLength_UVARM1_0p50_mm",
                "DamagedLength_UVARM1_0p95_mm",
            ],
            damage_history_rows,
        )
        _write_csv(
            os.path.join(out_dir, prefix + "_interface_history.csv"),
            [
                "Frame",
                "StepTime",
                "U2_mm",
                "PeelForce_N",
                "ElementID",
                "CentroidX_mm",
                "CentroidY_mm",
                "UVARM1Mean",
                "UVARM1Max",
                "SDEGMean",
                "SDEGMax",
                "DamageCommonSource",
                "DamageCommonMean",
                "DamageCommonMax",
            ],
            interface_history_rows,
        )

        final_frame = step.frames[snapshot_frame_index]
        displacement = {}
        for value in final_frame.fieldOutputs["U"].values:
            displacement[int(value.nodeLabel)] = (
                float(value.data[0]),
                float(value.data[1]),
            )

        node_rows = []
        deformed = {}
        for label, point in coordinates.items():
            u1, u2 = displacement.get(label, (0.0, 0.0))
            deformed[label] = (point[0] + u1, point[1] + u2)
            node_rows.append(
                {
                    "NodeID": label,
                    "X_mm": point[0],
                    "Y_mm": point[1],
                    "U1_mm": u1,
                    "U2_mm": u2,
                    "X_deformed_mm": point[0] + u1,
                    "Y_deformed_mm": point[1] + u2,
                }
            )
        node_rows.sort(key=lambda row: int(row["NodeID"]))
        _write_csv(
            os.path.join(out_dir, prefix + "_nodes_final.csv"),
            [
                "NodeID",
                "X_mm",
                "Y_mm",
                "U1_mm",
                "U2_mm",
                "X_deformed_mm",
                "Y_deformed_mm",
            ],
            node_rows,
        )

        element_rows = []
        for label in sorted(connectivity.keys()):
            conn = connectivity[label]
            if label in interface_ids:
                region = "coh"
            elif label in bulk_left_ids:
                region = "bulk_left"
            elif label in bulk_right_ids:
                region = "bulk_right"
            else:
                region = "other"
            row = {
                "ElementID": label,
                "ElementType": element_types[label],
                "Region": region,
            }
            for index in range(4):
                row["Node%d" % (index + 1)] = conn[index] if index < len(conn) else ""
            element_rows.append(row)
        _write_csv(
            os.path.join(out_dir, prefix + "_elements.csv"),
            ["ElementID", "ElementType", "Region", "Node1", "Node2", "Node3", "Node4"],
            element_rows,
        )

        final_uvarm = _uvarm1_values(final_frame, interface_set)
        final_sdeg = _element_scalar_values(final_frame, "SDEG", interface_set)
        final_common, final_common_source = _common_damage_values(
            final_frame,
            interface_set,
        )
        final_status = _element_scalar_values(final_frame, "STATUS", interface_set)
        interface_rows = []
        for label in interface_ids:
            conn = connectivity[label]
            initial_points = [coordinates[node] for node in conn]
            deformed_points = [deformed[node] for node in conn]
            centroid_x = _mean([point[0] for point in initial_points])
            centroid_y = _mean([point[1] for point in initial_points])
            deformed_centroid_x = _mean([point[0] for point in deformed_points])
            deformed_centroid_y = _mean([point[1] for point in deformed_points])
            interface_rows.append(
                {
                    "ElementID": label,
                    "CentroidX_mm": centroid_x,
                    "CentroidY_mm": centroid_y,
                    "CentroidX_deformed_mm": deformed_centroid_x,
                    "CentroidY_deformed_mm": deformed_centroid_y,
                    "SegmentLength_mm": interface_lengths.get(label, 0.0),
                    "UVARM1Mean": _mean(final_uvarm.get(label, [0.0])),
                    "UVARM1Max": max(final_uvarm.get(label, [0.0])),
                    "SDEGMean": _mean(final_sdeg.get(label, [0.0])),
                    "SDEGMax": max(final_sdeg.get(label, [0.0])),
                    "DamageCommonSource": final_common_source,
                    "DamageCommonMean": _mean(final_common.get(label, [0.0])),
                    "DamageCommonMax": max(final_common.get(label, [0.0])),
                    "StatusMean": _mean(final_status.get(label, [1.0]), 1.0),
                }
            )
        interface_rows.sort(key=lambda row: (row["CentroidX_mm"], row["CentroidY_mm"]))
        arc = 0.0
        previous = None
        for row in interface_rows:
            current = (row["CentroidX_mm"], row["CentroidY_mm"])
            if previous is not None:
                arc += math.hypot(current[0] - previous[0], current[1] - previous[1])
            row["ArcLength_mm"] = arc
            previous = current
        _write_csv(
            os.path.join(out_dir, prefix + "_interface_final.csv"),
            [
                "ElementID",
                "CentroidX_mm",
                "CentroidY_mm",
                "CentroidX_deformed_mm",
                "CentroidY_deformed_mm",
                "ArcLength_mm",
                "SegmentLength_mm",
                "UVARM1Mean",
                "UVARM1Max",
                "SDEGMean",
                "SDEGMax",
                "DamageCommonSource",
                "DamageCommonMean",
                "DamageCommonMax",
                "StatusMean",
            ],
            interface_rows,
        )

        energy_rows = []
        region = _history_region(step)
        if region is not None:
            names = ["ALLIE", "ALLSE", "ALLWK", "ALLDMD", "ALLPD", "ALLSD"]
            series = {}
            for name in names:
                if name in region.historyOutputs:
                    series[name] = list(region.historyOutputs[name].data)
            time_values = sorted(
                set(
                    float(pair[0])
                    for values in series.values()
                    for pair in values
                )
            )
            lookup = {}
            for name, values in series.items():
                lookup[name] = dict((float(time), float(value)) for time, value in values)
            for index, time_value in enumerate(time_values):
                if float(time_value) > float(final_frame.frameValue) + 1.0e-12:
                    continue
                row = {"Index": index, "StepTime": time_value}
                for name in names:
                    row[name] = lookup.get(name, {}).get(time_value, "")
                energy_rows.append(row)
        _write_csv(
            os.path.join(out_dir, prefix + "_energy.csv"),
            ["Index", "StepTime", "ALLIE", "ALLSE", "ALLWK", "ALLDMD", "ALLPD", "ALLSD"],
            energy_rows,
        )

        peak = max(reaction_rows, key=lambda row: float(row["PeelForce_N"]))
        final_damage = damage_history_rows[-1]
        max_uvarm_row = max(
            interface_rows,
            key=lambda row: float(row["UVARM1Mean"]),
        )
        max_sdeg_row = max(
            interface_rows,
            key=lambda row: float(row["SDEGMean"]),
        )
        max_common_row = max(
            interface_rows,
            key=lambda row: float(row["DamageCommonMean"]),
        )
        max_residual_y = max(
            abs(float(row["EquilibriumResidualY_N"])) for row in reaction_rows
        )
        summary_rows = [
            {"Metric": "FrameCount", "Value": len(reaction_rows)},
            {"Metric": "SelectedSnapshotFrame", "Value": snapshot_frame_index},
            {
                "Metric": "RequestedTargetU2_mm",
                "Value": "" if requested_target_u is None else requested_target_u,
            },
            {"Metric": "FinalStepTime", "Value": float(final_frame.frameValue)},
            {"Metric": "FinalU2_mm", "Value": reaction_rows[-1]["U2_mm"]},
            {"Metric": "FinalPeelForce_N", "Value": reaction_rows[-1]["PeelForce_N"]},
            {"Metric": "PeakPeelForce_N", "Value": peak["PeelForce_N"]},
            {"Metric": "PeakForceU2_mm", "Value": peak["U2_mm"]},
            {"Metric": "MaxAbsEquilibriumResidualY_N", "Value": max_residual_y},
            {"Metric": "FinalUVARM1Max", "Value": final_damage["UVARM1Max"]},
            {"Metric": "FinalSDEGMax", "Value": final_damage["SDEGMax"]},
            {"Metric": "DamageCommonSource", "Value": final_common_source},
            {"Metric": "FinalDamageCommonMax", "Value": final_damage["DamageCommonMax"]},
            {
                "Metric": "FinalUVARM1MaxLocationX_mm",
                "Value": max_uvarm_row["CentroidX_mm"],
            },
            {
                "Metric": "FinalSDEGMaxLocationX_mm",
                "Value": max_sdeg_row["CentroidX_mm"],
            },
            {
                "Metric": "FinalDamageCommonMaxLocationX_mm",
                "Value": max_common_row["CentroidX_mm"],
            },
            {
                "Metric": "FinalDamagedLength_UVARM1_0p95_mm",
                "Value": final_damage["DamagedLength_UVARM1_0p95_mm"],
            },
        ]
        if energy_rows:
            final_energy = energy_rows[-1]
            allwk = final_energy.get("ALLWK", "")
            allie = final_energy.get("ALLIE", "")
            if allwk != "" and allie != "" and abs(float(allwk)) > 1.0e-30:
                summary_rows.append(
                    {
                        "Metric": "FinalEnergyBalanceRelative",
                        "Value": abs(float(allwk) - float(allie)) / abs(float(allwk)),
                    }
                )
            if final_energy.get("ALLDMD", "") != "":
                summary_rows.append(
                    {
                        "Metric": "FinalDamageDissipation",
                        "Value": final_energy["ALLDMD"],
                    }
                )
            if final_energy.get("ALLPD", "") != "":
                summary_rows.append(
                    {
                        "Metric": "FinalPlasticOrUserDissipation",
                        "Value": final_energy["ALLPD"],
                    }
                )
        _write_csv(
            os.path.join(out_dir, prefix + "_summary.csv"),
            ["Metric", "Value"],
            summary_rows,
        )
    finally:
        odb.close()

    print("EXTRACTED=" + out_dir)


if __name__ == "__main__":
    main()
