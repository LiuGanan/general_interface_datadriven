from __future__ import print_function

import argparse
import csv
import json
import math
import os

from odbAccess import openOdb


def _parse_targets(text):
    values = [float(value.strip()) for value in text.split(",") if value.strip()]
    if not values:
        raise ValueError("at least one target load factor is required")
    return values


def _read_reference_stations(path):
    rows = []
    with open(path, "r") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "Side": str(row["Side"]).title(),
                    "Initial_X": float(row["Initial_X"]),
                    "Initial_Y": float(row["Initial_Y"]),
                }
            )
    if not rows:
        raise ValueError("reference station CSV is empty: %s" % path)
    return rows


def _match_station_nodes(instance, station_rows, tolerance):
    nodes = list(instance.nodes)
    matches = []
    for station, row in enumerate(station_rows):
        best = None
        best_distance = None
        for node in nodes:
            dx = float(node.coordinates[0]) - row["Initial_X"]
            dy = float(node.coordinates[1]) - row["Initial_Y"]
            distance = math.sqrt(dx * dx + dy * dy)
            if best_distance is None or distance < best_distance:
                best = node
                best_distance = distance
        if best is None or best_distance > tolerance:
            raise ValueError(
                "could not match %s station %d within tolerance %.6g; nearest distance %.6g"
                % (row["Side"], station, tolerance, best_distance)
            )
        matches.append(
            {
                "Side": row["Side"],
                "Station": station,
                "NodeLabel": int(best.label),
                "Initial_X": float(best.coordinates[0]),
                "Initial_Y": float(best.coordinates[1]),
                "MatchDistance": float(best_distance),
            }
        )
    return matches


def _field_by_node(frame, field_name, instance):
    if field_name not in frame.fieldOutputs:
        return {}
    values = frame.fieldOutputs[field_name].getSubset(region=instance).values
    return dict((int(value.nodeLabel), value.data) for value in values)


def _find_set(root_assembly, names):
    node_sets = root_assembly.nodeSets
    lookup = dict((str(key).upper(), key) for key in node_sets.keys())
    for name in names:
        key = lookup.get(str(name).upper())
        if key is not None:
            return node_sets[key], str(key)
    return None, ""


def _reaction_x(frame, root_assembly, set_names):
    node_set, set_name = _find_set(root_assembly, set_names)
    if node_set is None or "RF" not in frame.fieldOutputs:
        return float("nan"), set_name
    values = frame.fieldOutputs["RF"].getSubset(region=node_set).values
    return float(sum(float(value.data[0]) for value in values)), set_name


def main():
    parser = argparse.ArgumentParser(
        description="Extract multi-load outer-interphase geometry and RF1 from a Job-3 ODB."
    )
    parser.add_argument("--odb", required=True)
    parser.add_argument("--reference-stations", required=True)
    parser.add_argument("--out-geometry", required=True)
    parser.add_argument("--out-reaction", required=True)
    parser.add_argument("--out-metadata", required=True)
    parser.add_argument("--step", default="Step-1")
    parser.add_argument("--instance", default="PART-1-1")
    parser.add_argument("--targets", default="0.25,0.50,0.75,1.00")
    parser.add_argument("--match-tolerance", type=float, default=2.0e-5)
    parser.add_argument(
        "--reaction-sets",
        default="_PICKEDSET15,RIGHT",
        help="Comma-separated assembly node-set candidates carrying prescribed U1.",
    )
    parser.add_argument("--gradient", default="forward")
    args = parser.parse_args()

    targets = _parse_targets(args.targets)
    reaction_sets = [value.strip() for value in args.reaction_sets.split(",") if value.strip()]
    reference_rows = _read_reference_stations(args.reference_stations)
    odb = openOdb(path=os.path.abspath(args.odb), readOnly=True)
    try:
        if args.step not in odb.steps:
            raise KeyError("ODB does not contain step %s" % args.step)
        assembly = odb.rootAssembly
        instance_lookup = dict((str(key).upper(), key) for key in assembly.instances.keys())
        instance_key = instance_lookup.get(str(args.instance).upper())
        if instance_key is None:
            raise KeyError(
                "ODB does not contain instance %s; available=%s"
                % (args.instance, sorted(assembly.instances.keys()))
            )
        instance = assembly.instances[instance_key]
        matches = _match_station_nodes(instance, reference_rows, args.match_tolerance)
        frames = list(odb.steps[args.step].frames)
        selected = [
            min(frames, key=lambda frame: abs(float(frame.frameValue) - target))
            for target in targets
        ]

        geometry_rows = []
        reaction_rows = []
        selected_metadata = []
        for target, frame in zip(targets, selected):
            displacement = _field_by_node(frame, "U", instance)
            for match in matches:
                data = displacement.get(match["NodeLabel"])
                if data is None:
                    raise KeyError("missing U for node %d" % match["NodeLabel"])
                u1 = float(data[0])
                u2 = float(data[1])
                geometry_rows.append(
                    {
                        "Gradient": args.gradient,
                        "TargetLoadFactor": float(target),
                        "LoadFactor": float(frame.frameValue),
                        "Side": match["Side"],
                        "Station": match["Station"],
                        "NodeLabel": match["NodeLabel"],
                        "Initial_X": match["Initial_X"],
                        "Initial_Y": match["Initial_Y"],
                        "Deformed_X": match["Initial_X"] + u1,
                        "Deformed_Y": match["Initial_Y"] + u2,
                        "U1": u1,
                        "U2": u2,
                    }
                )
            reaction, reaction_set = _reaction_x(frame, assembly, reaction_sets)
            reaction_rows.append(
                {
                    "Gradient": args.gradient,
                    "TargetLoadFactor": float(target),
                    "LoadFactor": float(frame.frameValue),
                    "Reaction_X": reaction,
                    "AbsReaction_X": abs(reaction),
                    "ReactionSet": reaction_set,
                }
            )
            selected_metadata.append(
                {
                    "target": float(target),
                    "frame_value": float(frame.frameValue),
                    "increment_number": int(frame.incrementNumber),
                }
            )

        for path in (args.out_geometry, args.out_reaction, args.out_metadata):
            parent = os.path.dirname(os.path.abspath(path))
            if parent and not os.path.isdir(parent):
                os.makedirs(parent)

        with open(args.out_geometry, "w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(geometry_rows[0].keys()))
            writer.writeheader()
            writer.writerows(geometry_rows)
        with open(args.out_reaction, "w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(reaction_rows[0].keys()))
            writer.writeheader()
            writer.writerows(reaction_rows)
        metadata = {
            "odb": os.path.abspath(args.odb),
            "step": args.step,
            "instance": str(instance_key),
            "gradient": args.gradient,
            "targets": targets,
            "selected_frames": selected_metadata,
            "station_count": len(matches),
            "max_station_match_distance": max(row["MatchDistance"] for row in matches),
            "reaction_set_candidates": reaction_sets,
            "assembly_node_sets": sorted(str(key) for key in assembly.nodeSets.keys()),
        }
        with open(args.out_metadata, "w") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
        print("wrote %s" % args.out_geometry)
        print("wrote %s" % args.out_reaction)
        print("wrote %s" % args.out_metadata)
    finally:
        odb.close()


if __name__ == "__main__":
    main()
