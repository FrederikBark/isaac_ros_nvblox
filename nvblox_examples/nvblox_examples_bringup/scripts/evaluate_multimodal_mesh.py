#!/usr/bin/env python3
# Copyright 2026 TU Darmstadt
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
"""
Compare nvblox meshes of the synthetic multi-modal data with the ground truth.

Takes the folder written by the `save_ply` service (ros2_mesh.ply, ros2_thermal_mesh.ply) for a
map built from multimodal_test_data.py, and compares every vertex with the scene it was
generated from:
  - ground truth = surface hit by a short ray from the vertex along its (negative) normal,
    evaluated with the generator's own materials (color with shading, apparent temperature,
    i.e. what an ideal sensor would measure),
  - "edge" vertices: within --edge-radius along the surface of a boundary between materials
    of different color (color), or of a temperature change (thermal, incl. hot spots within
    one material). Blur shows up as error there.

Reports for color (mean absolute error over RGB, 0..255) and temperature (degrees C):
coverage, mean absolute error, RMSE, 95th percentile, bias, and the same for edge vertices.
Appearance is only scored on vertices within --max-geometry-error of the true surface; the
geometry error itself is reported separately.
"voxel floor": the error a perfect map would still have at this voxel size (every voxel holds
the exact value at its center, vertices take the voxel they fall into).

Usage:
  evaluate_multimodal_mesh.py <ply_folder> [<ply_folder> ...] [--json out.json]
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multimodal_test_data as scene  # noqa: E402


def read_ply(path):
    """Read the vertices of an ASCII PLY (as written by nvblox) into a dict of properties."""
    with open(path) as f:
        num_vertices = 0
        properties = []
        current_element = None
        for line in f:
            words = line.split()
            if words[0] == 'element':
                current_element = words[1]
                if current_element == 'vertex':
                    num_vertices = int(words[2])
            elif words[0] == 'property' and current_element == 'vertex':
                properties.append(words[-1])
            elif words[0] == 'end_header':
                break
        data = np.loadtxt(f, max_rows=num_vertices, ndmin=2)
    return {name: data[:, i] for i, name in enumerate(properties)}


def ground_truth(points, normals, max_distance=0.15, return_distance=False):
    """
    Ground truth surface attributes for points near the surface with the given normals.

    With return_distance, also returns the signed distance from the point to the true surface
    along the normal (geometry error of a mesh vertex).
    """
    n = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n, 1e-9)
    origins = points + normals * max_distance
    dist, hit_normals, mat, _ = scene.raycast(origins, -normals, lidar=False)
    valid = dist < 2.0 * max_distance
    hits = origins - normals * dist[:, None]
    rgb, _, apparent, _ = scene.surface_attributes(hits, hit_normals, mat)
    if return_distance:
        return rgb, apparent, mat, valid, dist - max_distance
    return rgb, apparent, mat, valid


def tangents(normals):
    """Two unit vectors orthogonal to each normal."""
    helper = np.where(np.abs(normals[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    t1 = np.cross(normals, helper)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(normals, t1)
    return t1, t2


def edge_mask(points, normals, gt_rgb, gt_temp, gt_mat, radius, rgb_threshold, temp_threshold):
    """
    Vertices close to a boundary, i.e. where blur shows up.

    Color: a different material within `radius` whose color differs by more than
    rgb_threshold. Texture within a material (e.g. 1 cm floor joints) is finer than a voxel
    and therefore not counted as an edge.
    Thermal: the temperature changes by more than temp_threshold within `radius` (also hot
    spots within one material).
    """
    t1, t2 = tangents(normals / np.linalg.norm(normals, axis=1, keepdims=True))
    rgb_edge = np.zeros(len(points), dtype=bool)
    temp_edge = np.zeros(len(points), dtype=bool)
    for direction in (t1, -t1, t2, -t2):
        rgb, temp, mat, valid = ground_truth(points + radius * direction, normals)
        rgb_edge |= valid & (mat != gt_mat) & (np.abs(rgb - gt_rgb).mean(axis=1) > rgb_threshold)
        temp_edge |= valid & (np.abs(temp - gt_temp) > temp_threshold)
    return rgb_edge, temp_edge


def voxel_oracle(points, normals, voxel_size):
    """
    Ground truth at the center of the voxel containing each vertex.

    This is what the mesh would show if every voxel held the exact value of the surface at its
    center (nvblox colors a vertex with the voxel it falls into), i.e. the error floor of the
    voxel resolution.
    """
    centers = (np.floor(points / voxel_size) + 0.5) * voxel_size
    return ground_truth(centers, normals, max_distance=0.15 + voxel_size)


def stats(error):
    """Error statistics; error: signed per-vertex error."""
    if len(error) == 0:
        return {'n': 0}
    abs_error = np.abs(error)
    return {
        'n': int(len(error)),
        'mae': float(abs_error.mean()),
        'rmse': float(np.sqrt((error ** 2).mean())),
        'p95': float(np.percentile(abs_error, 95)),
        'bias': float(error.mean()),
    }


def evaluate(folder, edge_radius, rgb_threshold, temp_threshold, voxel_size,
             max_geometry_error, color_mesh='ros2_mesh.ply',
             thermal_mesh='ros2_thermal_mesh.ply'):
    result = {'folder': folder}
    for kind, filename in (('color', color_mesh), ('thermal', thermal_mesh)):
        path = os.path.join(folder, filename)
        if not os.path.exists(path):
            continue
        ply = read_ply(path)
        points = np.stack([ply['x'], ply['y'], ply['z']], axis=1)
        normals = np.stack([ply['nx'], ply['ny'], ply['nz']], axis=1)
        gt_rgb, gt_temp, gt_mat, valid, geometry_error = ground_truth(points, normals,
                                                                      return_distance=True)
        # Appearance is only scored where the mesh geometry is right; elsewhere (e.g. a gap
        # smaller than a voxel that is filled in) the ground truth along the normal belongs to
        # a different surface than the one the map has there.
        geometry_ok = valid & (np.abs(geometry_error) <= max_geometry_error)
        geometry = {'n': int(valid.sum()),
                    'median_abs_cm': float(100 * np.median(np.abs(geometry_error[valid]))),
                    'p95_abs_cm': float(100 * np.percentile(np.abs(geometry_error[valid]), 95)),
                    'excluded': float(1.0 - geometry_ok.sum() / max(valid.sum(), 1))}
        valid = geometry_ok
        rgb_edge, temp_edge = edge_mask(points, normals, gt_rgb, gt_temp, gt_mat, edge_radius,
                                        rgb_threshold, temp_threshold)
        oracle_rgb, oracle_temp, _, oracle_valid = voxel_oracle(points, normals, voxel_size)
        if kind == 'color':
            rgb = np.stack([ply['red'], ply['green'], ply['blue']], axis=1)
            # Unobserved vertices are exactly nvblox's default gray (127, 127, 127).
            observed = ~np.all(rgb == 127, axis=1)
            error = (rgb - gt_rgb).mean(axis=1)  # signed mean over channels
            abs_error = np.abs(rgb - gt_rgb).mean(axis=1)
            mask = valid & observed
            entry = {'vertices': int(len(points)), 'coverage': float(mask.mean()),
                     'geometry': geometry}
            entry['all'] = stats(error[mask])
            entry['all']['mae'] = float(abs_error[mask].mean())
            entry['edge'] = stats(error[mask & rgb_edge])
            if entry['edge']['n']:
                entry['edge']['mae'] = float(abs_error[mask & rgb_edge].mean())
            entry['flat'] = stats(error[mask & ~rgb_edge])
            if entry['flat']['n']:
                entry['flat']['mae'] = float(abs_error[mask & ~rgb_edge].mean())
            # Global brightness gain (e.g. camera vignetting/exposure) removed, so that a
            # uniform offset does not hide blur.
            pred, truth = rgb[mask], gt_rgb[mask]
            gain = float((pred * truth).sum() / max((pred * pred).sum(), 1e-9))
            abs_error_gain = np.abs(np.clip(rgb * gain, 0, 255) - gt_rgb).mean(axis=1)
            entry['gain'] = gain
            for band, band_mask in (('all', mask), ('flat', mask & ~rgb_edge),
                                    ('edge', mask & rgb_edge)):
                if entry[band]['n']:
                    entry[band]['mae_gain_corrected'] = float(abs_error_gain[band_mask].mean())
            # Error floor of the voxel resolution, on the same vertices.
            oracle_abs = np.abs(oracle_rgb - gt_rgb).mean(axis=1)
            for band, band_mask in (('all', mask), ('edge', mask & rgb_edge)):
                m = band_mask & oracle_valid
                entry[band]['voxel_floor_mae'] = float(oracle_abs[m].mean()) if m.any() else None
        else:
            temp = ply['temperature']
            observed = np.isfinite(temp)
            mask = valid & observed
            error = temp - gt_temp
            entry = {'vertices': int(len(points)), 'coverage': float(mask.mean()),
                     'geometry': geometry}
            entry['all'] = stats(error[mask])
            entry['edge'] = stats(error[mask & temp_edge])
            entry['flat'] = stats(error[mask & ~temp_edge])
            entry['gt_miss'] = float((~valid).mean())
            oracle_abs = np.abs(oracle_temp - gt_temp)
            for band, band_mask in (('all', mask), ('edge', mask & temp_edge)):
                m = band_mask & oracle_valid
                entry[band]['voxel_floor_mae'] = float(oracle_abs[m].mean()) if m.any() else None
        result[kind] = entry
    return result


def print_result(result):
    print(f"\n{result['folder']}")
    for kind, unit in (('color', ''), ('thermal', ' C')):
        if kind not in result:
            continue
        e = result[kind]
        gain_str = f", brightness gain {e['gain']:.3f}" if 'gain' in e else ''
        g = e['geometry']
        print(f"  {kind:7s} coverage {100 * e['coverage']:5.1f}% of {e['vertices']} vertices"
              f"{gain_str}; geometry error median {g['median_abs_cm']:.1f} cm, P95 "
              f"{g['p95_abs_cm']:.1f} cm, {100 * g['excluded']:.1f}% of vertices excluded")
        for band in ('all', 'flat', 'edge'):
            s = e[band]
            if not s['n']:
                continue
            floor = s.get('voxel_floor_mae')
            floor_str = f"  (voxel floor {floor:5.2f})" if floor is not None else ''
            if 'mae_gain_corrected' in s:
                floor_str = f"  gain-corr. MAE {s['mae_gain_corrected']:6.2f}" + floor_str
            print(f"    {band:4s} n={s['n']:7d}  MAE {s['mae']:6.2f}{unit}  RMSE {s['rmse']:6.2f}"
                  f"  P95 {s['p95']:6.2f}  bias {s['bias']:+6.2f}{floor_str}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folders', nargs='+', help='Folders written by the save_ply service.')
    parser.add_argument('--edge-radius', type=float, default=0.05,
                        help='Radius [m] for detecting material boundaries (default 0.05).')
    parser.add_argument('--rgb-threshold', type=float, default=25.0,
                        help='Color change (mean over RGB) that marks an edge (default 25).')
    parser.add_argument('--temp-threshold', type=float, default=2.0,
                        help='Temperature change [C] that marks an edge (default 2).')
    parser.add_argument('--voxel-size', type=float, default=0.05,
                        help='Voxel size [m] of the map, for the voxel resolution error floor.')
    parser.add_argument('--max-geometry-error', type=float, default=0.02,
                        help='Vertices further [m] from the true surface are not scored for '
                        'appearance (default 0.02).')
    parser.add_argument('--color-mesh', default='ros2_mesh.ply',
                        help='Color mesh file in each folder (default ros2_mesh.ply; '
                        'post_colored_mesh.ply for ~/colorize_mesh output).')
    parser.add_argument('--thermal-mesh', default='ros2_thermal_mesh.ply',
                        help='Thermal mesh file in each folder (default ros2_thermal_mesh.ply; '
                        'post_colored_thermal_mesh.ply for ~/colorize_mesh output).')
    parser.add_argument('--json', help='Write the results to this JSON file.')
    args = parser.parse_args(argv)
    results = [evaluate(folder, args.edge_radius, args.rgb_threshold, args.temp_threshold,
                        args.voxel_size, args.max_geometry_error, args.color_mesh,
                        args.thermal_mesh)
               for folder in args.folders]
    for result in results:
        print_result(result)
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(results, f, indent=2)
    return 0


if __name__ == '__main__':
    sys.exit(main())
