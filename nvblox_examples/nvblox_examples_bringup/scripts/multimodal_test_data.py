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
Synthetic multi-modal test data for nvblox: LiDAR + RGB camera + thermal camera.

Scene: a 12 x 8 x 3.5 m lab with windows, radiators (with warm air plumes on the wall), desks,
a laptop and monitor, a server rack, a 3D printer, a kettle, hot and cold water pipes, ceiling
lamps, a plant and two people. A robot drives a smooth 30 s loop through the room.

Sensors (rigidly mounted on base_link):
  - LiDAR, Ouster OS0-64 like (512 x 64 beams, 90 deg vertical FoV, 10 Hz, rotating, range
    noise, dropouts, no returns through window glass) on /lidar/points (frame `lidar`).
    Fields: x, y, z, intensity, t (uint32 ns since scan start, points are not deskewed),
    reflectivity, ring, and the attributes an upstream camera-LiDAR fusion would add:
      rgb          packed float (PCL), NaN for points the RGB camera does not see,
      temperature  float32 centi-Kelvin, 0 for points the thermal camera does not see.
  - RGB camera, 424 x 240, 87 deg HFoV, 5 Hz, rectified: /rgb_camera/image_raw (rgb8),
    /rgb_camera/camera_info (frame `rgb_camera_optical`).
  - Radiometric thermal camera (Boson 320 like), 320 x 256, 50 deg HFoV, 9 Hz, rectified:
    /thermal_camera/image_raw (mono16, centi-Kelvin), /thermal_camera/camera_info
    (frame `thermal_camera_optical`). Shows apparent temperatures: low-emissivity metal
    (kettle, table legs) reflects the room and looks colder than it is.
  - TF odom -> base_link at 100 Hz. The sensor mounts are sent on /tf as well (constant), so
    a bag replays them without needing latched /tf_static.

Usage:
  live (publishes /clock, run consumers with use_sim_time):
    ros2 run nvblox_examples_bringup multimodal_test_data.py
  write a bag:
    ros2 run nvblox_examples_bringup multimodal_test_data.py --bag <output_dir> [--duration 30]
"""

import argparse
import math
import sys
import time

import numpy as np

START_TIME_NS = 1_795_428_000 * 1_000_000_000  # Fixed start time, for reproducible bags.
ABSOLUTE_ZERO_C = -273.15

# ===================================== Scene ======================================

ROOM_MIN = np.array([0.0, 0.0, 0.0])
ROOM_MAX = np.array([12.0, 8.0, 3.5])

# Windows in the south wall (y = 0): [x_min, x_max, z_min, z_max]. Glass is transparent for
# the LiDAR (no return), but opaque and cold for the thermal camera.
WINDOWS = [(1.8, 4.2, 1.0, 2.3), (7.8, 10.2, 1.0, 2.3)]
WINDOW_FRAME_M = 0.06
DOOR = (5.8, 6.8, 0.0, 2.1)  # West wall (x = 0): [y_min, y_max, z_min, z_max].

# Materials: name -> (rgb, temperature [C], emissivity, lidar reflectivity [0, 1]).
# Temperatures are refined per surface in surface_attributes().
MATERIALS = {
    'floor': ((128, 128, 124), 19.5, 0.95, 0.35),
    'ceiling': ((238, 238, 236), 23.5, 0.95, 0.70),
    'wall': ((232, 229, 220), 20.8, 0.94, 0.75),
    'wall_accent': ((118, 138, 158), 20.8, 0.94, 0.45),
    'outer_wall': ((232, 229, 220), 19.2, 0.94, 0.75),
    'glass': ((185, 212, 235), 9.5, 0.92, 0.05),
    'window_frame': ((245, 245, 245), 15.5, 0.92, 0.80),
    'door': ((150, 104, 62), 20.4, 0.92, 0.50),
    'radiator': ((242, 242, 240), 52.0, 0.93, 0.85),
    'table_wood': ((166, 121, 72), 21.0, 0.92, 0.55),
    'metal': ((95, 96, 102), 20.5, 0.30, 0.90),
    'laptop': ((52, 52, 58), 35.0, 0.90, 0.20),
    'screen': ((40, 62, 112), 31.5, 0.90, 0.10),
    'monitor': ((26, 26, 30), 32.0, 0.90, 0.15),
    'kettle': ((205, 205, 210), 82.0, 0.25, 0.90),
    'mug': ((230, 230, 228), 55.0, 0.92, 0.70),
    'rack': ((40, 42, 46), 29.0, 0.90, 0.25),
    'printer': ((62, 62, 68), 31.0, 0.90, 0.30),
    'shelf': ((112, 82, 52), 21.0, 0.92, 0.45),
    'cardboard': ((182, 142, 92), 21.0, 0.93, 0.55),
    'lamp': ((252, 252, 246), 41.0, 0.90, 0.85),
    'pipe_hot': ((205, 205, 205), 47.0, 0.90, 0.70),
    'pipe_cold': ((150, 160, 172), 13.5, 0.90, 0.70),
    'skin': ((224, 172, 140), 34.5, 0.98, 0.40),
    'hair': ((60, 45, 35), 31.0, 0.98, 0.20),
    'shirt_red': ((176, 42, 44), 30.5, 0.95, 0.45),
    'shirt_blue': ((42, 72, 160), 30.0, 0.95, 0.40),
    'pants': ((42, 42, 52), 28.5, 0.95, 0.30),
    'pot': ((152, 82, 52), 20.0, 0.93, 0.45),
    'plant': ((62, 122, 52), 18.8, 0.97, 0.50),
    'extinguisher': ((200, 22, 22), 20.0, 0.90, 0.60),
}
MATERIAL_NAMES = list(MATERIALS)
MAT = {name: i for i, name in enumerate(MATERIAL_NAMES)}
AMBIENT_REFLECTED_C = 21.0  # Temperature of the surroundings reflected by low-emissivity surfaces.


def _table(x0, y0, x1, y1, height, top=0.04, leg=0.05):
    """Table top plus four legs as boxes."""
    boxes = [(x0, y0, height - top, x1, y1, height, 'table_wood')]
    for lx, ly in [(x0, y0), (x1 - leg, y0), (x0, y1 - leg), (x1 - leg, y1 - leg)]:
        boxes.append((lx, ly, 0.0, lx + leg, ly + leg, height - top, 'metal'))
    return boxes


def _person(x, y, shirt):
    """Two legs, torso and head. Returns (cylinders, spheres)."""
    cylinders = [
        ('z', x - 0.09, y, 0.08, 0.0, 0.86, 'pants'),
        ('z', x + 0.09, y, 0.08, 0.0, 0.86, 'pants'),
        ('z', x, y, 0.19, 0.86, 1.46, shirt),
        ('z', x, y, 0.06, 1.46, 1.55, 'skin'),  # neck
    ]
    spheres = [(x, y, 1.65, 0.115, 'skin')]
    return cylinders, spheres


BOXES = [
    # Radiators under the windows, against the south wall.
    (2.0, 0.02, 0.15, 4.0, 0.12, 0.75, 'radiator'),
    (8.0, 0.02, 0.15, 10.0, 0.12, 0.75, 'radiator'),
    # Desk along the north wall with laptop and monitor.
    *_table(0.8, 7.1, 3.2, 7.9, 0.76),
    (1.20, 7.25, 0.76, 1.56, 7.50, 0.78, 'laptop'),
    (1.20, 7.50, 0.78, 1.56, 7.52, 1.00, 'screen'),
    (2.20, 7.62, 0.95, 2.80, 7.66, 1.30, 'monitor'),
    (2.47, 7.62, 0.76, 2.53, 7.68, 0.95, 'metal'),
    # Island table in the middle of the room.
    *_table(5.0, 3.4, 7.0, 4.6, 0.92),
    # Workbench with a 3D printer along the west wall.
    *_table(0.1, 1.0, 0.9, 3.0, 0.90),
    (0.20, 1.50, 0.90, 0.70, 2.00, 1.40, 'printer'),
    # Server rack and shelf along the east wall.
    (11.20, 5.00, 0.00, 11.90, 6.20, 2.00, 'rack'),
    (11.50, 0.80, 0.00, 11.95, 2.60, 1.80, 'shelf'),
    (11.55, 1.00, 1.80, 11.90, 1.40, 2.10, 'cardboard'),
    (11.55, 1.60, 1.80, 11.90, 2.20, 2.00, 'cardboard'),
    # Ceiling lamps.
    (3.0, 2.0, 3.40, 4.2, 2.3, 3.46, 'lamp'),
    (7.8, 2.0, 3.40, 9.0, 2.3, 3.46, 'lamp'),
    (3.0, 5.7, 3.40, 4.2, 6.0, 3.46, 'lamp'),
    (7.8, 5.7, 3.40, 9.0, 6.0, 3.46, 'lamp'),
]

# Axis-aligned cylinders: (axis, a, b, radius, min, max, material). For axis 'z', (a, b) is the
# (x, y) center and min/max the z extent; for axis 'x', (a, b) is the (y, z) center.
CYLINDERS = [
    ('z', 6.55, 4.20, 0.08, 0.92, 1.16, 'kettle'),
    ('z', 5.45, 3.80, 0.04, 0.92, 1.02, 'mug'),
    ('z', 0.50, 0.50, 0.20, 0.00, 0.40, 'pot'),
    ('z', 0.15, 5.45, 0.08, 0.20, 0.80, 'extinguisher'),
    ('x', 7.85, 2.90, 0.05, 0.00, 12.0, 'pipe_hot'),
    ('x', 7.85, 2.70, 0.04, 0.00, 12.0, 'pipe_cold'),
]
SPHERES = [(0.50, 0.50, 0.75, 0.35, 'plant')]  # (x, y, z, radius, material)
for _x, _y, _shirt in [(8.5, 6.9, 'shirt_red'), (2.0, 6.55, 'shirt_blue')]:
    _c, _s = _person(_x, _y, _shirt)
    CYLINDERS += _c
    SPHERES += _s

BOX_MIN = np.array([b[0:3] for b in BOXES], dtype=np.float64)
BOX_MAX = np.array([b[3:6] for b in BOXES], dtype=np.float64)
BOX_MAT = np.array([MAT[b[6]] for b in BOXES])
BOX_CENTER = 0.5 * (BOX_MIN + BOX_MAX)
BOX_RADIUS_SQ = np.sum((0.5 * (BOX_MAX - BOX_MIN)) ** 2, axis=1)


def _noise(points, cell, seed):
    """Blocky value noise in [-1, 1] on a grid with the given cell size (repeatable)."""
    cells = np.floor(points / cell)
    h = np.sin(cells @ np.array([12.9898, 78.233, 37.719]) + seed * 17.0) * 43758.5453
    return 2.0 * (h - np.floor(h)) - 1.0


def raycast(origins, directions, lidar):
    """
    Cast rays (origins/directions: N x 3, directions unit length) into the scene.

    Returns distance, surface normal (facing the room/outwards), material id and a validity
    mask (False: LiDAR ray through a window, i.e. no return).
    """
    n = len(directions)
    o = origins if origins.ndim == 2 else np.broadcast_to(origins, (n, 3))
    d = directions
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_d = 1.0 / d
        # Finite everywhere, so the slab test never produces NaN (0 * inf).
        inv_d_safe = 1.0 / np.where(np.abs(d) < 1e-12, 1e-12, d)

        # Room (seen from inside): first exit through one of the six faces.
        t_faces = np.where(d > 0, (ROOM_MAX - o) * inv_d, np.where(d < 0, (ROOM_MIN - o) * inv_d,
                                                                        np.inf))
        axis = np.argmin(t_faces, axis=1)
        t = t_faces[np.arange(n), axis]
        positive = d[np.arange(n), axis] > 0
        normal = np.zeros((n, 3))
        normal[np.arange(n), axis] = np.where(positive, -1.0, 1.0)
        p = o + d * t[:, None]
        mat = np.full(n, MAT['wall'])
        mat[(axis == 2) & ~positive] = MAT['floor']
        mat[(axis == 2) & positive] = MAT['ceiling']
        mat[(axis == 0) & positive] = MAT['wall_accent']
        south = (axis == 1) & ~positive
        mat[south] = MAT['outer_wall']
        valid = np.ones(n, dtype=bool)
        for x0, x1, z0, z1 in WINDOWS:
            in_frame = south & (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 2] > z0) & (p[:, 2] < z1)
            in_glass = (in_frame & (p[:, 0] > x0 + WINDOW_FRAME_M) & (p[:, 0] < x1 - WINDOW_FRAME_M)
                        & (p[:, 2] > z0 + WINDOW_FRAME_M) & (p[:, 2] < z1 - WINDOW_FRAME_M))
            mat[in_frame] = MAT['window_frame']
            mat[in_glass] = MAT['glass']
            if lidar:
                valid[in_glass] = False
        west = (axis == 0) & ~positive
        mat[west & (p[:, 1] > DOOR[0]) & (p[:, 1] < DOOR[1]) & (p[:, 2] < DOOR[3])] = MAT['door']

        # Boxes: cheap bounding sphere test first, slab method only for the candidate rays.
        single_origin = origins.ndim == 1
        for box_min, box_max, box_mat, center, radius_sq in zip(BOX_MIN, BOX_MAX, BOX_MAT,
                                                                BOX_CENTER, BOX_RADIUS_SQ):
            oc = center - origins
            if single_origin:
                along = d @ oc
                dist_sq = oc @ oc - along * along
            else:
                along = np.einsum('ij,ij->i', d, oc)
                dist_sq = np.einsum('ij,ij->i', oc, oc) - along * along
            cand = np.nonzero((dist_sq < radius_sq) & (along > -math.sqrt(radius_sq)))[0]
            if len(cand) == 0:
                continue
            oo = o[cand]
            inv = inv_d_safe[cand]
            t1 = (box_min - oo) * inv
            t2 = (box_max - oo) * inv
            t_near = np.minimum(t1, t2)
            t_enter = t_near.max(axis=1)
            t_exit = np.maximum(t1, t2).min(axis=1)
            hit = (t_exit >= t_enter) & (t_enter > 1e-6) & (t_enter < t[cand])
            if not np.any(hit):
                continue
            idx = cand[hit]
            enter_axis = np.argmax(t_near[hit], axis=1)
            t[idx] = t_enter[hit]
            mat[idx] = box_mat
            normal[idx] = 0.0
            normal[idx, enter_axis] = -np.sign(d[idx, enter_axis])
            valid[idx] = True

        # Axis-aligned cylinders (mantle and caps).
        for axis_name, a, b, radius, lo, hi, material in CYLINDERS:
            ax = 2 if axis_name == 'z' else 0
            ia, ib = (0, 1) if ax == 2 else (1, 2)
            oa, ob = o[:, ia] - a, o[:, ib] - b
            da, db = d[:, ia], d[:, ib]
            qa = da * da + db * db
            qb = 2.0 * (oa * da + ob * db)
            qc = oa * oa + ob * ob - radius * radius
            disc = qb * qb - 4.0 * qa * qc
            t_c = (-qb - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * qa)
            along = o[:, ax] + t_c * d[:, ax]
            hit_side = (disc > 0) & (t_c > 1e-6) & (along > lo) & (along < hi)
            t_cand = np.where(hit_side, t_c, np.inf)
            n_side = np.zeros((n, 3))
            n_side[:, ia] = (oa + t_c * da) / radius
            n_side[:, ib] = (ob + t_c * db) / radius
            # Caps
            for cap, sign in [(lo, -1.0), (hi, 1.0)]:
                t_cap = (cap - o[:, ax]) * inv_d[:, ax]
                ca = oa + t_cap * da
                cb = ob + t_cap * db
                hit_cap = (t_cap > 1e-6) & (ca * ca + cb * cb < radius * radius) & (t_cap < t_cand)
                t_cand = np.where(hit_cap, t_cap, t_cand)
                n_side[hit_cap] = 0.0
                n_side[hit_cap, ax] = sign
            closer = t_cand < t
            t = np.where(closer, t_cand, t)
            normal[closer] = n_side[closer]
            mat[closer] = MAT[material]
            valid[closer] = True

        # Spheres.
        for cx, cy, cz, radius, material in SPHERES:
            oc = o - np.array([cx, cy, cz])
            qb = np.einsum('ij,ij->i', oc, d)
            qc = np.einsum('ij,ij->i', oc, oc) - radius * radius
            disc = qb * qb - qc
            t_s = -qb - np.sqrt(np.maximum(disc, 0.0))
            closer = (disc > 0) & (t_s > 1e-6) & (t_s < t)
            t = np.where(closer, t_s, t)
            normal[closer] = (oc[closer] + t_s[closer, None] * d[closer]) / radius
            mat[closer] = MAT[material]
            valid[closer] = True

    return t, normal, mat, valid


def surface_attributes(points, normals, mat):
    """
    Attributes of the surface points.

    Returns rgb (N x 3, float 0..255, with shading), the true temperature [C], the apparent
    temperature seen by a thermal camera [C] (emissivity) and the LiDAR reflectivity [0, 1].
    """
    base_rgb = np.array([MATERIALS[m][0] for m in MATERIAL_NAMES], dtype=np.float64)[mat]
    temp = np.array([MATERIALS[m][1] for m in MATERIAL_NAMES])[mat].astype(np.float64)
    emissivity = np.array([MATERIALS[m][2] for m in MATERIAL_NAMES])[mat]
    reflectivity = np.array([MATERIALS[m][3] for m in MATERIAL_NAMES])[mat].astype(np.float64)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    def is_(*names):
        return np.isin(mat, [MAT[name] for name in names])

    # --- Texture ---
    rgb = base_rgb.copy()
    rgb += 6.0 * _noise(points, 0.02, 1)[:, None]
    floor = is_('floor')
    rgb[floor] += 14.0 * _noise(points[floor], 0.015, 2)[:, None]
    joints = floor & ((np.abs(x - np.round(x)) < 0.01) | (np.abs(y - np.round(y)) < 0.01))
    rgb[joints] *= 0.75  # expansion joints every meter
    wood = is_('table_wood', 'door', 'shelf')
    grain = np.sin(x * 37.0 + 3.0 * np.sin(y * 5.0 + z * 3.0)) + 0.5 * np.sin(y * 61.0)
    rgb[wood] += 12.0 * grain[wood, None]
    radiator = is_('radiator')
    ribs = (np.mod(x, 0.05) < 0.012)
    rgb[radiator & ribs] *= 0.82
    rack_front = is_('rack') & (normals[:, 0] < -0.5)
    leds = rack_front & (np.mod(z, 0.18) < 0.015) & (np.mod(y, 0.6) < 0.03)
    rgb[leds] = (60, 230, 90)
    plant = is_('plant')
    rgb[plant] += 30.0 * _noise(points[plant], 0.04, 3)[:, None]

    # Diffuse lighting from the ceiling lamps and the windows (fixed, so all views agree).
    light = np.array([0.15, -0.35, 0.92])
    light /= np.linalg.norm(light)
    shading = 0.62 + 0.38 * np.clip(normals @ light, 0.0, 1.0)
    shading[is_('lamp', 'screen', 'glass')] = 1.0  # emissive / bright outside
    rgb = np.clip(rgb * shading[:, None], 0.0, 255.0)

    # --- Temperatures ---
    walls = is_('wall', 'wall_accent', 'outer_wall')
    temp[walls] += 0.35 * (z[walls] - 1.5)  # warm air rises
    # Warm air plumes above the radiators on the south wall.
    south = is_('outer_wall', 'window_frame', 'glass')
    for x0, x1 in [(2.0, 4.0), (8.0, 10.0)]:
        xc, half = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
        across = np.exp(-np.maximum(np.abs(x - xc) - half, 0.0) ** 2 / 0.08)
        above = np.where(z > 0.75, np.exp(-(z - 0.75) / 0.9), 0.0)
        temp[south] += 7.0 * (across * above)[south]
    # Warm wall above the server rack, warm floor below the radiators.
    east = is_('wall_accent')
    temp[east] += (5.0 * np.exp(-((y - 5.6) / 0.7) ** 2) * np.where(z > 1.9, np.exp(-(z - 2.0)),
                                                                    0.0))[east]
    temp[floor] += 1.5 * np.exp(-y / 0.6)[floor] * (
        np.exp(-((x - 3.0) / 1.2) ** 2) + np.exp(-((x - 9.0) / 1.2) ** 2))[floor]
    # Glass is colder at the bottom (cold air drop), radiators hotter at the top (inlet).
    glass = is_('glass')
    temp[glass] += 1.2 * (z[glass] - 1.6)
    temp[radiator] += 7.0 * (z[radiator] - 0.45) / 0.3 + 1.0 * np.where(ribs, 1.0, -0.5)[radiator]
    # Ceiling warmer around the lamps.
    ceiling = is_('ceiling')
    for lx, ly in [(3.6, 2.15), (8.4, 2.15), (3.6, 5.85), (8.4, 5.85)]:
        temp[ceiling] += (6.0 * np.exp(-((x - lx) ** 2 + (y - ly) ** 2) / 0.4))[ceiling]
    # Server rack: hot exhaust on the top, intake front cooler with warm LED rows.
    rack = is_('rack')
    temp[rack & (normals[:, 2] > 0.5)] = 41.0
    temp[rack_front] = 26.0 + 2.0 * (z[rack_front] / 2.0)
    # 3D printer: hot bed level on the front, warm motor block on top.
    printer = is_('printer')
    temp[printer & (z > 0.95) & (z < 1.0)] = 58.0
    temp[printer & (normals[:, 2] > 0.5)] = 38.0
    # Laptop warmer at the back (CPU), monitor warmer at the top (vents).
    laptop = is_('laptop')
    temp[laptop] += 3.0 * np.clip((y[laptop] - 7.25) / 0.25, 0.0, 1.0)
    monitor = is_('monitor')
    temp[monitor] += 5.0 * np.clip((z[monitor] - 1.0) / 0.3, 0.0, 1.0)
    # People: face warmer than the back of the head, sleeves/torso slightly patchy.
    clothes = is_('shirt_red', 'shirt_blue', 'pants')
    temp[clothes] += 0.6 * _noise(points[clothes], 0.08, 4)
    # Small surface variation everywhere.
    temp += 0.15 * _noise(points, 0.05, 5)

    apparent = emissivity * temp + (1.0 - emissivity) * AMBIENT_REFLECTED_C
    return rgb, temp, apparent, reflectivity


# ===================================== Robot and sensors ======================================

LOOP_PERIOD_S = 30.0


def rotation_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_y(pitch):
    c, s = math.cos(pitch), math.sin(pitch)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


# Optical frame (z forward, x right, y down) expressed in a body frame (x forward, z up).
R_BODY_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def base_pose(t_s):
    """Pose of base_link in odom at time t_s (rotation, translation)."""
    w = 2.0 * math.pi / LOOP_PERIOD_S
    theta = w * t_s - 0.5 * math.pi
    x = 6.0 + 3.2 * math.cos(theta)
    y = 4.0 + 2.0 * math.sin(theta) + 0.3 * math.sin(2.0 * theta)
    dx = -3.2 * math.sin(theta)
    dy = 2.0 * math.cos(theta) + 0.6 * math.cos(2.0 * theta)
    yaw = math.atan2(dy, dx)
    # Slight pitch/roll wobble of the platform.
    pitch = math.radians(0.6) * math.sin(2.3 * t_s)
    roll = math.radians(0.4) * math.sin(1.7 * t_s + 0.5)
    c_r, s_r = math.cos(roll), math.sin(roll)
    r_x = np.array([[1.0, 0.0, 0.0], [0.0, c_r, -s_r], [0.0, s_r, c_r]])
    return rotation_z(yaw) @ rotation_y(pitch) @ r_x, np.array([x, y, 0.0])


class Mount:
    def __init__(self, frame, translation, rotation):
        self.frame = frame
        self.t = np.array(translation, dtype=np.float64)
        self.R = rotation

    def world_pose(self, t_s):
        R_wb, t_wb = base_pose(t_s)
        return R_wb @ self.R, R_wb @ self.t + t_wb


CAMERA_PITCH = math.radians(8.0)  # looking slightly down
LIDAR_MOUNT = Mount('lidar', (0.10, 0.0, 0.90), np.eye(3))
RGB_MOUNT = Mount('rgb_camera_optical', (0.25, 0.04, 0.75), rotation_y(CAMERA_PITCH) @ R_BODY_OPTICAL)
THERMAL_MOUNT = Mount('thermal_camera_optical', (0.25, -0.04, 0.75),
                      rotation_y(CAMERA_PITCH) @ R_BODY_OPTICAL)


class PinholeCamera:
    def __init__(self, mount, width, height, hfov_deg, rate_hz):
        self.mount = mount
        self.width, self.height = width, height
        self.f = 0.5 * width / math.tan(math.radians(hfov_deg) / 2.0)
        self.cx, self.cy = 0.5 * width, 0.5 * height
        self.rate_hz = rate_hz
        u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        rays = np.stack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones_like(u)], -1)
        self.rays = rays.reshape(-1, 3)
        self.rays /= np.linalg.norm(self.rays, axis=1, keepdims=True)
        r2 = ((u - self.cx) ** 2 + (v - self.cy) ** 2) / (self.cx ** 2 + self.cy ** 2)
        self.radius_sq = r2.reshape(-1)

    def render(self, t_s):
        R, t = self.mount.world_pose(t_s)
        dist, normal, mat, _ = raycast(t, self.rays @ R.T, lidar=False)
        points = t + (self.rays @ R.T) * dist[:, None]
        return points, normal, mat

    def project(self, points_world, t_s):
        """Pixel coordinates and depth of world points (camera at time t_s)."""
        R, t = self.mount.world_pose(t_s)
        p = (points_world - t) @ R
        with np.errstate(divide='ignore', invalid='ignore'):
            u = self.f * p[:, 0] / p[:, 2] + self.cx
            v = self.f * p[:, 1] / p[:, 2] + self.cy
        inside = (p[:, 2] > 0.05) & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return inside, p

    def sees(self, points_world, t_s, tolerance_m=0.05):
        """Points inside the image and not occluded from the camera."""
        inside, p = self.project(points_world, t_s)
        visible = np.zeros(len(points_world), dtype=bool)
        idx = np.nonzero(inside)[0]
        if len(idx):
            R, t = self.mount.world_pose(t_s)
            offset = points_world[idx] - t
            dist = np.linalg.norm(offset, axis=1)
            hit_dist, _, _, _ = raycast(t, offset / dist[:, None], lidar=False)
            visible[idx] = hit_dist > dist - tolerance_m
        return visible


class Lidar:
    """Rotating multi-beam LiDAR, evenly spaced beams (nvblox `Lidar` model)."""

    def __init__(self, mount, width=512, height=64, vfov_deg=90.0, rate_hz=10.0):
        self.mount = mount
        self.width, self.height = width, height
        self.vfov = math.radians(vfov_deg)
        self.rate_hz = rate_hz
        polar = np.linspace(0.5 * math.pi - 0.5 * self.vfov, 0.5 * math.pi + 0.5 * self.vfov,
                            height)
        # Columns sweep clockwise (seen from above), starting behind the sensor, like Ouster.
        azimuth = math.pi - np.arange(width) * 2.0 * math.pi / width
        az, pol = np.meshgrid(azimuth, polar, indexing='ij')  # column major: (width, height)
        self.dirs = np.stack([np.sin(pol) * np.cos(az), np.sin(pol) * np.sin(az), np.cos(pol)],
                             -1).reshape(-1, 3)
        self.column = np.repeat(np.arange(width), height)
        self.ring = np.tile(np.arange(height), width).astype(np.uint16)
        self.scan_duration_s = 1.0 / rate_hz

    def scan(self, t0_s, rng):
        """Sensor-frame points of the scan starting at t0_s, each at its own capture time."""
        column_dt = self.scan_duration_s / self.width
        t_points = t0_s + self.column * column_dt
        origins = np.empty((len(self.dirs), 3))
        dirs_world = np.empty_like(origins)
        # The pose changes per column (rolling shutter, motion compensation test).
        for c in range(0, self.width, 8):
            R, t = self.mount.world_pose(t0_s + (c + 4) * column_dt)
            sl = slice(c * self.height, (c + 8) * self.height)
            origins[sl] = t
            dirs_world[sl] = self.dirs[sl] @ R.T
        dist, normal, mat, valid = raycast(origins, dirs_world, lidar=True)
        noisy = dist + rng.normal(0.0, 0.008, len(dist)) + 0.002 * dist * rng.normal(
            0.0, 1.0, len(dist))
        valid &= (dist > 0.3) & (dist < 40.0) & (rng.random(len(dist)) > 0.004)
        points_world = origins + dirs_world * dist[:, None]
        cos_inc = np.abs(np.einsum('ij,ij->i', normal, dirs_world))
        return {
            'points_sensor': (self.dirs * noisy[:, None])[valid],
            'points_world': points_world[valid],
            'normals': normal[valid],
            'mat': mat[valid],
            'cos_inc': cos_inc[valid],
            'range': noisy[valid],
            't_rel_ns': ((t_points - t0_s) * 1e9).astype(np.uint32)[valid],
            't_points': t_points[valid],
            'ring': self.ring[valid],
        }


# ===================================== Messages ======================================


def _stamp(t_ns):
    from builtin_interfaces.msg import Time
    return Time(sec=int(t_ns // 1_000_000_000), nanosec=int(t_ns % 1_000_000_000))


def _quaternion(R):
    """Rotation matrix -> quaternion (x, y, z, w)."""
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0
    y = math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0
    z = math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0
    x = math.copysign(x, R[2, 1] - R[1, 2])
    y = math.copysign(y, R[0, 2] - R[2, 0])
    z = math.copysign(z, R[1, 0] - R[0, 1])
    return x, y, z, w


def _transform(parent, child, R, t, t_ns):
    from geometry_msgs.msg import TransformStamped
    msg = TransformStamped()
    msg.header.stamp = _stamp(t_ns)
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = (
        float(v) for v in t)
    q = _quaternion(R)
    (msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z,
     msg.transform.rotation.w) = q
    return msg


def tf_message(t_ns):
    from tf2_msgs.msg import TFMessage
    t_s = (t_ns - START_TIME_NS) * 1e-9
    R, t = base_pose(t_s)
    transforms = [_transform('odom', 'base_link', R, t, t_ns)]
    for mount in (LIDAR_MOUNT, RGB_MOUNT, THERMAL_MOUNT):
        transforms.append(_transform('base_link', mount.frame, mount.R, mount.t, t_ns))
    return TFMessage(transforms=transforms)


def camera_info_message(camera, t_ns):
    from sensor_msgs.msg import CameraInfo
    msg = CameraInfo()
    msg.header.stamp = _stamp(t_ns)
    msg.header.frame_id = camera.mount.frame
    msg.width, msg.height = camera.width, camera.height
    msg.distortion_model = 'plumb_bob'
    msg.d = [0.0] * 5
    msg.k = [camera.f, 0.0, camera.cx, 0.0, camera.f, camera.cy, 0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [camera.f, 0.0, camera.cx, 0.0, 0.0, camera.f, camera.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


def _image(camera, t_ns, encoding, data, bytes_per_pixel):
    from sensor_msgs.msg import Image
    msg = Image()
    msg.header.stamp = _stamp(t_ns)
    msg.header.frame_id = camera.mount.frame
    msg.width, msg.height = camera.width, camera.height
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = camera.width * bytes_per_pixel
    msg.data = data.tobytes()
    return msg


class Generator:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.lidar = Lidar(LIDAR_MOUNT)
        self.rgb_camera = PinholeCamera(RGB_MOUNT, 424, 240, 87.0, 5.0)
        self.thermal_camera = PinholeCamera(THERMAL_MOUNT, 320, 256, 50.0, 9.0)
        # Fixed pattern noise of the microbolometer.
        self.thermal_fpn = self.rng.normal(0.0, 0.08, self.thermal_camera.width *
                                           self.thermal_camera.height)

    def rgb_image(self, t_ns):
        cam = self.rgb_camera
        points, normals, mat = cam.render((t_ns - START_TIME_NS) * 1e-9)
        rgb, _, _, _ = surface_attributes(points, normals, mat)
        rgb *= (1.0 - 0.25 * cam.radius_sq)[:, None]  # vignetting
        rgb += self.rng.normal(0.0, 2.0, rgb.shape)
        data = np.clip(rgb, 0, 255).astype(np.uint8).reshape(cam.height, cam.width, 3)
        return _image(cam, t_ns, 'rgb8', data, 3)

    def thermal_image(self, t_ns):
        cam = self.thermal_camera
        points, normals, mat = cam.render((t_ns - START_TIME_NS) * 1e-9)
        _, _, apparent, _ = surface_attributes(points, normals, mat)
        apparent += 0.4 * cam.radius_sq + self.thermal_fpn  # narcissus / vignetting, FPN
        apparent += self.rng.normal(0.0, 0.04, apparent.shape)  # NETD ~40 mK
        centi_kelvin = np.round((apparent - ABSOLUTE_ZERO_C) * 100.0)
        data = np.clip(centi_kelvin, 1, 65535).astype(np.uint16).reshape(cam.height, cam.width)
        return _image(cam, t_ns, 'mono16', data, 2)

    def pointcloud(self, t0_ns):
        from sensor_msgs.msg import PointCloud2, PointField
        t0_s = (t0_ns - START_TIME_NS) * 1e-9
        s = self.lidar.scan(t0_s, self.rng)
        n = len(s['range'])
        rgb, _, apparent, reflectivity = surface_attributes(s['points_world'], s['normals'],
                                                           s['mat'])

        # Attributes from an upstream camera-LiDAR fusion: only points the cameras see.
        t_mid = t0_s + 0.5 * self.lidar.scan_duration_s
        sees_rgb = self.rgb_camera.sees(s['points_world'], t_mid)
        sees_thermal = self.thermal_camera.sees(s['points_world'], t_mid)
        rgb_u8 = np.clip(rgb + self.rng.normal(0.0, 2.0, rgb.shape), 0, 255).astype(np.uint32)
        packed = (rgb_u8[:, 0] << 16) | (rgb_u8[:, 1] << 8) | rgb_u8[:, 2]
        rgb_field = packed.view(np.float32).copy()
        rgb_field[~sees_rgb] = np.nan
        temperature = ((apparent + self.rng.normal(0.0, 0.05, n)) - ABSOLUTE_ZERO_C) * 100.0
        temperature = np.where(sees_thermal, temperature, 0.0).astype(np.float32)

        intensity = 1200.0 * reflectivity * s['cos_inc'] / (1.0 + 0.04 * s['range'] ** 2)
        cloud = np.zeros(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                   ('intensity', '<f4'), ('t', '<u4'), ('reflectivity', '<u2'),
                                   ('ring', '<u2'), ('rgb', '<f4'), ('temperature', '<f4')])
        cloud['x'], cloud['y'], cloud['z'] = s['points_sensor'].T
        cloud['intensity'] = intensity
        cloud['t'] = s['t_rel_ns']
        cloud['reflectivity'] = np.clip(reflectivity * 255.0, 0, 255)
        cloud['ring'] = s['ring']
        cloud['rgb'] = rgb_field
        cloud['temperature'] = temperature

        types = {'<f4': PointField.FLOAT32, '<u4': PointField.UINT32, '<u2': PointField.UINT16}
        msg = PointCloud2()
        msg.header.stamp = _stamp(t0_ns)
        msg.header.frame_id = LIDAR_MOUNT.frame
        msg.height, msg.width = 1, n
        msg.fields = [PointField(name=name, offset=cloud.dtype.fields[name][1],
                                 datatype=types[cloud.dtype.fields[name][0].str], count=1)
                      for name in cloud.dtype.names]
        msg.is_bigendian = False
        msg.point_step = cloud.dtype.itemsize
        msg.row_step = msg.point_step * n
        msg.is_dense = True
        msg.data = cloud.tobytes()
        return msg

    def events(self, start_ns, duration_s):
        """Time-ordered (receive time [ns], topic, message factory) from start_ns on."""
        events = []
        period_ns = 10_000_000
        for k in range(int(duration_s * 100) + 1):
            t_ns = start_ns + k * period_ns
            events.append((t_ns, 0, '/tf', lambda t=t_ns: tf_message(t)))
        lidar_period_ns = int(1e9 / self.lidar.rate_hz)
        for k in range(int(duration_s * self.lidar.rate_hz) - 1):
            t0 = start_ns + k * lidar_period_ns
            # Published when the scan is complete, stamped with the scan start (like Ouster).
            events.append((t0 + lidar_period_ns, 1, '/lidar/points',
                           lambda t=t0: self.pointcloud(t)))
        for camera, prefix, render in [(self.rgb_camera, '/rgb_camera', self.rgb_image),
                                       (self.thermal_camera, '/thermal_camera',
                                        self.thermal_image)]:
            period = int(1e9 / camera.rate_hz)
            for k in range(1, int(duration_s * camera.rate_hz)):
                t_ns = start_ns + k * period
                events.append((t_ns, 2, prefix + '/image_raw', lambda t=t_ns, r=render: r(t)))
                events.append((t_ns, 2, prefix + '/camera_info',
                               lambda t=t_ns, c=camera: camera_info_message(c, t)))
        events.sort(key=lambda e: (e[0], e[1]))
        return events


TOPIC_TYPES = {
    '/tf': 'tf2_msgs/msg/TFMessage',
    '/lidar/points': 'sensor_msgs/msg/PointCloud2',
    '/rgb_camera/image_raw': 'sensor_msgs/msg/Image',
    '/rgb_camera/camera_info': 'sensor_msgs/msg/CameraInfo',
    '/thermal_camera/image_raw': 'sensor_msgs/msg/Image',
    '/thermal_camera/camera_info': 'sensor_msgs/msg/CameraInfo',
}


def write_bag(path, duration_s, seed):
    import rosbag2_py
    from rclpy.serialization import serialize_message

    writer = rosbag2_py.SequentialWriter()
    storage = rosbag2_py.StorageOptions(uri=path, storage_id='mcap')
    try:
        storage.storage_preset_profile = 'zstd_fast'
    except AttributeError:
        pass
    writer.open(storage, rosbag2_py.ConverterOptions('cdr', 'cdr'))
    for i, (name, msg_type) in enumerate(TOPIC_TYPES.items()):
        try:
            metadata = rosbag2_py.TopicMetadata(id=i, name=name, type=msg_type,
                                                serialization_format='cdr')
        except TypeError:  # older rosbag2_py without topic ids
            metadata = rosbag2_py.TopicMetadata(name=name, type=msg_type,
                                                serialization_format='cdr')
        writer.create_topic(metadata)

    events = Generator(seed).events(START_TIME_NS, duration_s)
    last_print = time.time()
    for i, (t_ns, _, topic, make) in enumerate(events):
        writer.write(topic, serialize_message(make()), t_ns)
        if time.time() - last_print > 2.0:
            print(f'{100.0 * i / len(events):5.1f} % ({(t_ns - START_TIME_NS) * 1e-9:.1f} s)')
            last_print = time.time()
    del writer
    print(f'Wrote {duration_s} s of data to {path}')


def run_live(duration_s, seed, loop):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from rosidl_runtime_py.utilities import get_message

    rclpy.init()
    node = Node('multimodal_test_data')
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    publishers = {name: node.create_publisher(get_message(t), name, qos)
                  for name, t in TOPIC_TYPES.items()}
    clock_pub = node.create_publisher(Clock, '/clock', 10)
    generator = Generator(seed)
    node.get_logger().info(
        f'Publishing synthetic multi-modal data ({duration_s} s loop, sim time on /clock).')
    start_ns = START_TIME_NS
    try:
        while rclpy.ok():
            wall_start = time.monotonic()
            for t_ns, _, topic, make in generator.events(start_ns, duration_s):
                # Keep (at most) real time. If rendering is slower, sim time just runs slower.
                delay = (t_ns - start_ns) * 1e-9 - (time.monotonic() - wall_start)
                if delay > 0:
                    time.sleep(delay)
                clock_pub.publish(Clock(clock=_stamp(t_ns)))
                publishers[topic].publish(make())
                rclpy.spin_once(node, timeout_sec=0.0)
                if not rclpy.ok():
                    break
            if not loop:
                break
            # Continue the (periodic) trajectory instead of jumping back in time.
            start_ns += int(duration_s * 1e9) + 10_000_000
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bag', help='Write a rosbag (mcap) to this directory instead of '
                        'publishing live.')
    parser.add_argument('--duration', type=float, default=LOOP_PERIOD_S,
                        help='Duration in seconds (default: one loop).')
    parser.add_argument('--seed', type=int, default=0, help='Noise seed.')
    parser.add_argument('--no-loop', action='store_true',
                        help='Live mode: stop after one duration instead of looping.')
    # Ignore ROS arguments (e.g. when started from a launch file).
    args, _ = parser.parse_known_args(argv)
    if args.bag:
        write_bag(args.bag, args.duration, args.seed)
    else:
        run_live(args.duration, args.seed, not args.no_loop)


if __name__ == '__main__':
    sys.exit(main())
