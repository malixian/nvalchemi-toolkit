# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
"""Massless, per-system ASE FIRE update implemented in Warp (float64)."""

import warp as wp


@wp.kernel
def ase_fire_step(
    q: wp.array(dtype=wp.vec3d),
    v: wp.array(dtype=wp.vec3d),
    f: wp.array(dtype=wp.vec3d),
    ptr: wp.array(dtype=wp.int32),
    dt: wp.array(dtype=wp.float64),
    alpha: wp.array(dtype=wp.float64),
    count: wp.array(dtype=wp.int32),
    maxstep: wp.float64,
    dtmax: wp.array(dtype=wp.float64),
    nmin: wp.array(dtype=wp.int32),
    finc: wp.array(dtype=wp.float64),
    fdec: wp.array(dtype=wp.float64),
    astart: wp.array(dtype=wp.float64),
    fa: wp.array(dtype=wp.float64),
):
    """Apply a massless ASE FIRE update independently to each system using Warp."""
    s = wp.tid()
    a = ptr[s]
    b = ptr[s + 1]
    vf = wp.float64(0.0)
    vv = wp.float64(0.0)
    ff = wp.float64(0.0)
    for i in range(a, b):
        vf += wp.dot(v[i], f[i])
        vv += wp.dot(v[i], v[i])
        ff += wp.dot(f[i], f[i])
    if count[s] < 0:
        count[s] = 0
    else:
        if vf > wp.float64(0.0):
            ratio = wp.sqrt(vv / ff)
            for i in range(a, b):
                v[i] = (wp.float64(1.0) - alpha[s]) * v[i] + alpha[s] * ratio * f[i]
            if count[s] > nmin[s]:
                dt[s] = wp.min(dt[s] * finc[s], dtmax[s])
                alpha[s] *= fa[s]
            count[s] += 1
        else:
            for i in range(a, b):
                v[i] = wp.vec3d(0.0, 0.0, 0.0)
            alpha[s] = astart[s]
            dt[s] *= fdec[s]
            count[s] = 0
    norm2 = wp.float64(0.0)
    for i in range(a, b):
        v[i] += dt[s] * f[i]
        dr = dt[s] * v[i]
        norm2 += wp.dot(dr, dr)
    length = wp.sqrt(norm2)
    scale = wp.float64(1.0)
    if length > maxstep:
        scale = maxstep / length
    for i in range(a, b):
        q[i] += scale * dt[s] * v[i]
