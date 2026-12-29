#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Numba (@njit) compute engine for com4FlowPy.

`calculationNumba(args)` is a drop-in replacement for `flowCore.calculation()`:
same argument list, same 14-element return tuple. It is selected per run via the
`engine = numba` config flag; `run()` dispatches to it instead of `calculation()`
while keeping tiling, multiprocessing, I/O and merging unchanged.

The entire per-release-pixel BFS is expressed as a single @njit function over
flat numpy arrays (no Cell objects, no Python lists/dicts), which is where the
speedup comes from. The math is a faithful transcription of flowClass.Cell +
flowCore.calculation() for the fluxDistOldVersion=False path:

  * persistence is float (com4FlowPy tiles the DEM as float64 -> no int16 truncation),
  * g = 9.81, forest friction/detrainment guards (not-start, FSI>0, skipForestDist),
  * forestModule: forestFriction / forestDetrainment / forestFrictionLayer,
  * forestInteraction counting,
  * variable alpha / max_z / exponent resolved once per release pixel,
  * default flux distribution: count = (dist >= threshold), sub-threshold mass
    redistributed over >=threshold children, flux-conservation correction, and
    deposition (fluxDep) when count == 0.

With calcGeneration the BFS is computed generation-wise as in
flowCore.calculation(), with the sums of the flux distribution in the order of
np.sum, so that flux is reproduced in double precision. This allows to compute one
thalweg per release area (thalwegReleaseArea and thalwegSaveRam) with flowPath.Path.

For the relIdPolygon / relIdCount outputs the kernel reports the processed cells of
every release pixel; they are collected into the same per-cell release id dictionary
(startCellIdDict) as in flowCore.calculation().

Paths NOT handled here fall back to the Python engine (see
flowCore.getNumbaUnsupportedSettings()): infra / back-calculation, previewMode
and the other thalweg settings.
"""
import logging
import math
from types import SimpleNamespace

import numpy as np
from numba import njit

from avaframe.com4FlowPy.flowCore import get_start_idx, removeInvalidStartCells
from avaframe.com4FlowPy.flowPath import Path

log = logging.getLogger(__name__)

_SQRT2 = math.sqrt(2.0)
_HALF_PI = math.pi / 2.0
_DEG_PER_RAD = 180.0 / math.pi
_G = 9.81

# 9-neighbour layout, row-major:  [0]=TL [1]=T [2]=TR / [3]=L [4]=C [5]=R / [6]=BL [7]=B [8]=BR
_DS = np.array([_SQRT2, 1.0, _SQRT2, 1.0, 0.0, 1.0, _SQRT2, 1.0, _SQRT2])          # z_alpha (center 0)
_DS_TANBETA = np.array([_SQRT2, 1.0, _SQRT2, 1.0, 1.0, 1.0, _SQRT2, 1.0, _SQRT2])  # distance (center 1)

# forestModule codes
_FM_NONE = 0
_FM_FRICTION = 1
_FM_DETRAINMENT = 2
_FM_FRICTIONLAYER = 3

# initial size of the per-BFS queue workspace (grown on overflow, see calculationNumba)
_INITIAL_QUEUE_SIZE = 1 << 17  # 131072


@njit(cache=True, inline="always")
def _sumNeighbours(values, n, numpyOrder):
    """Sum the first n (<= 9) values.

    With numpyOrder the summation order of np.sum is used (pairwise for n >= 8), which
    reproduces the sums of flowClass.Cell in double precision; else left to right.
    """
    if numpyOrder and n >= 8:
        res = ((values[0] + values[1]) + (values[2] + values[3])) + (
            (values[4] + values[5]) + (values[6] + values[7]))
        for i in range(8, n):
            res += values[i]
        return res
    res = 0.0
    for i in range(n):
        res += values[i]
    return res


@njit(cache=True)
def _bfs_single(dem, forest, H, W, nodata, row_start, col_start,
                cellsize, alpha, exp, flux_threshold, max_z_delta,
                ds_cellsize, distance,
                # forest scalars
                forestBool, forestModuleCode, forestInteraction,
                maxAddedFriction, minAddedFriction, noFrictionEffectZDelta,
                maxDetrainment, minDetrainment, noDetrainmentEffectZDelta,
                forestDetrainmentBool, frictionLayerRelative, skipForestDist,
                fluxDistOldVersion,
                # output arrays
                zDeltaArray, fluxArray, countArray, zDeltaSumArray, zDeltaPathArray,
                routFluxSumArray, depFluxSumArray,
                fpMaxArray, fpMinArray, slArray,
                travelMaxArray, travelMinArray, forestIntArray,
                # workspace
                pending_qidx, visited,
                q_r, q_c, q_zdelta, q_flux, q_is_start, q_first_parent_start,
                q_mindist, q_mindist3d, q_fic, q_isforest,
                q_n_parents, q_pdir, q_ppos, q_pmd, q_pmd3d,
                modified_r, modified_c,
                # generation-wise computation (dummies when calcGeneration is False)
                calcGeneration, enqCount, q_gen, q_gamma,
                # number of distinct processed cells (output, 1 entry)
                nVisitedOut):
    """Run the BFS for one release pixel, accumulating into the output arrays.

    With calcGeneration the BFS reproduces the generation-wise loop of
    flowCore.calculation(): a child is only merged into a queue entry of the next
    generation, the cell count follows the enqueue-count rule, and the queue arrays
    q_r, q_c, q_gen, q_flux, q_zdelta, q_gamma, q_mindist hold, for the entries
    [0, return value), the values of every processed cell in processing order.

    After the BFS, modified_r and modified_c hold, for the entries [0, nVisitedOut[0]),
    every distinct processed cell in the order of its first processing (used for
    the relIdPolygon / relIdCount outputs).
    """
    if row_start < 1 or row_start >= H - 1 or col_start < 1 or col_start >= W - 1:
        return 0
    for di in range(-1, 2):
        for dj in range(-1, 2):
            if dem[row_start + di, col_start + dj] == nodata:
                return 0

    tan_alpha_base = math.tan(math.radians(alpha))
    altitude_start = dem[row_start, col_start]

    q_head = 0
    q_tail = 0
    n_modified = 0

    start_isforest = 1 if (forestInteraction and forest[row_start, col_start] > 0) else 0

    q_r[0] = row_start
    q_c[0] = col_start
    q_zdelta[0] = 0.0
    q_flux[0] = 1.0
    q_is_start[0] = True
    q_first_parent_start[0] = False
    q_mindist[0] = 0.0
    q_mindist3d[0] = 0.0
    q_fic[0] = start_isforest
    q_isforest[0] = start_isforest
    q_n_parents[0] = 0
    if calcGeneration:
        pending_qidx[row_start, col_start] = 0
    # else: as in flowCore.calculation(), the startcell is not in the index of the path
    # cells (cellIndex), a child at the startcell position is a new cell of the path
    modified_r[0] = row_start
    modified_c[0] = col_start
    n_modified = 1
    q_tail = 1
    if calcGeneration:
        q_gen[0] = 0
        enqCount[row_start, col_start] = 1

    while q_head < q_tail:
        r = q_r[q_head]
        c = q_c[q_head]
        q_pos = q_head
        q_head += 1
        gen = 0
        if calcGeneration:
            gen = q_gen[q_pos]
            # the cell may already be queued again for the next generation
            if pending_qidx[r, c] == q_pos:
                pending_qidx[r, c] = -1
            # cell count as in the generation loop of flowCore.calculation()
            nEnq = enqCount[r, c]
            if nEnq == 1:
                countArray[r, c] += 1
            elif nEnq > 1 and countArray[r, c] <= 0:
                countArray[r, c] += 1
            visited[r, c] = 1
        else:
            # the cell stays in the index (pending_qidx) after it is processed: as in
            # flowCore.calculation() (cellIndex is never cleared), flux sent to it later is
            # merged into it and not routed further, and a raised zDelta is read by its
            # children that are not yet processed (parent zDelta is read via q_ppos)

            # first-visit count (once per distinct cell reached in this BFS)
            if visited[r, c] == 0:
                countArray[r, c] += 1
                visited[r, c] = 1

        z_delta = q_zdelta[q_pos]
        flux = q_flux[q_pos]
        is_start = q_is_start[q_pos]
        first_parent_is_start = q_first_parent_start[q_pos]
        n_parents = q_n_parents[q_pos]
        fic = q_fic[q_pos]
        isForest = q_isforest[q_pos]

        # --- 3x3 neighbourhood ---
        dem_ng = np.empty(9, dtype=np.float64)
        idx = 0
        for di in range(-1, 2):
            for dj in range(-1, 2):
                dem_ng[idx] = dem[r + di, c + dj]
                idx += 1
        altitude = dem_ng[4]
        FSI = forest[r, c] if forestBool else 0.0

        # --- calcDistMin: projected (min_distance) and 3D (minDistXYZ) ---
        min_distance = 0.0
        minDistXYZ = 0.0
        if not is_start:
            best = 1.0e30
            best3d = 1.0e30
            for p in range(n_parents):
                pdir = q_pdir[q_pos, p]
                dxp = (pdir % 3) - 1
                dyp = (pdir // 3) - 1
                dd = math.sqrt((dxp * cellsize) ** 2 + (dyp * cellsize) ** 2) + q_pmd[q_pos, p]
                if dd < best:
                    best = dd
                if forestBool:
                    palt = dem[r + dyp, c + dxp]
                    dz = abs(palt - altitude)
                    _dy = abs(dyp) * cellsize
                    _dx = abs(dxp) * cellsize
                    # now fixed to use dx^2+dy^2+dz2 analog to fix in flowClass.py #1342
                    dd3 = math.sqrt(_dx * _dx + _dy * _dy + dz * dz) + q_pmd3d[q_pos, p]
                    if dd3 < best3d:
                        best3d = dd3
            min_distance = best
            if forestBool:
                minDistXYZ = best3d

        # --- calc_z_delta (with forest friction) ---
        applyFor = forestBool and (not is_start) and (skipForestDist < minDistXYZ)
        if applyFor and (forestModuleCode == _FM_FRICTION or forestModuleCode == _FM_DETRAINMENT) and FSI > 0.0:
            if z_delta < noFrictionEffectZDelta:
                rest = maxAddedFriction * FSI
                slope = (rest - minAddedFriction) / (0.0 - noFrictionEffectZDelta)
                friction = max(minAddedFriction, slope * z_delta + rest)
                alpha_calc = alpha + max(0.0, friction)
            else:
                alpha_calc = alpha + minAddedFriction
            tan_alpha = math.tan(math.radians(alpha_calc))
        elif applyFor and forestModuleCode == _FM_FRICTIONLAYER:
            alpha_for = (alpha + FSI) if frictionLayerRelative else FSI
            if alpha_for < alpha:
                alpha_for = alpha
            tan_alpha = math.tan(math.radians(alpha_for))
        else:
            tan_alpha = tan_alpha_base

        z_delta_neighbour = np.empty(9, dtype=np.float64)
        for i in range(9):
            val = z_delta + (altitude - dem_ng[i]) - ds_cellsize[i] * tan_alpha
            if val < 0.0:
                val = 0.0
            elif val > max_z_delta:
                val = max_z_delta
            z_delta_neighbour[i] = val

        # --- calc_persistence (float, no truncation) ---
        persistence = np.zeros(9, dtype=np.float64)
        no_flow = np.ones(9, dtype=np.float64)
        if is_start or first_parent_is_start:
            for i in range(9):
                persistence[i] = 1.0
        else:
            for p in range(n_parents):
                pdir = q_pdir[q_pos, p]
                mw = q_zdelta[q_ppos[q_pos, p]]  # current zDelta of the parent
                no_flow[pdir] = 0.0
                dx = (pdir % 3) - 1
                dy = (pdir // 3) - 1
                if dx == -1:
                    if dy == -1:
                        persistence[8] += mw
                        persistence[7] += 0.707 * mw
                        persistence[5] += 0.707 * mw
                    if dy == 0:
                        persistence[5] += mw
                        persistence[8] += 0.707 * mw
                        persistence[2] += 0.707 * mw
                    if dy == 1:
                        persistence[2] += mw
                        persistence[1] += 0.707 * mw
                        persistence[5] += 0.707 * mw
                if dx == 0:
                    if dy == -1:
                        persistence[7] += mw
                        persistence[6] += 0.707 * mw
                        persistence[8] += 0.707 * mw
                    if dy == 1:
                        persistence[1] += mw
                        persistence[0] += 0.707 * mw
                        persistence[2] += 0.707 * mw
                if dx == 1:
                    if dy == -1:
                        persistence[6] += mw
                        persistence[3] += 0.707 * mw
                        persistence[7] += 0.707 * mw
                    if dy == 0:
                        persistence[3] += mw
                        persistence[0] += 0.707 * mw
                        persistence[6] += 0.707 * mw
                    if dy == 1:
                        persistence[0] += mw
                        persistence[1] += 0.707 * mw
                        persistence[3] += 0.707 * mw
        for i in range(9):
            persistence[i] *= no_flow[i]

        # --- calc_tanbeta / r_t ---
        r_t = np.zeros(9, dtype=np.float64)
        tan_beta = np.zeros(9, dtype=np.float64)
        for i in range(9):
            if i == 4 or z_delta_neighbour[i] <= 0.0 or persistence[i] <= 0.0:
                tan_beta[i] = 0.0
            else:
                beta = math.atan((altitude - dem_ng[i]) / distance[i]) + _HALF_PI
                tan_beta[i] = math.tan(beta / 2.0)
        # sums in the order of np.sum for the generation-wise computation (the thalweg
        # uses flux in double precision), left to right otherwise
        sumBuffer = np.zeros(9, dtype=np.float64)
        for i in range(9):
            if tan_beta[i] > 0.0:
                sumBuffer[i] = tan_beta[i] ** exp
        tb_sum = _sumNeighbours(sumBuffer, 9, calcGeneration)
        if tb_sum > 0.0:
            for i in range(9):
                if tan_beta[i] > 0.0:
                    r_t[i] = sumBuffer[i] / tb_sum

        # --- fp / sl travel angle (non-start) ---
        max_gamma = 0.0
        sl_gamma = 0.0
        fluxDep = 0.0
        if not is_start:
            dh = altitude_start - altitude
            if min_distance > 0.0:
                max_gamma = math.atan(dh / min_distance) * _DEG_PER_RAD
            sl_dx = abs(col_start - c)
            sl_dy = abs(row_start - r)
            sl_ds = math.sqrt(sl_dx * sl_dx + sl_dy * sl_dy) * cellsize
            if sl_ds > 0.0:
                sl_gamma = math.atan(dh / sl_ds) * _DEG_PER_RAD
            # forest detrainment reduces flux
            if forestBool and forestDetrainmentBool:
                rest_d = maxDetrainment * FSI
                slope_d = (rest_d - minDetrainment) / (0.0 - noDetrainmentEffectZDelta)
                detr = max(minDetrainment, slope_d * z_delta + rest_d)
                flux = max(0.0003, flux - detr)

        # --- calc_distribution (fluxDistOldVersion=False default) ---
        dist = np.zeros(9, dtype=np.float64)
        rt_sum = 0.0
        for i in range(9):
            rt_sum += r_t[i]
        if rt_sum > 0.0:
            for i in range(9):
                sumBuffer[i] = persistence[i] * r_t[i]
            pr_sum = _sumNeighbours(sumBuffer, 9, calcGeneration)
            if pr_sum > 0.0:
                for i in range(9):
                    dist[i] = persistence[i] * r_t[i] / pr_sum * flux

        if fluxDistOldVersion:
            count = 0
            for i in range(9):
                if 0.0 < dist[i] < flux_threshold:
                    count += 1
        else:
            count = 0
            for i in range(9):
                if dist[i] >= flux_threshold:
                    count += 1
        nBelow = 0
        for i in range(9):
            if dist[i] < flux_threshold:
                sumBuffer[nBelow] = dist[i]
                nBelow += 1
        mass_below = _sumNeighbours(sumBuffer, nBelow, calcGeneration)
        if mass_below > 0.0 and count > 0:
            add = mass_below / count
            for i in range(9):
                if dist[i] >= flux_threshold:
                    dist[i] += add
                elif dist[i] < flux_threshold:
                    dist[i] = 0.0
        dist_sum = _sumNeighbours(dist, 9, calcGeneration)
        if dist_sum != flux and count > 0:
            corr = (flux - dist_sum) / count
            for i in range(9):
                if dist[i] >= flux_threshold:
                    dist[i] += corr
        if count == 0:
            fluxDep = flux

        # --- collect children (dist >= threshold), sort ascending (z_delta,flux,row,col) ---
        ch_r = np.empty(9, dtype=np.int64)
        ch_c = np.empty(9, dtype=np.int64)
        ch_flux = np.empty(9, dtype=np.float64)
        ch_zd = np.empty(9, dtype=np.float64)
        nch = 0
        for i in range(9):
            if dist[i] >= flux_threshold:
                ch_r[nch] = r - 1 + i // 3
                ch_c[nch] = c - 1 + i % 3
                ch_flux[nch] = dist[i]
                ch_zd[nch] = z_delta_neighbour[i]
                nch += 1
        for i in range(nch - 1):
            m = i
            for j in range(i + 1, nch):
                sw = False
                if ch_zd[j] < ch_zd[m]:
                    sw = True
                elif ch_zd[j] == ch_zd[m]:
                    if ch_flux[j] < ch_flux[m]:
                        sw = True
                    elif ch_flux[j] == ch_flux[m]:
                        if ch_r[j] < ch_r[m]:
                            sw = True
                        elif ch_r[j] == ch_r[m] and ch_c[j] < ch_c[m]:
                            sw = True
                if sw:
                    m = j
            if m != i:
                ch_zd[i], ch_zd[m] = ch_zd[m], ch_zd[i]
                ch_flux[i], ch_flux[m] = ch_flux[m], ch_flux[i]
                ch_r[i], ch_r[m] = ch_r[m], ch_r[i]
                ch_c[i], ch_c[m] = ch_c[m], ch_c[i]

        # --- dedup vs pending / append new children ---
        for k in range(nch):
            cr = ch_r[k]
            cc = ch_c[k]
            pq = pending_qidx[cr, cc]
            dxp = c - cc
            dyp = r - cr
            pdir_idx = (dyp + 1) * 3 + (dxp + 1)
            # generation-wise: only merge into an entry of the next generation
            if pq >= 0 and ((not calcGeneration) or q_gen[pq] == gen + 1):
                q_flux[pq] += ch_flux[k]
                if ch_zd[k] > q_zdelta[pq]:
                    q_zdelta[pq] = ch_zd[k]
                np_i = q_n_parents[pq]
                if np_i < q_pdir.shape[1]:
                    q_pdir[pq, np_i] = pdir_idx
                    q_ppos[pq, np_i] = q_pos
                    q_pmd[pq, np_i] = min_distance
                    q_pmd3d[pq, np_i] = minDistXYZ
                    q_n_parents[pq] = np_i + 1
                if forestInteraction:
                    child_isforest = q_isforest[pq]
                    if fic < (q_fic[pq] - child_isforest):
                        q_fic[pq] = fic + child_isforest
            else:
                if cr < 1 or cr >= H - 1 or cc < 1 or cc >= W - 1:
                    continue
                nd = False
                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        if dem[cr + di, cc + dj] == nodata:
                            nd = True
                if nd:
                    continue
                if q_tail >= q_r.shape[0]:
                    return -1  # queue overflow -> caller grows the workspace and retries
                new_pos = q_tail
                q_r[new_pos] = cr
                q_c[new_pos] = cc
                q_zdelta[new_pos] = ch_zd[k]
                q_flux[new_pos] = ch_flux[k]
                q_is_start[new_pos] = False
                q_first_parent_start[new_pos] = is_start
                q_mindist[new_pos] = 0.0
                q_mindist3d[new_pos] = 0.0
                cif = 1 if (forestInteraction and forest[cr, cc] > 0) else 0
                q_isforest[new_pos] = cif
                q_fic[new_pos] = cif + fic
                q_n_parents[new_pos] = 1
                q_pdir[new_pos, 0] = pdir_idx
                q_ppos[new_pos, 0] = q_pos
                q_pmd[new_pos, 0] = min_distance
                q_pmd3d[new_pos, 0] = minDistXYZ
                pending_qidx[cr, cc] = new_pos
                modified_r[n_modified] = cr
                modified_c[n_modified] = cc
                n_modified += 1
                q_tail += 1
                if calcGeneration:
                    q_gen[new_pos] = gen + 1
                    enqCount[cr, cc] += 1

        # --- accumulate outputs for the processed cell ---
        if z_delta > zDeltaArray[r, c]:
            zDeltaArray[r, c] = z_delta
        if flux > fluxArray[r, c]:
            fluxArray[r, c] = flux
        routFluxSumArray[r, c] += flux
        depFluxSumArray[r, c] += fluxDep
        if z_delta > zDeltaPathArray[r, c]:
            zDeltaPathArray[r, c] = z_delta
        if max_gamma > fpMaxArray[r, c]:
            fpMaxArray[r, c] = max_gamma
        if fpMinArray[r, c] >= 0.0 and max_gamma >= 0.0:
            if max_gamma < fpMinArray[r, c]:
                fpMinArray[r, c] = max_gamma
        else:
            if max_gamma > fpMinArray[r, c]:
                fpMinArray[r, c] = max_gamma
        if sl_gamma > slArray[r, c]:
            slArray[r, c] = sl_gamma
        if min_distance > travelMaxArray[r, c]:
            travelMaxArray[r, c] = min_distance
        if travelMinArray[r, c] >= 0.0 and min_distance >= 0.0:
            if min_distance < travelMinArray[r, c]:
                travelMinArray[r, c] = min_distance
        else:
            if min_distance > travelMinArray[r, c]:
                travelMinArray[r, c] = min_distance
        if forestInteraction:
            if forestIntArray[r, c] >= 0.0 and fic >= 0.0:
                if fic < forestIntArray[r, c]:
                    forestIntArray[r, c] = fic
            else:
                if fic > forestIntArray[r, c]:
                    forestIntArray[r, c] = fic

        if calcGeneration:
            # values of the processed cell, read by the caller (thalweg)
            q_flux[q_pos] = flux
            q_gamma[q_pos] = max_gamma
            q_mindist[q_pos] = min_distance

    # finalize once per distinct cell: fold this path's max zDelta into zDeltaSum,
    # then reset per-BFS workspace (zDeltaPath, visited, pending) via the modified list.
    # The modified list follows the (FIFO) queue, so the first entry of a cell is its
    # first processing; the distinct cells are compacted in place to the front of the
    # list (write index nVisited <= read index i)
    nVisited = 0
    for i in range(n_modified):
        rr = modified_r[i]
        cc = modified_c[i]
        if visited[rr, cc] == 1:
            zDeltaSumArray[rr, cc] += zDeltaPathArray[rr, cc]
            zDeltaPathArray[rr, cc] = 0.0
            visited[rr, cc] = 0
            modified_r[nVisited] = rr
            modified_c[nVisited] = cc
            nVisited += 1
        pending_qidx[rr, cc] = -1
        if calcGeneration:
            enqCount[rr, cc] = 0
    nVisitedOut[0] = nVisited

    return q_tail


def _forest_scalars(forestBool, forestParams):
    """Translate the forestParams dict into scalars/flags for the njit kernel."""
    if not forestBool or forestParams is None:
        return (_FM_NONE, False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False, 0.0)

    module = forestParams["forestModule"]
    if module == "forestFriction":
        code = _FM_FRICTION
    elif module == "forestDetrainment":
        code = _FM_DETRAINMENT
    elif module == "forestFrictionLayer":
        code = _FM_FRICTIONLAYER
    else:
        code = _FM_NONE

    forestInteraction = bool(forestParams.get("forestInteraction", False))
    maxFr = float(forestParams.get("maxAddedFriction", 0.0))
    minFr = float(forestParams.get("minAddedFriction", 0.0))
    vThFr = float(forestParams.get("velThForFriction", 0.0))
    maxDe = float(forestParams.get("maxDetrainment", 0.0))
    minDe = float(forestParams.get("minDetrainment", 0.0))
    vThDe = float(forestParams.get("velThForDetrain", 0.0))
    skipForestDist = float(forestParams.get("skipForestDist", 0.0))
    fFrLayerType = forestParams.get("fFrLayerType", "absolute")

    noFrZ = (vThFr * vThFr) / (_SQRT2 * _G) if vThFr != 0.0 else 0.0
    noDeZ = (vThDe * vThDe) / (_SQRT2 * _G) if vThDe != 0.0 else 0.0

    # matches flowClass: detrainment only for the forestDetrainment module with non-zero params
    if module in ("forestFriction", "forestFrictionLayer"):
        detrainBool = False
    elif maxDe == 0.0 and minDe == 0.0 and vThDe == 0.0:
        detrainBool = False
    else:
        detrainBool = True

    layerRel = (fFrLayerType == "relative")
    return (code, forestInteraction, maxFr, minFr, noFrZ, maxDe, minDe, noDeZ,
            detrainBool, layerRel, skipForestDist)


_THALWEG_KEYS = ("row", "col", "flux", "zdelta", "gamma", "travelLengthMax")

# progress of the thalweg computation of the whole simulation: (shared counter of the
# computed thalwegs, total number of thalwegs); set in the pool workers by
# initThalwegProgress (see flowCore.run), None otherwise
_thalwegProgress = None


def initThalwegProgress(counter, nTotal):
    """Pool initializer: share the counter of the computed thalwegs of the simulation with
    the worker processes.

    Parameters
    -----------
    counter: multiprocessing.Value
        number of computed thalwegs of the simulation (shared between the processes)
    nTotal: int
        total number of thalwegs (release ids) of the simulation
    """
    global _thalwegProgress
    _thalwegProgress = (counter, nTotal)


def _logThalwegProgress(nComputedChunk, nTotalChunk):
    """Log the number of computed thalwegs: of the whole simulation if the shared counter is
    set (initThalwegProgress), else of the chunk."""
    if _thalwegProgress is None:
        nComputed, nTotal = nComputedChunk, nTotalChunk
    else:
        counter, nTotal = _thalwegProgress
        with counter.get_lock():
            counter.value += 1
            nComputed = counter.value
    log.info(f"computed thalweg: {nComputed}/{nTotal}")


def _newThalwegAccumulator():
    """Return an empty accumulator for the thalweg values of one release area."""
    accumulator = {key: [] for key in _THALWEG_KEYS}
    accumulator["gen"] = []
    return accumulator


def _appendStartCellToAccumulator(accumulator, nCells, qGen, qValues):
    """Add the processed cells of one startcell to the accumulator of its release area.

    As in flowCore.calculation() with thalwegSaveRam, a generation is only kept if it
    has children, i.e. the last generation of every startcell is dropped.

    Parameters
    -----------
    accumulator: dict
        accumulator of the release area (see _newThalwegAccumulator)
    nCells: int
        number of processed cells of the startcell (return value of _bfs_single)
    qGen: numpy array
        generation of every queue entry
    qValues: dict
        queue arrays of the kernel, one per key in _THALWEG_KEYS
    """
    lastGeneration = qGen[nCells - 1]
    nKeep = int(np.searchsorted(qGen[:nCells], lastGeneration, side="left"))
    if nKeep == 0:
        return
    accumulator["gen"].append(qGen[:nKeep].copy())
    for key in _THALWEG_KEYS:
        accumulator[key].append(qValues[key][:nKeep].copy())


def _accumulatorToGenerationLists(accumulator):
    """Convert the accumulator of a release area to the listsRelId format of flowPath.Path.

    Returns
    -----------
    listsRelId: dict
        for every key in _THALWEG_KEYS a list with one array per generation; within a
        generation the cells are ordered by startcell and then by processing order,
        as the merged generation lists of flowCore.calculation()
    """
    if len(accumulator["gen"]) == 0:
        return {key: [] for key in _THALWEG_KEYS}
    gen = np.concatenate(accumulator["gen"])
    order = np.argsort(gen, kind="stable")
    nGenerations = int(gen.max()) + 1
    bounds = np.searchsorted(gen[order], np.arange(1, nGenerations))
    listsRelId = {}
    for key in _THALWEG_KEYS:
        values = np.concatenate(accumulator[key])[order]
        listsRelId[key] = np.split(values, bounds)
    return listsRelId


def _saveThalwegRelId(accumulator, dem, rowStart, colStart, rasterAttributes, countArray,
                      relId, pathParameters, thalwegParameters):
    """Compute and save the thalweg of one release area with flowPath.Path.

    Parameters
    -----------
    accumulator: dict
        accumulated thalweg values of the release area
    dem: numpy array
        digital elevation model
    rowStart, colStart: int
        indices of the last startcell of the release area
    rasterAttributes: dict
        information about the input rasters
    countArray: numpy array
        cell counts of the chunk
    relId: float
        id of the release area
    pathParameters: SimpleNamespace
        alpha, exp and max_z_delta of the last startcell of the release area
    thalwegParameters: dict
        thalweg settings (from .ini file)
    """
    listsRelId = _accumulatorToGenerationLists(accumulator)
    path = Path(dem, rowStart, colStart, None, rasterAttributes, countArray, relId,
                listsRelId, pathParameters)
    path.calcAndSaveThalwegData(thalwegParameters)


def _startcellRelIdCodes(relIdArray, rowList, colList):
    """Return the sorted unique release ids of the startcells and, for every startcell,
    the index of its release id in this array (code).

    Parameters
    -----------
    relIdArray: numpy array
        release ids
    rowList, colList: list
        indices of the startcells

    Returns
    -----------
    relIdValues: numpy array
        sorted unique release ids (dtype of relIdArray)
    relIdCodes: numpy array
        index into relIdValues for every startcell
    """
    if len(rowList) == 0:
        return np.empty(0, dtype=relIdArray.dtype), np.empty(0, dtype=np.int64)
    startcellIds = relIdArray[np.asarray(rowList, dtype=np.int64), np.asarray(colList, dtype=np.int64)]
    relIdValues, relIdCodes = np.unique(startcellIds, return_inverse=True)
    return relIdValues, relIdCodes.reshape(-1)


def _newRelIdAccumulator(nCells):
    """Return an empty accumulator for the release ids of the processed cells of a chunk.

    mark holds, for every cell (flattened index), the code of the release id that was last
    added for this cell, so that a (cell, release id) pair is not added again by the
    following startcells of the same release area.
    """
    return {"mark": np.full(nCells, -1, dtype=np.int64), "cells": [], "codes": []}


def _appendVisitedCellsToRelIdAccumulator(accumulator, visitedRows, visitedCols, nCols, relIdCode):
    """Add the processed cells of one startcell (in the order of their first processing)
    with the release id code of the startcell to the accumulator."""
    cells = visitedRows * nCols + visitedCols
    mark = accumulator["mark"]
    cells = cells[mark[cells] != relIdCode]
    mark[cells] = relIdCode
    accumulator["cells"].append(cells)
    accumulator["codes"].append(np.full(cells.size, relIdCode, dtype=np.int64))


def _relIdAccumulatorToDict(accumulator, relIdValues, nCols):
    """Convert the accumulator to the startCellIdDict of flowCore.calculation().

    Returns
    -----------
    startCellIdDict: dict
        key: (row, col) of every processed cell, value: sorted unique release ids of the
        startcells whose path reaches this cell (dtype of the release id raster); the keys
        are in the order of the first processing of the cells, as in flowCore.calculation()
    """
    startCellIdDict = {}
    if len(accumulator["cells"]) == 0:
        return startCellIdDict
    cells = np.concatenate(accumulator["cells"])
    codes = np.concatenate(accumulator["codes"])
    if cells.size == 0:
        return startCellIdDict

    # the first occurrence of a cell is its first processing in the chunk
    uniqueCells, firstOccurrence = np.unique(cells, return_index=True)

    # sorted unique release id codes per cell (sorted codes = sorted release ids)
    order = np.lexsort((codes, cells))
    cells = cells[order]
    codes = codes[order]
    keep = np.ones(cells.size, dtype=bool)
    keep[1:] = (cells[1:] != cells[:-1]) | (codes[1:] != codes[:-1])
    cells = cells[keep]
    codes = codes[keep]
    bounds = np.flatnonzero(cells[1:] != cells[:-1]) + 1
    idsPerCell = np.split(relIdValues[codes], bounds)  # same order as uniqueCells

    for cellIdx in np.argsort(firstOccurrence, kind="stable"):
        row, col = divmod(int(uniqueCells[cellIdx]), nCols)
        startCellIdDict[(row, col)] = idsPerCell[cellIdx]
    return startCellIdDict


def calculationNumba(args):
    """Numba drop-in for flowCore.calculation(): same args, same 14-element return.

    Processes one release-chunk (one Pool task). The per-release-pixel BFS runs in
    the compiled kernel in double precision (reproducing the Python engine);
    variable alpha / max_z / exponent are resolved per release pixel (constant
    along each path), matching flowCore.calculation(). Output rasters are float32.

    With calcGeneration the kernel computes generation-wise. Thalwegs are supported
    for one thalweg per release area with thalwegSaveRam (flowPath.Path is used as in
    the Python engine); other thalweg settings raise a ValueError.

    With relIdPolygon or relIdCount in the outputs (and relIdBool), the release ids of
    the startcells reaching each cell are returned as startCellIdDict (res[12]), as in
    flowCore.calculation().

    Every saved thalweg is logged as "computed thalweg: n/total", counted over the whole
    simulation if the pool workers share a counter (initThalwegProgress), else per chunk.
    """
    dem_in = args[0]
    release = args[2]
    alpha0 = float(args[3])
    exp0 = float(args[4])
    flux_threshold = float(args[5])
    max_z0 = float(args[6])
    # argument layout identical to flowCore.calculation()
    rasterAttributes = args[7]
    nodata = float(rasterAttributes["nodata"])
    cellsize = float(rasterAttributes["cellsize"])
    forestBool = args[9]
    varParams = args[10]
    fluxDistOldVersionBool = bool(args[11])

    varUmaxBool = varParams["varUmaxBool"]
    varUmaxArray = varParams["varUmaxArray"]
    varAlphaBool = varParams["varAlphaBool"]
    varAlphaArray = varParams["varAlphaArray"]
    varExponentBool = varParams["varExponentBool"]
    varExponentArray = varParams["varExponentArray"]

    forestArray = args[13] if forestBool else None
    forestParams = args[14] if forestBool else None
    outputs = args[15]
    relIdArray = args[16]["relIdArray"]
    relIdBool = bool(args[16]["relIdBool"])
    calcGeneration = bool(args[17])
    calcThalweg = bool(args[18])
    thalwegParameters = args[19]

    # release ids of the startcells reaching each cell (relIdPolygon / relIdCount outputs)
    saveRelIdDict = relIdBool and ("relIdPolygon" in outputs or "relIdCount" in outputs)
    if saveRelIdDict and relIdArray is None:
        message = "A release id raster is required for the relIdPolygon / relIdCount outputs"
        log.error(message)
        raise ValueError(message)

    # as in flowCore.calculation(), thalwegs are only computed generation-wise
    saveThalweg = calcThalweg and calcGeneration
    if saveThalweg:
        if not (thalwegParameters["calcRelID"] and thalwegParameters["thalwegSaveRam"]):
            message = ("The numba engine only computes thalwegs with thalwegReleaseArea = True "
                       "and thalwegSaveRam = True")
            log.error(message)
            raise ValueError(message)
        if relIdArray is None:
            message = "A release id raster is required to compute thalwegs per release area"
            log.error(message)
            raise ValueError(message)
    (fmCode, forestInteraction, maxFr, minFr, noFrZ, maxDe, minDe, noDeZ,
     detrainBool, layerRel, skipForestDist) = _forest_scalars(forestBool, forestParams)

    dem = np.ascontiguousarray(dem_in, dtype=np.float64)
    if forestArray is not None:
        forest = np.ascontiguousarray(forestArray, dtype=np.float64)
    else:
        forest = np.zeros_like(dem)
    H, W = dem.shape

    # release start pixels, in the same order as flowCore.calculation()
    rel = release.copy()
    rel[rel < 0] = 0
    rel[rel == nodata] = 0
    rel[rel > 0] = 1
    row_list, col_list = get_start_idx(dem, rel, relIdArray, calcThalweg)
    # start cells at the DEM edge or next to nodata are removed here (and not skipped inside the loop),
    # so that the thalweg of a release area is saved correctly (see flowCore.removeInvalidStartCells)
    row_list, col_list = removeInvalidStartCells(dem, row_list, col_list, nodata)
    if saveRelIdDict:
        relIdValues, relIdCodes = _startcellRelIdCodes(relIdArray, row_list, col_list)
    if saveThalweg:
        # number of thalwegs of this chunk: one per release id of the (valid) startcells
        nThalwegs = _startcellRelIdCodes(relIdArray, row_list, col_list)[0].size

    ds_cellsize = (_DS * cellsize).astype(np.float64)
    distance = (_DS_TANBETA * cellsize).astype(np.float64)

    # The per-BFS queue workspace starts modest and only grows if a single release
    # pixel's flow genuinely needs more room; on overflow the whole chunk is re-run
    # with a 4x-larger queue (grow-and-retry). This keeps memory small for typical
    # runs while guaranteeing a path is never silently truncated. (Peak queue depth
    # observed on a 5 m long-runout tile was ~4k, well under the 131072 start.)
    # Maximum number of parents of a queue entry before it is processed: one per
    # neighbour, plus (without calcGeneration) the second entry at the startcell position
    MAXP = 9
    MAXQ = _INITIAL_QUEUE_SIZE
    # thalwegs already counted in the progress log (a re-run after a queue overflow saves
    # the thalwegs again, but they are only counted once)
    nThalwegsLogged = 0
    while True:
        # output arrays — dtypes/init identical to flowCore.calculation()
        zDeltaArray = np.zeros((H, W), dtype=np.float32)
        zDeltaSumArray = np.zeros((H, W), dtype=np.float32)
        routFluxSumArray = np.zeros((H, W), dtype=np.float32)
        depFluxSumArray = np.zeros((H, W), dtype=np.float32)
        fluxArray = np.ones((H, W), dtype=np.float32) * -9999
        countArray = np.zeros((H, W), dtype=np.int32)
        fpMaxArray = np.ones((H, W), dtype=np.float32) * -9999
        fpMinArray = np.ones((H, W), dtype=np.float32) * -9999
        slArray = np.ones((H, W), dtype=np.float32) * -9999
        travelMaxArray = np.ones((H, W), dtype=np.float32) * -9999
        travelMinArray = np.ones((H, W), dtype=np.float32) * -9999
        forestIntArray = np.ones((H, W), dtype=np.float32) * -9999
        zDeltaPathArray = np.zeros((H, W), dtype=np.float32)
        pending_qidx = np.full((H, W), -1, dtype=np.int64)
        visited = np.zeros((H, W), dtype=np.int8)

        q_r = np.empty(MAXQ, dtype=np.int64)
        q_c = np.empty(MAXQ, dtype=np.int64)
        q_zdelta = np.empty(MAXQ, dtype=np.float64)
        q_flux = np.empty(MAXQ, dtype=np.float64)
        q_is_start = np.empty(MAXQ, dtype=np.bool_)
        q_first_parent_start = np.empty(MAXQ, dtype=np.bool_)
        q_mindist = np.empty(MAXQ, dtype=np.float64)
        q_mindist3d = np.empty(MAXQ, dtype=np.float64)
        q_fic = np.empty(MAXQ, dtype=np.float64)
        q_isforest = np.empty(MAXQ, dtype=np.float64)
        q_n_parents = np.empty(MAXQ, dtype=np.int64)
        q_pdir = np.empty((MAXQ, MAXP), dtype=np.int64)
        q_ppos = np.empty((MAXQ, MAXP), dtype=np.int64)
        q_pmd = np.empty((MAXQ, MAXP), dtype=np.float64)
        q_pmd3d = np.empty((MAXQ, MAXP), dtype=np.float64)
        modified_r = np.empty(MAXQ, dtype=np.int64)
        modified_c = np.empty(MAXQ, dtype=np.int64)
        q_gen = np.empty(MAXQ, dtype=np.int64)
        q_gamma = np.empty(MAXQ, dtype=np.float64)
        if calcGeneration:
            enqCount = np.zeros((H, W), dtype=np.int32)
        else:
            enqCount = np.zeros((1, 1), dtype=np.int32)
        nVisitedOut = np.zeros(1, dtype=np.int64)
        qValues = {"row": q_r, "col": q_c, "flux": q_flux, "zdelta": q_zdelta,
                   "gamma": q_gamma, "travelLengthMax": q_mindist}
        accumulator = _newThalwegAccumulator()
        nThalwegsComputed = 0
        if saveRelIdDict:
            relIdAccumulator = _newRelIdAccumulator(H * W)

        overflow = False
        for k in range(len(row_list)):
            rIdx = int(row_list[k])
            cIdx = int(col_list[k])
            alpha = alpha0
            max_z = max_z0
            exp = exp0
            if varUmaxBool and varUmaxArray is not None:
                v = varUmaxArray[rIdx, cIdx]
                if 0 < v <= 8848:
                    max_z = float(v)
            if varAlphaBool and varAlphaArray is not None:
                v = varAlphaArray[rIdx, cIdx]
                if 0 < v <= 90:
                    alpha = float(v)
            if varExponentBool and varExponentArray is not None:
                v = varExponentArray[rIdx, cIdx]
                if v > 0:
                    exp = float(v)

            qt = _bfs_single(dem, forest, H, W, nodata, rIdx, cIdx,
                        cellsize, alpha, exp, flux_threshold, max_z,
                        ds_cellsize, distance,
                        forestBool, fmCode, forestInteraction,
                        maxFr, minFr, noFrZ, maxDe, minDe, noDeZ,
                        detrainBool, layerRel, skipForestDist,
                        fluxDistOldVersionBool,
                        zDeltaArray, fluxArray, countArray, zDeltaSumArray, zDeltaPathArray,
                        routFluxSumArray, depFluxSumArray,
                        fpMaxArray, fpMinArray, slArray,
                        travelMaxArray, travelMinArray, forestIntArray,
                        pending_qidx, visited,
                        q_r, q_c, q_zdelta, q_flux, q_is_start, q_first_parent_start,
                        q_mindist, q_mindist3d, q_fic, q_isforest,
                        q_n_parents, q_pdir, q_ppos, q_pmd, q_pmd3d,
                        modified_r, modified_c,
                        calcGeneration, enqCount, q_gen, q_gamma,
                        nVisitedOut)
            if qt < 0:  # queue overflow -> grow workspace and re-run the whole chunk
                overflow = True
                break

            # qt == 0 (startcell at raster edge / next to nodata) does not occur here:
            # such startcells were removed by removeInvalidStartCells
            if saveRelIdDict and qt > 0:
                nVisited = int(nVisitedOut[0])
                _appendVisitedCellsToRelIdAccumulator(
                    relIdAccumulator, modified_r[:nVisited], modified_c[:nVisited], W, relIdCodes[k])

            if saveThalweg and qt > 0:
                _appendStartCellToAccumulator(accumulator, qt, q_gen, qValues)
                relId = relIdArray[rIdx, cIdx]
                lastStartcell = k + 1 >= len(row_list)
                if lastStartcell or relId != relIdArray[row_list[k + 1], col_list[k + 1]]:
                    pathParameters = SimpleNamespace(alpha=alpha, exp=exp, max_z_delta=max_z)
                    _saveThalwegRelId(accumulator, dem_in, row_list[k], col_list[k],
                                      rasterAttributes, countArray, relId, pathParameters,
                                      thalwegParameters)
                    nThalwegsComputed += 1
                    if nThalwegsComputed > nThalwegsLogged:
                        nThalwegsLogged = nThalwegsComputed
                        _logThalwegProgress(nThalwegsComputed, nThalwegs)
                    accumulator = _newThalwegAccumulator()

        if not overflow:
            break
        MAXQ *= 4

    backcalc = None
    # 14-element tuple matching flowCore.calculation(): res[12]=relId startcell dict
    # (None if no relIdPolygon / relIdCount output is requested), res[13]=forestInteraction
    # array (None if not requested).
    if saveRelIdDict:
        startCellIdDict = _relIdAccumulatorToDict(relIdAccumulator, relIdValues, W)
    else:
        startCellIdDict = None
    forestIntOut = forestIntArray if forestInteraction else None
    return (zDeltaArray, fluxArray, countArray, zDeltaSumArray, backcalc,
            fpMaxArray, slArray, travelMaxArray, travelMinArray, fpMinArray,
            routFluxSumArray, depFluxSumArray, startCellIdDict, forestIntOut)
