"""
Pytest for the com4FlowPy numba compute engine (flowCoreNumba).

Verifies that the numba engine (engine = numba) reproduces the reference Python
(Cell-based) engine, flowCore.calculation(), bit-for-bit on consistently-sloped
synthetic terrain (no flat-terrain routing ties, which are numerically
knife-edge in both engines).
"""
import logging
import multiprocessing
import pickle

import numpy as np
import pytest

import avaframe.com4FlowPy.flowCore as flowCore
import avaframe.com4FlowPy.splitAndMerge as SPAM

# the whole module is skipped if the optional 'numba' dependency is absent
pytest.importorskip("numba")
from avaframe.com4FlowPy import flowCoreNumba  # noqa: E402


def _make_dem(ny=30, nx=30):
    """A consistently down-sloping DEM (downhill in +y) with gentle cross-valley
    curvature and strictly varying values, so flow routing has no flat-terrain
    ties (which are numerically knife-edge in both engines)."""
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    return 500.0 - 7.0 * yy + 0.15 * (xx - nx / 2.0) ** 2 + 0.013 * xx


def _default_var():
    return {
        "varUmaxBool": False, "varUmaxArray": None,
        "varAlphaBool": False, "varAlphaArray": None,
        "varExponentBool": False, "varExponentArray": None,
    }


_OUTPUTS = ["zDelta", "flux", "cellCounts", "zDeltaSum", "fpTravelAngleMax",
            "fpTravelAngleMin", "slTravelAngle", "travelLengthMax",
            "travelLengthMin", "routFluxSum", "depFluxSum"]
_RELID_OUTPUTS = _OUTPUTS + ["relIdPolygon", "relIdCount"]


def _args(dem, pra, *, alpha=25.0, forestBool=False, forestParams=None,
          forestArray=None, varParams=None, outputs=None, calcGeneration=False,
          relIdArray=None, thalwegDir=None):
    """Argument list of flowCore.calculation(); a thalweg per release area
    (thalwegSaveRam) is computed if relIdArray and thalwegDir are provided.
    The release ids are used (relIdBool) for thalwegs and the relId outputs."""
    if varParams is None:
        varParams = _default_var()
    if outputs is None:
        outputs = _OUTPUTS
    calcThalweg = thalwegDir is not None
    relIdBool = calcThalweg or "relIdPolygon" in outputs or "relIdCount" in outputs
    relOutputParams = {"relIdBool": relIdBool, "relIdArray": relIdArray,
                       "relVolBool": False, "relVolArray": None}
    rasterAttributes = {"cellsize": 10.0, "nodata": -9999, "nrows": dem.shape[0],
                        "ncols": dem.shape[1], "xllcenter": 1000.0, "yllcenter": 2000.0,
                        "extentTile": ((3, 3 + dem.shape[0]), (5, 5 + dem.shape[1]))}
    if calcThalweg:
        thalwegParameters = {"thalwegDir": thalwegDir, "thalwegCenterOf": "['flux']",
                             "thalwegVariables": "['x', 'y', 'z', 's', 'zDelta']",
                             "calcRelID": True, "thalwegSaveRam": True,
                             "videoRelId": "", "videoDataVariable": "zDelta"}
    else:
        thalwegParameters = {"thalwegSaveRam": False}
    return [dem, None, pra, alpha, 8, 3e-4, 270, rasterAttributes, False, forestBool,
            varParams, False, False, forestArray, forestParams, outputs, relOutputParams,
            calcGeneration, calcThalweg, thalwegParameters]


# comparable result indices (4=backcalc and 12=relId are None on this path;
# 13=forestInteraction is compared separately when active)
_IDX = {0: "zDelta", 1: "flux", 2: "cellCounts", 3: "zDeltaSum",
        5: "fpTravelAngleMax", 6: "slTravelAngle", 7: "travelLengthMax",
        8: "travelLengthMin", 9: "fpTravelAngleMin", 10: "routFluxSum",
        11: "depFluxSum"}


def _compare(py, nb):
    assert len(nb) == len(py) == 14
    for i, name in _IDX.items():
        a = np.asarray(py[i], dtype=np.float64)
        b = np.asarray(nb[i], dtype=np.float64)
        assert np.array_equal(a, b), \
            f"{name}: {int((a != b).sum())} cells differ, max|Δ|={np.abs(a - b).max()}"


def _pra(dem):
    pra = np.zeros_like(dem, dtype=np.int32)
    pra[1, dem.shape[1] // 2] = 1  # single release near the top of the slope
    return pra


def test_numba_matches_python_noforest():
    dem = _make_dem()
    args = _args(dem, _pra(dem))
    _compare(flowCore.calculation(args), flowCoreNumba.calculationNumba(args))


def test_numba_matches_python_forestFriction():
    dem = _make_dem()
    forest = np.zeros_like(dem)
    forest[10:20, :] = 0.6
    fp = {"forestModule": "forestFriction", "maxAddedFriction": 20.0,
          "minAddedFriction": 2.0, "velThForFriction": 30.0, "maxDetrainment": 0.0,
          "minDetrainment": 0.0, "velThForDetrain": 0.0, "fFrLayerType": "absolute",
          "skipForestDist": 0.0, "forestInteraction": True}
    args = _args(dem, _pra(dem), forestBool=True, forestParams=fp, forestArray=forest)
    py = flowCore.calculation(args)
    nb = flowCoreNumba.calculationNumba(args)
    _compare(py, nb)
    assert np.array_equal(np.asarray(py[13], float), np.asarray(nb[13], float)), \
        "forestInteraction array mismatch"


def test_numba_matches_python_forestDetrainment():
    dem = _make_dem()
    forest = np.zeros_like(dem)
    forest[8:22, :] = 0.5
    fp = {"forestModule": "forestDetrainment", "maxAddedFriction": 52.0,
          "minAddedFriction": 5.0, "velThForFriction": 270.0, "maxDetrainment": 0.003,
          "minDetrainment": 0.00001, "velThForDetrain": 270.0, "fFrLayerType": "absolute",
          "skipForestDist": 0.0, "forestInteraction": True}
    args = _args(dem, _pra(dem), forestBool=True, forestParams=fp, forestArray=forest)
    py = flowCore.calculation(args)
    nb = flowCoreNumba.calculationNumba(args)
    _compare(py, nb)
    assert np.array_equal(np.asarray(py[13], float), np.asarray(nb[13], float))


def test_numba_matches_python_variableAlphaUmax():
    dem = _make_dem()
    var = _default_var()
    var["varAlphaBool"] = True
    var["varAlphaArray"] = np.full_like(dem, 22.0)   # per-cell alpha (deg)
    var["varUmaxBool"] = True
    var["varUmaxArray"] = np.full_like(dem, 150.0)   # per-cell zDeltaLim (m)
    args = _args(dem, _pra(dem), varParams=var)
    _compare(flowCore.calculation(args), flowCoreNumba.calculationNumba(args))


# ---------------------------------------------------------------------------
# generation-wise computation (calcGeneration) and thalweg per release area
# ---------------------------------------------------------------------------

_FOREST_FRICTION = {"forestModule": "forestFriction", "maxAddedFriction": 20.0,
                    "minAddedFriction": 2.0, "velThForFriction": 30.0, "maxDetrainment": 0.0,
                    "minDetrainment": 0.0, "velThForDetrain": 0.0, "fFrLayerType": "absolute",
                    "skipForestDist": 0.0, "forestInteraction": True}


def _variableParams(dem):
    """Variable alpha, zDeltaLim and exponent rasters that differ between startcells."""
    _, xx = np.mgrid[0:dem.shape[0], 0:dem.shape[1]].astype(np.float64)
    var = _default_var()
    var["varAlphaBool"] = True
    var["varAlphaArray"] = 20.0 + 0.25 * xx
    var["varUmaxBool"] = True
    var["varUmaxArray"] = 120.0 + 2.0 * xx
    var["varExponentBool"] = True
    var["varExponentArray"] = 6.0 + 0.1 * xx
    return var


def _releaseAreas(dem, areas):
    """Release raster and release id raster from {id: (rowSlice, colSlice)}."""
    pra = np.zeros_like(dem, dtype=np.int32)
    relId = np.zeros_like(dem, dtype=np.float64)
    for areaId, (rows, cols) in areas.items():
        pra[rows, cols] = 1
        relId[rows, cols] = areaId
    return pra, relId


_TWO_AREAS = {1: (slice(1, 3), slice(19, 22)), 2: (slice(1, 3), slice(6, 9))}


def _runThalweg(tmp_path, dem, pra, relId, **kwargs):
    """Run both engines with a thalweg per release area, each with its own thalwegDir."""
    results = {}
    for engine, calcFunc in (("python", flowCore.calculation),
                             ("numba", flowCoreNumba.calculationNumba)):
        thalwegDir = tmp_path / engine
        thalwegDir.mkdir()
        args = _args(dem, pra.copy(), calcGeneration=True, relIdArray=relId,
                     thalwegDir=thalwegDir, **kwargs)
        results[engine] = (calcFunc(args), thalwegDir)
    return results


def _compareThalweg(results):
    """Rasters and thalweg pickles of both engines are identical; returns the thalweg data."""
    (py, dirPy), (nb, dirNb) = results["python"], results["numba"]
    _compare(py, nb)
    filesPy = sorted(f.name for f in dirPy.iterdir())
    filesNb = sorted(f.name for f in dirNb.iterdir())
    assert filesPy == filesNb
    thalwegs = {}
    for name in filesPy:
        dataPy = np.load(dirPy / name, allow_pickle=True)
        dataNb = np.load(dirNb / name, allow_pickle=True)
        assert list(dataPy.keys()) == list(dataNb.keys()), name
        for key in dataPy:
            assert np.array_equal(np.asarray(dataPy[key], dtype=np.float64),
                                  np.asarray(dataNb[key], dtype=np.float64)), f"{name}: {key}"
        thalwegs[name] = dataNb
    return thalwegs


def test_numba_matches_python_generation():
    dem = _make_dem()
    args = _args(dem, _pra(dem), calcGeneration=True)
    py = flowCore.calculation(args)
    _compare(py, flowCoreNumba.calculationNumba(args))
    assert (py[2] > 0).sum() > 100


def test_numba_matches_python_generation_differsFromNoGeneration():
    """The generation-wise kernel path is a different computation than the default one."""
    dem = _make_dem()
    pra, _ = _releaseAreas(dem, _TWO_AREAS)
    noGen = flowCoreNumba.calculationNumba(_args(dem, pra.copy()))
    gen = flowCoreNumba.calculationNumba(_args(dem, pra.copy(), calcGeneration=True))
    assert not np.array_equal(noGen[10], gen[10])


@pytest.mark.parametrize("calcGeneration", [True, False])
def test_numba_matches_python_multipleRelease(calcGeneration):
    dem = _make_dem()
    pra, _ = _releaseAreas(dem, _TWO_AREAS)
    args = _args(dem, pra, calcGeneration=calcGeneration)
    py = flowCore.calculation(args)
    _compare(py, flowCoreNumba.calculationNumba(args))
    # overlapping paths: cells reached from several startcells
    assert py[2].max() > 1


@pytest.mark.parametrize("calcGeneration", [True, False])
def test_numba_matches_python_multipleRelease_forestFriction(calcGeneration):
    dem = _make_dem()
    forest = np.zeros_like(dem)
    forest[10:20, :] = 0.6
    pra, _ = _releaseAreas(dem, _TWO_AREAS)
    args = _args(dem, pra, calcGeneration=calcGeneration, forestBool=True,
                 forestParams=_FOREST_FRICTION, forestArray=forest)
    py = flowCore.calculation(args)
    nb = flowCoreNumba.calculationNumba(args)
    _compare(py, nb)
    assert np.array_equal(np.asarray(py[13], float), np.asarray(nb[13], float))
    assert py[13].max() > 0


@pytest.mark.parametrize("calcGeneration", [True, False])
def test_numba_matches_python_multipleRelease_variableParams(calcGeneration):
    dem = _make_dem()
    pra, _ = _releaseAreas(dem, _TWO_AREAS)
    args = _args(dem, pra, calcGeneration=calcGeneration, varParams=_variableParams(dem))
    _compare(flowCore.calculation(args), flowCoreNumba.calculationNumba(args))


def test_numba_matches_python_thalweg_singleReleaseArea(tmp_path):
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, {7: (slice(1, 3), slice(13, 17))})
    thalwegs = _compareThalweg(_runThalweg(tmp_path, dem, pra, relId))
    assert list(thalwegs) == ["thalwegData_CoF_7.pickle"]
    data = thalwegs["thalwegData_CoF_7.pickle"]
    assert data["numberGen"] > 10
    for key in ("x", "y", "travelLength", "zdelta", "gamma", "zDeltaMax", "col", "row"):
        assert len(data[key]) == data["numberGen"]


def test_numba_matches_python_thalweg_twoReleaseAreas(tmp_path):
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _TWO_AREAS)
    thalwegs = _compareThalweg(_runThalweg(tmp_path, dem, pra, relId))
    assert list(thalwegs) == ["thalwegData_CoF_1.pickle", "thalwegData_CoF_2.pickle"]
    xStart = [thalwegs[name]["x"][0] for name in thalwegs]
    assert xStart[0] > xStart[1]


def test_numba_matches_python_thalweg_forestFriction(tmp_path):
    dem = _make_dem()
    forest = np.zeros_like(dem)
    forest[10:20, :] = 0.6
    pra, relId = _releaseAreas(dem, _TWO_AREAS)
    results = _runThalweg(tmp_path, dem, pra, relId, forestBool=True,
                          forestParams=_FOREST_FRICTION, forestArray=forest)
    thalwegs = _compareThalweg(results)
    assert len(thalwegs) == 2
    assert np.array_equal(np.asarray(results["python"][0][13], float),
                          np.asarray(results["numba"][0][13], float))


def test_numba_matches_python_thalweg_variableParams(tmp_path):
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _TWO_AREAS)
    thalwegs = _compareThalweg(_runThalweg(tmp_path, dem, pra, relId,
                                           varParams=_variableParams(dem)))
    alphas = [thalwegs[name]["alpha"] for name in thalwegs]
    assert alphas[0] != alphas[1]


def test_numba_matches_python_thalweg_nodataInPath(tmp_path):
    dem = _make_dem()
    dem[12:15, 12:17] = -9999
    pra, relId = _releaseAreas(dem, {7: (slice(1, 3), slice(13, 17))})
    results = _runThalweg(tmp_path, dem, pra, relId)
    thalwegs = _compareThalweg(results)
    assert len(thalwegs) == 1
    # the path is cut at the nodata cells
    assert results["numba"][0][2][11:16, 11:18].sum() == 0


def test_numba_matches_python_thalweg_lastStartcellSkipped(tmp_path):
    """The last startcell of release area 2 has a nodata neighbour and is not computed:
    the thalweg of area 2 is still saved on its own and not merged into area 1."""
    dem = _make_dem()
    dem[3, 9] = -9999
    pra, relId = _releaseAreas(dem, _TWO_AREAS)
    thalwegs = _compareThalweg(_runThalweg(tmp_path, dem, pra, relId))
    assert list(thalwegs) == ["thalwegData_CoF_1.pickle", "thalwegData_CoF_2.pickle"]
    # each thalweg starts in its own release area (a merged thalweg would start in between);
    # thalweg cols include the column offset of the tile extent
    colOffset = 5
    for name, (_, cols) in (("thalwegData_CoF_1.pickle", _TWO_AREAS[1]),
                            ("thalwegData_CoF_2.pickle", _TWO_AREAS[2])):
        startCol = thalwegs[name]["col"][0] - colOffset
        assert cols.start <= startCol <= cols.stop - 1, name


def test_numba_matches_python_thalweg_queueGrowth(tmp_path, monkeypatch):
    """A queue overflow re-runs the chunk; rasters and thalwegs are not affected."""
    monkeypatch.setattr(flowCoreNumba, "_INITIAL_QUEUE_SIZE", 8)
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _TWO_AREAS)
    results = _runThalweg(tmp_path, dem, pra, relId)
    thalwegs = _compareThalweg(results)
    assert len(thalwegs) == 2
    assert (results["numba"][0][2] > 0).sum() > 8


def _thalwegProgressMessages(caplog):
    return [record.getMessage() for record in caplog.records
            if record.getMessage().startswith("computed thalweg")]


@pytest.mark.parametrize("initialQueueSize", [None, 8])
def test_calculationNumba_thalwegProgressLog(tmp_path, caplog, monkeypatch, initialQueueSize):
    """Without a shared counter the numba engine logs the number of computed thalwegs of the
    chunk. With an initial queue size of 8, a queue overflow after the first thalweg re-runs
    the chunk and saves it again; it is only counted once."""
    if initialQueueSize is not None:
        monkeypatch.setattr(flowCoreNumba, "_INITIAL_QUEUE_SIZE", initialQueueSize)
    monkeypatch.setattr(flowCoreNumba, "_thalwegProgress", None)
    caplog.set_level(logging.INFO, logger=flowCoreNumba.__name__)
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _THREE_AREAS)
    args = _args(dem, pra, calcGeneration=True, relIdArray=relId, thalwegDir=tmp_path)
    flowCoreNumba.calculationNumba(args)
    assert _thalwegProgressMessages(caplog) == [
        "computed thalweg: 1/3", "computed thalweg: 2/3", "computed thalweg: 3/3"]


def test_calculationNumba_thalwegProgressLogSimulation(tmp_path, caplog, monkeypatch):
    """With the counter shared by the pool workers (initThalwegProgress) the thalwegs are
    counted over the whole simulation."""
    monkeypatch.setattr(flowCoreNumba, "_thalwegProgress", None)
    caplog.set_level(logging.INFO, logger=flowCoreNumba.__name__)
    counter = multiprocessing.Value("i", 4)  # thalwegs computed in other chunks / tiles
    flowCoreNumba.initThalwegProgress(counter, 9)
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _THREE_AREAS)
    args = _args(dem, pra, calcGeneration=True, relIdArray=relId, thalwegDir=tmp_path)
    flowCoreNumba.calculationNumba(args)
    assert _thalwegProgressMessages(caplog) == [
        "computed thalweg: 5/9", "computed thalweg: 6/9", "computed thalweg: 7/9"]
    assert counter.value == 7


def test_calculationNumba_thalwegUnsupportedSettings(tmp_path):
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _TWO_AREAS)
    args = _args(dem, pra, calcGeneration=True, relIdArray=relId, thalwegDir=tmp_path)
    args[19]["thalwegSaveRam"] = False
    with pytest.raises(ValueError, match="thalwegSaveRam"):
        flowCoreNumba.calculationNumba(args)



# ---------------------------------------------------------------------------
# relIdPolygon / relIdCount outputs
# ---------------------------------------------------------------------------

# three release areas with overlapping paths
_THREE_AREAS = {1: (slice(1, 3), slice(19, 22)), 2: (slice(1, 3), slice(6, 9)),
                3: (slice(1, 4), slice(12, 16))}


def _compareRelIdDict(py, nb):
    """The release id dictionaries (res[12]) of both engines are identical, including the
    order of the cells (it defines the order of the cells in the polygons); returns the
    dictionary of the numba engine."""
    dictPy, dictNb = py[12], nb[12]
    assert isinstance(dictNb, dict)
    assert [(int(row), int(col)) for row, col in dictPy] == list(dictNb)
    for (row, col), idsPy in dictPy.items():
        idsNb = dictNb[(int(row), int(col))]
        assert idsNb.dtype == idsPy.dtype, (row, col)
        assert np.array_equal(idsPy, idsNb), (row, col)
    return dictNb


@pytest.mark.parametrize("calcGeneration", [True, False])
def test_numba_matches_python_relIdDict(calcGeneration):
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _THREE_AREAS)
    args = _args(dem, pra, calcGeneration=calcGeneration, relIdArray=relId,
                 outputs=_RELID_OUTPUTS)
    py = flowCore.calculation(args)
    nb = flowCoreNumba.calculationNumba(args)
    dictNb = _compareRelIdDict(py, nb)
    # every processed cell is in the dictionary, also cells reached from several areas
    assert len(dictNb) == (nb[2] > 0).sum()
    assert max(len(ids) for ids in dictNb.values()) == 3
    _compare(py, nb)


def test_numba_matches_python_relIdDict_intReleaseIds():
    """The dtype of the release id raster is kept (here int32)."""
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _THREE_AREAS)
    args = _args(dem, pra, calcGeneration=True, relIdArray=relId.astype(np.int32),
                 outputs=_RELID_OUTPUTS)
    dictNb = _compareRelIdDict(flowCore.calculation(args), flowCoreNumba.calculationNumba(args))
    assert all(ids.dtype == np.int32 for ids in dictNb.values())


def test_numba_matches_python_relIdDict_variableParamsForest():
    dem = _make_dem()
    forest = np.zeros_like(dem)
    forest[10:20, :] = 0.6
    pra, relId = _releaseAreas(dem, _THREE_AREAS)
    args = _args(dem, pra, calcGeneration=True, relIdArray=relId, outputs=_RELID_OUTPUTS,
                 varParams=_variableParams(dem), forestBool=True,
                 forestParams=_FOREST_FRICTION, forestArray=forest)
    _compareRelIdDict(flowCore.calculation(args), flowCoreNumba.calculationNumba(args))


def test_numba_matches_python_relIdDict_thalweg(tmp_path):
    """With thalwegs the startcells are sorted by release id instead of altitude."""
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _THREE_AREAS)
    results = _runThalweg(tmp_path, dem, pra, relId, outputs=_RELID_OUTPUTS)
    thalwegs = _compareThalweg(results)
    assert len(thalwegs) == 3
    _compareRelIdDict(results["python"][0], results["numba"][0])


def test_numba_matches_python_relIdDict_queueGrowth(monkeypatch):
    """A queue overflow re-runs the chunk; the release id dictionary is not affected."""
    monkeypatch.setattr(flowCoreNumba, "_INITIAL_QUEUE_SIZE", 8)
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _THREE_AREAS)
    args = _args(dem, pra, calcGeneration=True, relIdArray=relId, outputs=_RELID_OUTPUTS)
    dictNb = _compareRelIdDict(flowCore.calculation(args), flowCoreNumba.calculationNumba(args))
    assert len(dictNb) > 8


def test_calculationNumba_relIdDictOnlyForRelIdOutputs(tmp_path):
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _TWO_AREAS)
    # thalweg without relId outputs: no release id dictionary
    args = _args(dem, pra, calcGeneration=True, relIdArray=relId, thalwegDir=tmp_path)
    assert flowCoreNumba.calculationNumba(args)[12] is None
    # relId outputs without release id raster
    args = _args(dem, pra, outputs=_RELID_OUTPUTS)
    with pytest.raises(ValueError, match="release id raster"):
        flowCoreNumba.calculationNumba(args)


def _runTile(tempDir, dem, pra, relId, engine, calcGeneration, thalwegProgress=None, nCPU=1):
    """Run flowCore.run() for one tile (in several chunks) with the relId outputs; thalwegs
    per release area are computed if thalwegProgress is provided."""
    tempDir.mkdir()
    nRows, nCols = dem.shape
    np.save(tempDir / "dem_0_0.npy", dem)
    np.save(tempDir / "init_0_0.npy", pra.astype(np.float64))
    np.save(tempDir / "relId_0_0.npy", relId)
    for name, obj in (("ext_0_0", ((0, nRows), (0, nCols))), ("nTiles", (0, 0)),
                      ("extentLarge", (nRows, nCols))):
        with open(tempDir / name, "wb") as file:
            pickle.dump(obj, file)
    modelParameters = {
        "alpha": 25.0, "exp": 8, "flux_threshold": 3e-4, "max_z": 270,
        "infraBool": False, "forestBool": False, "forestInteraction": False,
        "varUmaxBool": False, "varAlphaBool": False, "varExponentBool": False,
        "fluxDistOldVersionBool": False, "outputRelIdBool": True, "previewMode": False,
        "calcGeneration": calcGeneration, "calcThalweg": thalwegProgress is not None,
        "engine": engine,
    }
    modelPaths = {"tempDir": tempDir, "outputFileList": _RELID_OUTPUTS}
    if thalwegProgress is not None:
        modelParameters.update({
            "thalwegCenterOf": "['flux']", "thalwegVariables": "['x', 'y', 'z', 's', 'zDelta']",
            "thalwegReleaseArea": True, "thalwegSaveRam": True, "videoRelId": "",
            "videoDataVariable": "zDelta"})
        modelPaths["thalwegDir"] = tempDir / "thalwegs"
        modelPaths["thalwegDir"].mkdir()
    rasterAttributes = {"cellsize": 10.0, "nodata": -9999, "nrows": nRows, "ncols": nCols,
                        "xllcenter": 1000.0, "yllcenter": 2000.0}
    MPOptions = {"nCPU": nCPU, "procPerCPU": 1, "maxChunks": 500, "chunkSize": 5}
    flowCore.run((0, 0, modelParameters, modelPaths, rasterAttributes, None, MPOptions,
                  thalwegProgress))


@pytest.mark.parametrize("calcGeneration", [True, False])
def test_numba_matches_python_relIdPolygon_relIdCount(tmp_path, caplog, calcGeneration):
    """flowCore.run() uses the numba engine with the relId outputs; the polygons (written
    as in com4FlowPy) and the relIdCount raster are identical to the python engine."""
    caplog.set_level(logging.INFO, logger="avaframe.com4FlowPy.flowCore")
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _THREE_AREAS)
    header = {"cellsize": 10.0, "xllcenter": 1000.0, "yllcenter": 2000.0, "crs": "EPSG:31287"}
    geojson = {}
    countRelId = {}
    for engine in ("python", "numba"):
        tempDir = tmp_path / engine
        caplog.clear()
        _runTile(tempDir, dem, pra, relId, engine, calcGeneration)
        assert f"Using {engine} compute engine" in caplog.text
        # the release cells are computed in several chunks
        assert "Multiprocessing starts, used Cores/Processes/Chunks: 1/1/4" in caplog.text

        pathPolygons = SPAM.mergeDictToPolygon(tempDir, "res_startCellIdDict", header)
        pathPolygons.to_file(tempDir / "pathPolygons.geojson", driver="GeoJSON")
        geojson[engine] = (tempDir / "pathPolygons.geojson").read_text()
        countRelId[engine] = SPAM.mergeDictToRaster(tempDir, "res_startCellIdDict")

    assert geojson["numba"] == geojson["python"]
    assert np.array_equal(countRelId["numba"], countRelId["python"])
    assert '"PRA_id"' in geojson["numba"]
    assert countRelId["numba"].max() == 3


@pytest.mark.parametrize("engine", ["numba", "python"])
def test_run_thalwegProgressSharedByChunks(tmp_path, engine):
    """flowCore.run() shares the thalweg counter of the simulation with the pool workers
    (several chunks, two processes) and continues from the thalwegs of the previous tiles;
    the python engine does not use it."""
    dem = _make_dem()
    pra, relId = _releaseAreas(dem, _THREE_AREAS)
    thalwegProgress = {"nComputed": 2, "nTotal": 5}
    tempDir = tmp_path / "tile"
    _runTile(tempDir, dem, pra, relId, engine, True, thalwegProgress=thalwegProgress, nCPU=2)
    assert sorted(f.name for f in (tempDir / "thalwegs").glob("thalwegData_*")) == [
        "thalwegData_CoF_1.pickle", "thalwegData_CoF_2.pickle", "thalwegData_CoF_3.pickle"]
    nComputed = 5 if engine == "numba" else 2
    assert thalwegProgress == {"nComputed": nComputed, "nTotal": 5}
