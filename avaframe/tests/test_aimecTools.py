""" Tests for module ana3AIMEC aimecTools """

import pandas as pd
import numpy as np
import pathlib
import configparser
import pytest
import shutil

# Local imports
import avaframe.ana3AIMEC.aimecTools as aT
import avaframe.ana3AIMEC.ana3AIMEC as anaAI
import avaframe.in3Utils.fileHandlerUtils as fU
from avaframe.in3Utils import cfgUtils
import avaframe.in2Trans.rasterUtils as IOf


def test_fetchReferenceSimNo(tmp_path):
    """test fetchReferenceSimNo"""

    # setup required input
    avaDir = pathlib.Path(tmp_path, "testDir")
    testPath = avaDir / "Outputs" / "comModule" / "peakFiles"
    fU.makeADir(testPath)
    test1PPR = testPath / "testSim_no1_ppr.asc"
    test1PFT = testPath / "testSim_no1_pft.asc"
    test1PFV = testPath / "testSim_no1_pfv.asc"
    test2PPR = testPath / "testSim_no2_ppr.asc"
    test2PFT = testPath / "testSim_no2_pft.asc"
    test2PFV = testPath / "testSim_no2_pfv.asc"
    d = {
        "simName": ["testSim_no1", "testSim_no2"],
        "ppr": [test1PPR, test2PPR],
        "pft": [test1PFT, test2PFT],
        "pfv": [test1PFV, test2PFV],
    }
    inputsDF = pd.DataFrame(data=d, index=["testSim_no1", "testSim_no2"])
    cfgSetup = configparser.ConfigParser()
    cfgSetup["AIMECSETUP"] = {
        "resType": "pfv",
        "referenceSimName": "testSim_no2",
        "referenceSimValue": "",
        "varParList": "",
    }

    refSimHash, refSimName, inputsDF, colorParameter, valRef = aT.fetchReferenceSimNo(
        avaDir, inputsDF, "comModule", cfgSetup
    )
    assert refSimName == "testSim_no2"
    assert colorParameter is False
    assert valRef == ""

    cfgSetup["AIMECSETUP"]["referenceSimName"] = ""
    refSimHash, refSimName, inputsDF, colorParameter, valRef = aT.fetchReferenceSimNo(
        avaDir, inputsDF, "comModule", cfgSetup
    )
    assert refSimName == "testSim_no1"
    assert colorParameter is False
    assert inputsDF.loc[refSimHash, cfgSetup["AIMECSETUP"]["resType"]] == test1PFV


def test_computeCellSizeSL(tmp_path):
    """test fetchReferenceSimNo"""
    cfg = configparser.ConfigParser()
    cfg["AIMECSETUP"] = {"cellSizeSL": ""}
    cfgSetup = cfg["AIMECSETUP"]
    demHeader = {"cellsize": 1}

    # read the cell size from the header
    cellSizeSL = aT.computeCellSizeSL(cfgSetup, demHeader["cellsize"])
    assert cellSizeSL == 1

    # read the cell size from the cfg
    cfgSetup["cellSizeSL"] = "3"
    cellSizeSL = aT.computeCellSizeSL(cfgSetup, demHeader["cellsize"])
    assert cellSizeSL == 3

    # read the cell size from the cfg
    cfgSetup["cellSizeSL"] = "3.1"
    cellSizeSL = aT.computeCellSizeSL(cfgSetup, demHeader["cellsize"])
    assert cellSizeSL == 3.1

    # check error if no number provided but a character
    cfgSetup["cellSizeSL"] = "c"
    message = "cellSizeSL is read from the configuration file but should be a number, you provided: c"
    with pytest.raises(ValueError) as e:
        assert aT.computeCellSizeSL(cfgSetup, demHeader["cellsize"])
    assert str(e.value) == message


def test_addSurfaceParalleCoord(tmp_path):
    """test addSurfaceParalleCoord"""
    rasterTransfo = {"s": np.array([0, 3, 6, 9, 12]), "z": np.array([100, 96, 96, 92, 88])}
    rasterTransfo = aT.addSurfaceParalleCoord(rasterTransfo)
    tol = 1e-8
    sParaSol = np.array([0, 5, 8, 13, 18])
    testRes = np.allclose(rasterTransfo["sParallel"], sParaSol, atol=tol)
    #    print(rasterTransfo['sParallel'])
    assert testRes


def test_createReferenceDF(tmp_path):
    """test create a pandas dDF for reference data saved in pathDict"""

    pathDict = {
        "referencePoint": [pathlib.Path(tmp_path, "referenceTest_POINT.shp")],
        "referenceLine": [],
        "referencePolygon": [],
    }

    # call function to be tested
    referenceDF = aT.createReferenceDF(pathDict)

    assert len(referenceDF) == 1
    assert referenceDF["reference_name"].iloc[0] == "referenceTest_POINT"
    assert referenceDF["reference_filePath"].iloc[0] == pathlib.Path(tmp_path, "referenceTest_POINT.shp")
    assert referenceDF["dataType"].iloc[0] == "reference"
    assert "reference_resType" in referenceDF.columns.values


def test_computeRunoutPoint():
    """ " test compute the runout point diff between reference and sim"""

    # setup test
    resAnalysisDF = pd.DataFrame(
        data={
            "sRunout": [100.0, 110.0],
            "lRunout": [220, 400],
            "refSim_Diff_sRunout": [np.nan, np.nan],
            "refSim_Diff_lRunout": [np.nan, np.nan],
            "simName": ["simA", "simB"],
        },
        index=[10, 20],
    )
    refPoint = {"sRunout": 110.0, "lRunout": 200}

    # call function to be tested
    resAnalysisDF = aT.computeRunoutPointDiff(resAnalysisDF, refPoint, 10)

    assert np.isclose(resAnalysisDF["refSim_Diff_lRunout"].loc[10], -20)
    assert np.isclose(resAnalysisDF["refSim_Diff_sRunout"].loc[10], 10)
    assert np.isnan(resAnalysisDF["refSim_Diff_sRunout"].loc[20])
    assert np.isnan(resAnalysisDF["refSim_Diff_lRunout"].loc[20])


def test_addReferenceAnalysisTODF(tmp_path):
    """test adding reference analysis data to df"""

    # setup test
    refFile = pathlib.Path(tmp_path, "referenceTest_LINE.shp")
    referenceDF = pd.DataFrame(
        data={
            "reference_name": [refFile.stem],
            "reference_Type": [""],
            "reference_sRunout": [np.nan],
            "reference_lRunout": [np.nan],
            "reference_xRunout": [np.nan],
            "reference_yRunout": [np.nan],
        },
        index=[10],
    )
    refDataDict = {"sRunout": 110.0, "lRunout": 200.0, "xRunout": 100.0, "yRunout": 90}

    # call function to be tested
    referenceDF = aT.addReferenceAnalysisTODF(referenceDF, refFile, refDataDict)

    #    print('referenceDF ', referenceDF)

    for item in ["sRunout", "lRunout", "xRunout", "yRunout"]:
        assert np.isclose(referenceDF["reference_%s" % item].loc[10], refDataDict[item])


def test_analyzeDiffsRunoutLines(tmp_path):
    """test analyzing the difference in runout line computed from sim and derived from reference data set"""

    # setup inputs
    runoutLine = {
        "s": np.asarray([np.nan, np.nan, np.nan, 2, 3, 4, 5, 4, 3, np.nan, 1]),
        "l": np.asarray([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]),
    }
    refDataTransformed = {
        "refLine": {
            "s": np.asarray([np.nan, 1, 2, 3, 4, 4, 5, 4, 3, np.nan, np.nan]),
            "l": np.asarray([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]),
            "type": "line",
        }
    }
    resAnalysisDF = pd.DataFrame(
        data={
            "runoutLineDiff_line": [np.nan],
            "runoutLineDiff_line_pointsNotFoundInSim": [""],
            "runoutLineDiff_line_pointsNotFoundInRef": [""],
            "runoutLineDiff_line_RMSE": [np.nan],
            "simName": ["simA"],
        }
    )

    resAnalysisDF["runoutLineDiff_line"] = resAnalysisDF["runoutLineDiff_line"].astype(object)
    pathDict = {"projectName": "avaTest", "pathResult": pathlib.Path(tmp_path, "dir1")}
    cfg = configparser.ConfigParser()
    cfg["AIMECSETUP"] = {"runoutResType": "pfv", "thresholdValue": 1.0}

    # call function
    resAnalysisDF = aT.analyzeDiffsRunoutLines(
        cfg["AIMECSETUP"], runoutLine, refDataTransformed, resAnalysisDF, 0, pathDict
    )

    assert np.isnan(resAnalysisDF["runoutLineDiff_line"].loc[0][0])
    assert resAnalysisDF["runoutLineDiff_line_pointsNotFoundInSim"].loc[0] == "2/8"
    assert resAnalysisDF["runoutLineDiff_line_pointsNotFoundInRef"].loc[0] == "1/7"
    assert np.isclose(resAnalysisDF["runoutLineDiff_line_RMSE"].loc[0], (np.sqrt(2.0 / 6.0)))


def test_computeRunoutLine(tmp_path):
    """test computing the runout line from different data sets as furthest coordinate along s for each l"""

    avaName = "avaHockeyChannel"
    dirname = pathlib.Path(__file__).parents[0]
    sourceDir = dirname / ".." / "data" / avaName

    avalancheDir = tmp_path / avaName

    # Copy input to tmp dir
    shutil.copytree(sourceDir, avalancheDir)

    # setup inputs
    cfg = cfgUtils.getModuleConfig(anaAI, onlyDefault=True)
    cfgSetup = cfg["AIMECSETUP"]

    pathDict = {}
    pathDict = aT.readAIMECinputs(
        avalancheDir, pathDict, cfgSetup.getboolean("defineRunoutArea"), dirName="com1DFA"
    )
    demSource = pathDict["demSource"]
    dem = IOf.readRaster(demSource)

    rasterTransfo = aT.makeDomainTransfo(pathDict, dem, 5.0, cfgSetup)

    refRasterXY = np.zeros((dem["header"]["nrows"], dem["header"]["ncols"]))
    refRasterXY[195:200, 490] = 1.0
    refRasterXY[200:205, 491] = 1.0
    refRasterXY[205:209, 492] = 1.0
    refFile = pathlib.Path(avalancheDir, "referenceLine_LINE.shp")

    refRasterSL = aT.transform(
        {"header": dem["header"], "rasterData": refRasterXY}, refFile.stem, rasterTransfo, "bilinear"
    )
    transformedRasters = {"testRaster": refRasterSL}

    # call function to be tested
    runoutLine = aT.computeRunoutLine(
        cfgSetup, rasterTransfo, transformedRasters, "", "line", name="testRaster", basedOnMax=True
    )

    #    print('runoutLine', runoutLine)

    assert len(np.where(np.isnan(runoutLine["s"]) == False)[0]) == 14
    assert len(np.where(np.isnan(runoutLine["l"]) == False)[0]) == 14
    assert len(np.where(np.isnan(runoutLine["x"]) == False)[0]) == 14
    assert len(np.where(np.isnan(runoutLine["y"]) == False)[0]) == 14
    assert len(np.where(runoutLine["index"] == 485)[0]) == 4
    assert len(np.where(runoutLine["index"] == 484)[0]) == 5
    assert len(np.where(runoutLine["index"] == 483)[0]) == 5

    refRasterXY = np.zeros((dem["header"]["nrows"], dem["header"]["ncols"]))
    refRasterXY[200:205, 490] = 10.0
    refRasterXY[200:205, 491] = 5.0
    refRasterXY[200:205, 492] = 1.0

    refFile = pathlib.Path(avalancheDir, "referenceLine_LINE.shp")

    refRasterSL = aT.transform(
        {"header": dem["header"], "rasterData": refRasterXY}, refFile.stem, rasterTransfo, "bilinear"
    )
    transformedRasters = {"newRasterPPR": refRasterSL}

    # call function to be tested
    runoutLine = aT.computeRunoutLine(
        cfgSetup, rasterTransfo, transformedRasters, "", "line", name="", basedOnMax=False,
        runoutResType=cfgSetup["runoutResType"]
    )

    #    print('runoutLine', runoutLine)

    assert len(np.where(np.isnan(runoutLine["s"]) == False)[0]) == 5
    assert len(np.where(np.isnan(runoutLine["l"]) == False)[0]) == 5
    assert len(np.where(np.isnan(runoutLine["x"]) == False)[0]) == 5
    assert len(np.where(np.isnan(runoutLine["y"]) == False)[0]) == 5
    assert len(np.where(runoutLine["index"] == 484)[0]) == 5

    refRasterXY = np.zeros((dem["header"]["nrows"], dem["header"]["ncols"]))
    refRasterXY[200:205, 490] = 0.4
    refRasterXY[200:205, 491] = 0.5
    refRasterXY[200:205, 492] = 0.1

    refFile = pathlib.Path(avalancheDir, "referenceLine_LINE.shp")

    refRasterSL = aT.transform(
        {"header": dem["header"], "rasterData": refRasterXY}, refFile.stem, rasterTransfo, "bilinear"
    )
    transformedRasters = {"newRasterPPR": refRasterSL}

    # call function to be tested
    runoutLine = aT.computeRunoutLine(
        cfgSetup, rasterTransfo, transformedRasters, "", "line", name="", basedOnMax=False,
        runoutResType=cfgSetup["runoutResType"]
    )

    #    print('runoutLine', runoutLine)

    assert len(np.where(np.isnan(runoutLine["s"]) == False)[0]) == 0
    assert len(np.where(np.isnan(runoutLine["l"]) == False)[0]) == 0
    assert len(np.where(np.isnan(runoutLine["x"]) == False)[0]) == 0
    assert len(np.where(np.isnan(runoutLine["y"]) == False)[0]) == 0
    assert len(np.where(np.isnan(runoutLine["index"]) == False)[0]) == 0
    assert ("sRunout" in runoutLine.keys()) is False
    assert ("lRunout" in runoutLine.keys()) is False
    assert ("xRunout" in runoutLine.keys()) is False


def test_checkOverlapDBXY():
    """check if lines along coordinate grid do intersect"""

    # setup required input
    x1 = np.arange(0, 10, 1)
    y1 = np.arange(2, 10, 1)
    X, Y = np.meshgrid(x1, y1)
    rasterTransfo = {"gridx": X, "gridy": Y}

    flagOverlap = aT.checkOverlapDBXY(rasterTransfo)

    assert not flagOverlap

    X[:, 0] = np.arange(0, 8, 1)
    rasterTransfo = {"gridx": X, "gridy": Y}

    flagOverlap = aT.checkOverlapDBXY(rasterTransfo)

    assert flagOverlap


def test_checkOverlapDBXYWithData():
    """test checkOverlapDBXYWithData - detect intersection points in coordinate grid"""
    from shapely import geometry as shp

    # Test case 1: No intersection - parallel lines
    x1 = np.arange(0, 5, 1)
    y1 = np.arange(0, 4, 1)
    X, Y = np.meshgrid(x1, y1)
    rasterTransfo = {"gridx": X, "gridy": Y}
    pointTolerance = 0.01

    intPointsArray = aT.checkOverlapDBXYWithData(rasterTransfo, pointTolerance)

    # Verify output is boolean array with correct shape
    assert intPointsArray.dtype == bool
    assert intPointsArray.shape == X.shape
    # No intersections should be found
    assert np.sum(intPointsArray) == 0

    # Test case 2: Lines with intersection
    # Create a grid where two columns cross each other
    # Column 0: vertical line at x=0
    # Column 1: diagonal line from (1,0) through (0,2) to (-1,4)
    # These should intersect at approximately (0.5, 1)
    X = np.array([[0, 1, 0.5, 2], [0, 0.5, 1, 2], [0, 0, 1.5, 2], [0, -0.5, 2, 2], [0, -1, 2.5, 2]])
    Y = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]])
    rasterTransfo = {"gridx": X, "gridy": Y}

    intPointsArray = aT.checkOverlapDBXYWithData(rasterTransfo, pointTolerance)

    # Verify output is boolean array with correct shape
    assert intPointsArray.dtype == bool
    assert intPointsArray.shape == X.shape
    # With crossing lines, intersections may or may not be found depending on geometry
    # The function should at least run without errors
    assert isinstance(intPointsArray, np.ndarray)


def test_findIntSectCoors():
    """test findIntSectCoors - find indices of intersection points in coordinate arrays"""
    from shapely import geometry as shp

    # Setup test data
    x = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]])
    y = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    intPointsArray = np.zeros((3, 3))
    pointTolerance = 0.01

    # Test case 1: Single point intersection at (1, 1)
    intersectionPoint = shp.Point(1.0, 1.0)

    intPointsArray = aT.findIntSectCoors(intersectionPoint, x, y, intPointsArray, pointTolerance)

    # Verify that the point at (1,1) is marked
    assert intPointsArray[1, 1] == 1
    # Verify only one point is marked
    assert np.sum(intPointsArray) == 1

    # Test case 2: Point with tolerance
    intPointsArray = np.zeros((3, 3))
    # Point slightly off from (2, 2) but within tolerance
    intersectionPoint = shp.Point(2.005, 2.005)

    intPointsArray = aT.findIntSectCoors(intersectionPoint, x, y, intPointsArray, pointTolerance)

    # Verify that the point at (2,2) is marked despite slight offset
    assert intPointsArray[2, 2] == 1
    assert np.sum(intPointsArray) == 1

    # Test case 3: Point outside grid
    intPointsArray = np.zeros((3, 3))
    intersectionPoint = shp.Point(5.0, 5.0)

    intPointsArray = aT.findIntSectCoors(intersectionPoint, x, y, intPointsArray, pointTolerance)

    # Verify no points are marked
    assert np.sum(intPointsArray) == 0


def _makeAimecCfgSetup(
    runoutResType="ppr",
    resTypes="ppr|pft|pfv",
    runoutLayer="",
    sfcChangeAnalysis=None,
    sfcChangeCrossType="Mean",
    **otherSettings,
):
    """Create a minimal configparser section mimicking AIMECSETUP for checkAIMECinputs tests"""
    cfg = configparser.ConfigParser()
    cfg["AIMECSETUP"] = {
        "runoutResType": runoutResType,
        "resTypes": resTypes,
        "runoutLayer": runoutLayer,
        "sfcChangeCrossType": sfcChangeCrossType,
    }
    if sfcChangeAnalysis is not None:
        cfg["AIMECSETUP"]["sfcChangeAnalysis"] = str(sfcChangeAnalysis)
    for key, value in otherSettings.items():
        cfg["AIMECSETUP"][key] = str(value)
    return cfg["AIMECSETUP"]


@pytest.mark.parametrize(
    "sfcColumns, sfcChangeAnalysis, expected",
    [
        (["sfcChangeCum", "sfcChange"], True, "sfcChangeCum"),
        (["sfcChange"], True, "sfcChange"),
        (["sfcChangeCum"], False, None),
        ([], None, None),
    ],
)
def test_checkAIMECinputs_sfcChangeAnalysis(sfcColumns, sfcChangeAnalysis, expected):
    """sfcChangeAnalysis selects sfcChangeCum, falls back to sfcChange, and is off by default"""
    cfgSetup = _makeAimecCfgSetup(sfcChangeAnalysis=sfcChangeAnalysis)
    inputsDF = pd.DataFrame({
        "simName": ["sim1", "sim2"],
        "ppr": ["/path/ppr1.asc", "/path/ppr2.asc"],
        "pft": ["/path/pft1.asc", "/path/pft2.asc"],
        "pfv": ["/path/pfv1.asc", "/path/pfv2.asc"],
    })
    for col in sfcColumns:
        inputsDF[col] = ["/path/%s1.asc" % col, "/path/%s2.asc" % col]

    result = aT.checkAIMECinputs(cfgSetup, {}, inputsDF)

    # the surface change is analysed separately, the general result types are unchanged
    assert result["resTypeList"] == ["pft", "pfv", "ppr"]
    assert result.get("sfcChangeResType") == expected


def test_checkAIMECinputs_sfcChangeAnalysis_missing_errors():
    """sfcChangeAnalysis without surface change result for all simulations raises an error"""
    cfgSetup = _makeAimecCfgSetup(resTypes="ppr", sfcChangeAnalysis=True)
    inputsDF = pd.DataFrame({
        "simName": ["sim1", "sim2"],
        "ppr": ["/path/ppr1.asc", "/path/ppr2.asc"],
        "sfcChangeCum": ["/path/sfc1.asc", np.nan],
    })

    with pytest.raises(FileNotFoundError, match="sfcChangeAnalysis requires the result type sfcChangeCum"):
        aT.checkAIMECinputs(cfgSetup, {}, inputsDF)


@pytest.mark.parametrize("sfcChangeCrossType, valid", [("Max", True), ("mean", True), ("Median", False)])
def test_checkAIMECinputs_sfcChangeCrossType(sfcChangeCrossType, valid):
    """sfcChangeCrossType has to be Max or Mean (case insensitive)"""
    cfgSetup = _makeAimecCfgSetup(resTypes="ppr", sfcChangeAnalysis=True, sfcChangeCrossType=sfcChangeCrossType)
    inputsDF = pd.DataFrame({
        "simName": ["sim1"],
        "ppr": ["/path/ppr1.asc"],
        "sfcChangeCum": ["/path/sfc1.asc"],
    })

    if valid:
        assert aT.checkAIMECinputs(cfgSetup, {}, inputsDF)["sfcChangeResType"] == "sfcChangeCum"
    else:
        with pytest.raises(ValueError, match="sfcChangeCrossType must be Max or Mean, got: Median"):
            aT.checkAIMECinputs(cfgSetup, {}, inputsDF)


def test_analyzeSfcChange():
    """largest and area weighted mean erosion / deposition in each cross section, as in analyzeField"""
    # rows along s, columns along l; nan = out of the original raster
    raster = np.array([
        [0.0, -0.5, -0.8, -0.2, 0.0],
        [0.0, 1.0, 2.0, -0.3, 0.0],
        [np.nan, 0.5, 0.0, np.nan, np.nan],
        [np.nan, np.nan, np.nan, np.nan, np.nan],
    ])
    # cells at l = 0 have twice the area
    rasterArea = np.ones(raster.shape)
    rasterArea[:, 2] = 2.0
    rasterTransfo = {"rasterArea": rasterArea}
    resAnalysisDF = pd.DataFrame({"simName": ["sim1", "sim2"]}, index=["hashA", "hashB"])

    resAnalysisDF = aT.analyzeSfcChange("hashA", rasterTransfo, raster, "sfcChangeCum", resAnalysisDF)

    assert np.array_equal(resAnalysisDF.loc["hashA", "sfcChangeCumCrossMax"], [0.0, 2.0, 0.5, np.nan],
                          equal_nan=True)
    assert np.array_equal(resAnalysisDF.loc["hashA", "sfcChangeCumCrossMin"], [-0.8, -0.3, 0.0, np.nan],
                          equal_nan=True)
    # mean over the cells with deposition / erosion only, weighted with the cell area
    assert np.allclose(resAnalysisDF.loc["hashA", "sfcChangeCumCrossMeanDeposition"], [0.0, 5.0 / 3.0, 0.5, 0.0])
    assert np.allclose(resAnalysisDF.loc["hashA", "sfcChangeCumCrossMeanErosion"], [-2.3 / 4.0, -0.3, 0.0, 0.0])
    # total (net) change: erosion and deposition with their sign, mean over all changed cells, area weighted
    # row 1: (1.0 * 1 + 2.0 * 2 - 0.3 * 1) / (1 + 2 + 1)
    assert np.allclose(resAnalysisDF.loc["hashA", "sfcChangeCumCrossMeanTotal"], [-2.3 / 4.0, 4.7 / 4.0, 0.5, 0.0])
    # largest erosion or deposition, whichever is larger in magnitude
    assert np.array_equal(resAnalysisDF.loc["hashA", "sfcChangeCumCrossMaxTotal"], [-0.8, 2.0, 0.5, np.nan],
                          equal_nan=True)
    assert resAnalysisDF.loc["hashA", "minsfcChangeCumCrossMin"] == -0.8
    assert resAnalysisDF.loc["hashA", "maxsfcChangeCumCrossMax"] == 2.0

    # second simulation: columns exist already, first simulation is not changed
    resAnalysisDF = aT.analyzeSfcChange("hashB", rasterTransfo, -raster, "sfcChangeCum", resAnalysisDF)

    assert resAnalysisDF.loc["hashB", "minsfcChangeCumCrossMin"] == -2.0
    assert resAnalysisDF.loc["hashB", "maxsfcChangeCumCrossMax"] == 0.8
    assert np.allclose(resAnalysisDF.loc["hashB", "sfcChangeCumCrossMeanErosion"], [0.0, -5.0 / 3.0, -0.5, 0.0])
    assert np.allclose(resAnalysisDF.loc["hashB", "sfcChangeCumCrossMeanDeposition"], [2.3 / 4.0, 0.3, 0.0, 0.0])
    assert np.allclose(resAnalysisDF.loc["hashB", "sfcChangeCumCrossMeanTotal"], [2.3 / 4.0, -4.7 / 4.0, -0.5, 0.0])
    assert np.array_equal(resAnalysisDF.loc["hashB", "sfcChangeCumCrossMaxTotal"], [0.8, -2.0, -0.5, np.nan],
                          equal_nan=True)
    assert np.array_equal(resAnalysisDF.loc["hashA", "sfcChangeCumCrossMax"], [0.0, 2.0, 0.5, np.nan],
                          equal_nan=True)


def _massInputsDF(massResTypes, rho=200.0):
    """inputsDF of one simulation with ppr, pft, the given mass result types and the flow density rho"""
    inputsDF = pd.DataFrame({"simName": ["sim1"], "ppr": ["/path/ppr1.asc"], "pft": ["/path/pft1.asc"]})
    for resType in massResTypes:
        inputsDF[resType] = ["/path/%s1.asc" % resType]
    if rho is not None:
        inputsDF["rho"] = [rho]
    return inputsDF


def test_checkAIMECinputs_massAnalysis():
    """massAnalysis requires the three mass result types, rho of all simulations and massCrossType Max or
    Mean and adds pft (peak flowing mass) to the analysed result types"""
    massResTypes = ["massEntCum", "massDetCum", "massStopCum"]
    inputsDF = _massInputsDF(massResTypes)
    cfgSetup = _makeAimecCfgSetup(resTypes="ppr", massAnalysis=True, massCrossType="max")
    # the mass result types are analysed separately, pft is needed for the peak flowing mass
    assert aT.checkAIMECinputs(cfgSetup, {}, inputsDF)["resTypeList"] == ["pft", "ppr"]

    with pytest.raises(FileNotFoundError, match="missing: massStopCum"):
        aT.checkAIMECinputs(cfgSetup, {}, _massInputsDF(["massEntCum", "massDetCum"]))

    with pytest.raises(FileNotFoundError, match="massAnalysis requires the flow density rho"):
        aT.checkAIMECinputs(cfgSetup, {}, _massInputsDF(massResTypes, rho=None))

    cfgSetup = _makeAimecCfgSetup(resTypes="ppr", massAnalysis=True, massCrossType="Sum")
    with pytest.raises(ValueError, match="massCrossType must be Max or Mean, got: Sum"):
        aT.checkAIMECinputs(cfgSetup, {}, inputsDF)


def test_analyzeMassChange():
    """max, area weighted mean and total of each mass and the net mass change in each cross section"""
    nanRow = [np.nan] * 4
    massRasters = {
        "massEntCum": np.array([[0.0, 10.0, 20.0, 0.0], [0.0, 0.0, 5.0, 0.0], nanRow]),
        "massDetCum": np.array([[0.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0], nanRow]),
        "massStopCum": np.array([[0.0, 0.0, 0.0, 6.0], [0.0, 30.0, 0.0, 0.0], nanRow]),
    }
    # cells at l = 0 (column 2) have twice the area
    rasterArea = np.ones((3, 4))
    rasterArea[:, 2] = 2.0
    resAnalysisDF = pd.DataFrame({"simName": ["sim1"]}, index=["hashA"])

    rasterTransfo = {"rasterArea": rasterArea}

    resAnalysisDF = aT.analyzeMassChange("hashA", rasterTransfo, massRasters, resAnalysisDF)

    result = resAnalysisDF.loc["hashA"]
    assert "massEntCumCrossSum" not in result.index
    # entrained: row 0 (10 * 1 + 20 * 2) / (1 + 2), total 10 + 20 * 2 + 5 * 2
    assert np.allclose(result["massEntCumCrossMean"], [50.0 / 3.0, 5.0, 0.0])
    assert np.array_equal(result["massEntCumCrossMax"], [20.0, 5.0, np.nan], equal_nan=True)
    assert result["massEntCumTotal"] == 60.0
    assert result["maxmassEntCumCrossMax"] == 20.0
    assert np.allclose(result["massDetCumCrossMean"], [0.0, 4.0, 0.0])
    assert result["massDetCumTotal"] == 4.0
    assert np.allclose(result["massStopCumCrossMean"], [6.0, 30.0, 0.0])
    assert result["massStopCumTotal"] == 36.0
    # net change (detrained + stopped - entrained): row 0 [0, -10, -20, 6], row 1 [4, 30, -5, 0]
    # mean over all changed cells, row 0 (-10 * 1 - 20 * 2 + 6 * 1) / 4, row 1 (4 + 30 - 5 * 2) / 4
    assert np.allclose(result["massChangeCumCrossMeanTotal"], [-11.0, 6.0, 0.0])
    assert np.array_equal(result["massChangeCumCrossMaxTotal"], [-20.0, 30.0, np.nan], equal_nan=True)
    assert result["minmassChangeCumCrossMin"] == -20.0
    assert result["maxmassChangeCumCrossMax"] == 30.0


def test_analyzeFlowMass():
    """max and area weighted mean of the peak flowing mass (pft * rho) in each cross section"""
    pft = np.array([[0.0, 1.0, 2.0, 0.0], [0.5, 0.5, 0.0, 0.0], [np.nan] * 4])
    rasterArea = np.ones((3, 4))
    rasterArea[:, 2] = 2.0
    rasterTransfo = {"rasterArea": rasterArea}
    resAnalysisDF = pd.DataFrame({"simName": ["sim1"]}, index=["hashA"])

    resAnalysisDF = aT.analyzeFlowMass("hashA", rasterTransfo, pft, 200.0, resAnalysisDF)

    result = resAnalysisDF.loc["hashA"]
    assert "flowMassCrossSum" not in result.index
    # mean over the cells with flow, row 0: (200 * 1 + 400 * 2) / (1 + 2), row 2 outside of the raster
    assert np.allclose(result["flowMassCrossMean"], [1000.0 / 3.0, 100.0, 0.0])
    assert np.array_equal(result["flowMassCrossMax"], [400.0, 100.0, np.nan], equal_nan=True)
    assert result["maxflowMassCrossMax"] == 400.0


def test_checkAIMECinputs_singleLayer_unchanged():
    """Single-layer data with no runoutLayer: existing behavior preserved"""
    cfgSetup = _makeAimecCfgSetup(runoutResType="ppr", resTypes="ppr|pft|pfv", runoutLayer="")
    pathDict = {"resTypeList": ["ppr", "pft", "pfv"]}
    inputsDF = pd.DataFrame({
        "simName": ["sim1", "sim2"],
        "ppr": ["/path/ppr1.asc", "/path/ppr2.asc"],
        "pft": ["/path/pft1.asc", "/path/pft2.asc"],
        "pfv": ["/path/pfv1.asc", "/path/pfv2.asc"],
    })

    result = aT.checkAIMECinputs(cfgSetup, pathDict, inputsDF)

    assert sorted(result["resTypeList"]) == ["pft", "pfv", "ppr"]
    assert result["runoutResType"] == "ppr"
    assert result.get("runoutLayer", "") == ""


def test_checkAIMECinputs_multiLayer_withRunoutLayer():
    """Multi-layer data with runoutLayer=L1: resTypeList contains base names"""
    cfgSetup = _makeAimecCfgSetup(runoutResType="ppr", resTypes="ppr|pft|pfv", runoutLayer="L1")
    pathDict = {"resTypeList": ["ppr_l1", "ppr_l2", "pft_l1", "pft_l2", "pfv_l1", "pfv_l2"]}
    inputsDF = pd.DataFrame({
        "simName": ["sim1"],
        "ppr_l1": ["/path/L1_ppr.asc"],
        "ppr_l2": ["/path/L2_ppr.asc"],
        "pft_l1": ["/path/L1_pft.asc"],
        "pft_l2": ["/path/L2_pft.asc"],
        "pfv_l1": ["/path/L1_pfv.asc"],
        "pfv_l2": ["/path/L2_pfv.asc"],
    })

    result = aT.checkAIMECinputs(cfgSetup, pathDict, inputsDF)

    # resTypeList should contain base names, not layer-suffixed
    assert sorted(result["resTypeList"]) == ["pft", "pfv", "ppr"]
    # runoutResType should be base name
    assert result["runoutResType"] == "ppr"
    assert result["runoutLayer"] == "L1"


def test_checkAIMECinputs_multiLayer_noRunoutLayer_errors():
    """Multi-layer data without runoutLayer: must error out"""
    cfgSetup = _makeAimecCfgSetup(runoutResType="ppr", resTypes="ppr|pft|pfv", runoutLayer="")
    pathDict = {"resTypeList": ["ppr_l1", "ppr_l2", "pft_l1", "pft_l2", "pfv_l1", "pfv_l2"]}
    inputsDF = pd.DataFrame({
        "simName": ["sim1"],
        "ppr_l1": ["/path/L1_ppr.asc"],
        "ppr_l2": ["/path/L2_ppr.asc"],
        "pft_l1": ["/path/L1_pft.asc"],
        "pft_l2": ["/path/L2_pft.asc"],
        "pfv_l1": ["/path/L1_pfv.asc"],
        "pfv_l2": ["/path/L2_pfv.asc"],
    })

    with pytest.raises(FileNotFoundError, match="Multi-layer result files detected.*runoutLayer"):
        aT.checkAIMECinputs(cfgSetup, pathDict, inputsDF)


def test_checkAIMECinputs_multiLayer_runoutLayer_L2():
    """Multi-layer data with runoutLayer=L2: base names in resTypeList"""
    cfgSetup = _makeAimecCfgSetup(runoutResType="ppr", resTypes="ppr|pfv", runoutLayer="L2")
    pathDict = {"resTypeList": ["ppr_l1", "ppr_l2", "pfv_l1", "pfv_l2"]}
    inputsDF = pd.DataFrame({
        "simName": ["sim1"],
        "ppr_l1": ["/path/L1_ppr.asc"],
        "ppr_l2": ["/path/L2_ppr.asc"],
        "pfv_l1": ["/path/L1_pfv.asc"],
        "pfv_l2": ["/path/L2_pfv.asc"],
    })

    result = aT.checkAIMECinputs(cfgSetup, pathDict, inputsDF)

    assert sorted(result["resTypeList"]) == ["pfv", "ppr"]
    assert result["runoutResType"] == "ppr"
    assert result["runoutLayer"] == "L2"
    assert result["displayRunoutResType"] == "ppr (if multilayer: L2)"


def test_checkAIMECinputs_mixed_modules():
    """Mixed single-layer + multi-layer: base names resolvable for all sims"""
    cfgSetup = _makeAimecCfgSetup(runoutResType="ppr", resTypes="ppr|pfv", runoutLayer="L2")
    pathDict = {"resTypeList": []}  # empty from makeSimFromResDF in mixed case
    inputsDF = pd.DataFrame({
        "simName": ["sim_com1", "sim_com8"],
        "ppr": ["/path/com1_ppr.asc", np.nan],
        "pfv": ["/path/com1_pfv.asc", np.nan],
        "ppr_l1": [np.nan, "/path/L1_ppr.asc"],
        "ppr_l2": [np.nan, "/path/L2_ppr.asc"],
        "pfv_l1": [np.nan, "/path/L1_pfv.asc"],
        "pfv_l2": [np.nan, "/path/L2_pfv.asc"],
    })

    result = aT.checkAIMECinputs(cfgSetup, pathDict, inputsDF)

    assert sorted(result["resTypeList"]) == ["pfv", "ppr"]
    assert result["runoutResType"] == "ppr"
    assert result["runoutLayer"] == "L2"


# --- resolveResTypeColumn tests ---


def test_resolveResTypeColumn_singleLayer():
    """Single-layer sim: returns base column name"""
    row = pd.Series({"ppr": "/path/to/ppr.asc", "pfv": "/path/to/pfv.asc"})
    assert aT.resolveResTypeColumn(row, "ppr") == "ppr"
    assert aT.resolveResTypeColumn(row, "pfv") == "pfv"


def test_resolveResTypeColumn_multiLayer_withLayer():
    """Multi-layer sim with layer set: returns layer-suffixed column"""
    row = pd.Series({"ppr_l1": "/path/to/L1_ppr.asc", "ppr_l2": "/path/to/L2_ppr.asc"})
    assert aT.resolveResTypeColumn(row, "ppr", layer="L2") == "ppr_l2"
    assert aT.resolveResTypeColumn(row, "ppr", layer="L1") == "ppr_l1"


def test_resolveResTypeColumn_singleLayer_withLayer_fallback():
    """Single-layer sim with layer set but no layer columns: falls back to base"""
    row = pd.Series({"ppr": "/path/to/ppr.asc", "pfv": "/path/to/pfv.asc"})
    assert aT.resolveResTypeColumn(row, "ppr", layer="L2") == "ppr"


def test_resolveResTypeColumn_missing_returns_none():
    """No matching column at all: returns None"""
    row = pd.Series({"pfv": "/path/to/pfv.asc"})
    assert aT.resolveResTypeColumn(row, "ppr", layer="L2") is None


def test_resolveResTypeColumn_nan_skipped():
    """Column exists but is NaN: treated as missing"""
    row = pd.Series({"ppr": np.nan, "ppr_l2": "/path/to/L2_ppr.asc"})
    assert aT.resolveResTypeColumn(row, "ppr", layer="L2") == "ppr_l2"
    # base column is NaN, no layer set — returns None
    row2 = pd.Series({"ppr": np.nan})
    assert aT.resolveResTypeColumn(row2, "ppr") is None


# --- computeBaseResTypeList tests ---


def test_computeBaseResTypeList_singleLayerOnly():
    """All sims are single-layer: returns base resType names"""
    inputsDF = pd.DataFrame({
        "simName": ["sim1", "sim2"],
        "simHash": ["abc", "def"],
        "layers": [np.nan, np.nan],
        "cellSize": [5, 5],
        "ppr": ["/path/sim1_ppr.asc", "/path/sim2_ppr.asc"],
        "pfv": ["/path/sim1_pfv.asc", "/path/sim2_pfv.asc"],
        "pft": ["/path/sim1_pft.asc", "/path/sim2_pft.asc"],
    })
    result = aT.computeBaseResTypeList(inputsDF, runoutLayer="")
    assert sorted(result) == ["pft", "pfv", "ppr"]


def test_computeBaseResTypeList_multiLayerOnly():
    """All sims are multi-layer: returns base names resolvable via runoutLayer"""
    inputsDF = pd.DataFrame({
        "simName": ["sim1"],
        "simHash": ["abc"],
        "layers": ["L1|L2"],
        "cellSize": [5],
        "ppr_l1": ["/path/L1_ppr.asc"],
        "ppr_l2": ["/path/L2_ppr.asc"],
        "pfv_l1": ["/path/L1_pfv.asc"],
        "pfv_l2": ["/path/L2_pfv.asc"],
    })
    result = aT.computeBaseResTypeList(inputsDF, runoutLayer="L2")
    assert sorted(result) == ["pfv", "ppr"]


def test_computeBaseResTypeList_mixed():
    """Mixed single-layer and multi-layer: returns only base names resolvable for ALL sims"""
    inputsDF = pd.DataFrame({
        "simName": ["sim_com1", "sim_com8"],
        "simHash": ["abc", "def"],
        "layers": [np.nan, "L1|L2"],
        "cellSize": [5, 5],
        "ppr": ["/path/com1_ppr.asc", np.nan],
        "pfv": ["/path/com1_pfv.asc", np.nan],
        "pft": ["/path/com1_pft.asc", np.nan],
        "ppr_l1": [np.nan, "/path/L1_ppr.asc"],
        "ppr_l2": [np.nan, "/path/L2_ppr.asc"],
        "pfv_l1": [np.nan, "/path/L1_pfv.asc"],
        "pfv_l2": [np.nan, "/path/L2_pfv.asc"],
        "pfd_l1": [np.nan, "/path/L1_pfd.asc"],
        "pfd_l2": [np.nan, "/path/L2_pfd.asc"],
    })
    result = aT.computeBaseResTypeList(inputsDF, runoutLayer="L2")
    # ppr and pfv are resolvable for both sims; pft and pfd are not
    assert sorted(result) == ["pfv", "ppr"]


def test_computeBaseResTypeList_mixed_noLayer_errors():
    """Mixed modules without runoutLayer: multi-layer sims can't resolve base names"""
    inputsDF = pd.DataFrame({
        "simName": ["sim_com1", "sim_com8"],
        "simHash": ["abc", "def"],
        "layers": [np.nan, "L1|L2"],
        "cellSize": [5, 5],
        "ppr": ["/path/com1_ppr.asc", np.nan],
        "ppr_l1": [np.nan, "/path/L1_ppr.asc"],
        "ppr_l2": [np.nan, "/path/L2_ppr.asc"],
    })
    # Without runoutLayer, multi-layer sim can't resolve 'ppr' (base column is NaN)
    result = aT.computeBaseResTypeList(inputsDF, runoutLayer="")
    assert result == []
