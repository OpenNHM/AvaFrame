""""""

import numpy as np
import math
import configparser
import pathlib
import pytest
import matplotlib.tri as tri

# Local imports
import avaframe.com1DFA.DFAfunctionsCython as DFAfunC
import avaframe.com1DFA.DFAtools as DFAtls
import avaframe.com1DFA.DFAToolsCython as DFAtlsC
import avaframe.in3Utils.geoTrans as geoTrans
import avaframe.in3Utils.cfgUtils as cfgUtils
from avaframe.com1DFA import com1DFA


def test_getNeighborsC(capfd):
    """Test the grid search/particle location method"""
    header = {}
    header["ncols"] = 5
    header["nrows"] = 6
    header["cellsize"] = 1
    dem = {}
    dem["header"] = header
    dem["headerNeighbourGrid"] = header
    particles = {}
    particles["nPart"] = 18
    particles["x"] = np.array([1.6, 0.4, 1, 2, 1, 2, 0, 1, 0, 2, 0, 2, 1, 2, 3, 3, 4, 0], dtype=np.float64)
    particles["y"] = np.array([2.6, 1.4, 0, 1, 3, 3, 2, 1, 0, 0, 3, 2, 2, 1, 1, 4, 5, 5], dtype=np.float64)
    particles["z"] = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    particles["m"] = particles["z"]
    atol = 1e-10
    indPCell = np.array(
        [
            0.0,  # always an extra zero at the begining
            1,  # found 1 particle
            2,  # found 1 particle
            3,  # found 1 particle
            3,  # nothing happens
            3,  # nothing happens
            4,  # found 1 particle
            5,  # found 1 particle
            7,  # found 2 particles
            8,  # found 1 particle
            8,  # nothing happens
            9,  # found 1 particle
            10,  # found 1 particle
            11,  # found 1 particles
            11,
            11,  # nothing happens
            12,  # found 1 particle
            13,  # found 1 particle
            15,  # found 2 particle
            15,
            15,
            15,
            15,
            15,  # nothing happens
            16,  # found 1 particle
            16,  # nothing happens
            17,  # found 1 particle
            17,
            17,
            17,  # nothing happens
            18,
        ],
        dtype=np.float64,
    )  # found 1 particle
    pInC = np.array([8, 2, 9, 1, 7, 13, 3, 14, 6, 12, 11, 10, 4, 5, 0, 15, 17, 16], dtype=np.int64)

    particles = DFAfunC.getNeighborsC(particles, dem)
    #    print(particles['inCellDEM'])
    #    print(particles['indPartInCell'])
    #    print(particles['partInCell'])
    assert np.allclose(particles["indPartInCell"], indPCell, atol=atol)
    assert np.allclose(particles["partInCell"], pInC, atol=atol)


def test_computeEntMassAndForce(capfd):
    """Test the computeEntMassAndForce function"""
    dt = 0.1
    entrMassCell = 0
    areaPart = 1
    uMag = 10
    tau = 1000
    entEroEnergy = 5000
    rhoEnt = 100
    dm, areaEntrPart = DFAfunC.computeEntMassAndForce(
        dt, entrMassCell, areaPart, uMag, tau, entEroEnergy, rhoEnt
    )
    #    print(dm, areaEntrPart)
    assert dm == 0
    assert areaEntrPart == 0

    entrMassCell = 200
    entEroEnergy = 0
    dm, areaEntrPart = DFAfunC.computeEntMassAndForce(
        dt, entrMassCell, areaPart, uMag, tau, entEroEnergy, rhoEnt
    )
    #    print(dm, areaEntrPart)
    assert dm == 200
    assert areaEntrPart == 2

    entEroEnergy = 5000
    dm, areaEntrPart = DFAfunC.computeEntMassAndForce(
        dt, entrMassCell, areaPart, uMag, tau, entEroEnergy, rhoEnt
    )
    #    print(dm, areaEntrPart)
    assert dm == 0.2
    assert areaEntrPart == 1


def test_computeEntMassAndForceTjem():
    """Test the computeEntMassAndForceTjem function"""
    dt = 0.1
    areaPart = 1
    uMag = 10
    bedShearStrength = 500
    velMagMin = 1e-3

    # no entrainable mass
    dm, areaEntrPart, tau = DFAfunC.computeEntMassAndForceTjem(
        dt, 0, areaPart, uMag, 1000, bedShearStrength, velMagMin
    )
    assert dm == 0
    assert areaEntrPart == 0
    assert tau == 1000

    # tau above shear strength: entrainment and tau limited to shear strength
    dm, areaEntrPart, tau = DFAfunC.computeEntMassAndForceTjem(
        dt, 200, areaPart, uMag, 1000, bedShearStrength, velMagMin
    )
    assert dm == pytest.approx(5.0)
    assert areaEntrPart == 1
    assert tau == bedShearStrength

    # tau below shear strength: no entrainment, tau unchanged
    dm, areaEntrPart, tau = DFAfunC.computeEntMassAndForceTjem(
        dt, 200, areaPart, uMag, 400, bedShearStrength, velMagMin
    )
    assert dm == 0
    assert tau == 400

    # resting particle: no division by 0, no entrainment
    dm, areaEntrPart, tau = DFAfunC.computeEntMassAndForceTjem(
        dt, 200, areaPart, 0, 1000, bedShearStrength, velMagMin
    )
    assert dm == 0
    assert areaEntrPart == 0
    assert tau == 1000

    # entrained mass is capped by the mass available under the particle
    dm, areaEntrPart, tau = DFAfunC.computeEntMassAndForceTjem(
        dt, 1, areaPart, uMag, 1000, bedShearStrength, velMagMin
    )
    assert dm == pytest.approx(1.0)


def test_computeDetMass(capfd):
    """Test the computeDetMass function"""
    dt = 0.1
    detCell = 0
    areaPart = 1
    uMag = 10
    dmDet = DFAfunC.computeDetMass(dt, detCell, areaPart, uMag)
    assert dmDet == 0

    detCell = 10
    dmDet = DFAfunC.computeDetMass(dt, detCell, areaPart, uMag)
    assert dmDet == -0.1


def test_computeResForce(capfd):
    """Test the computeResForce function"""

    areaPart = 1
    rho = 200
    cResCell = 1
    uMag = 10
    explicitFriction = 0
    # cRes
    resistanceType = 1
    cResPart = DFAfunC.computeResForce(areaPart, rho, cResCell, uMag, explicitFriction, resistanceType)
    print(cResPart)
    assert cResPart == -2000

    explicitFriction = 1
    cResPart = DFAfunC.computeResForce(areaPart, rho, cResCell, uMag, explicitFriction, resistanceType)
    print(cResPart)
    assert cResPart == -20000


def test_account4FrictionForce(capfd):
    """Test the account4FrictionForce function"""
    uxNew = 10
    uyNew = 0
    uzNew = 0
    m = 10
    dt = 0.1
    forceFrict = 100
    uMag = 10
    explicitFriction = 0
    uxNew, uyNew, uzNew, dtStop = DFAfunC.account4FrictionForce(
        uxNew, uyNew, uzNew, m, dt, forceFrict, uMag, explicitFriction
    )
    #    print(uxNew, uyNew, uzNew, dtStop)
    assert dtStop == 0.1
    assert uxNew == 5

    uxNew = 10
    uyNew = 0
    uzNew = 0
    explicitFriction = 1
    m = 0.5
    uxNew, uyNew, uzNew, dtStop = DFAfunC.account4FrictionForce(
        uxNew, uyNew, uzNew, m, dt, forceFrict, uMag, explicitFriction
    )
    #    print(uxNew, uyNew, uzNew, dtStop)
    #    print(dt*forceFrict/m)
    assert dtStop == 0.05
    assert uxNew == 0

    uxNew = 10
    uyNew = 0
    uzNew = 0
    m = 10
    uxNew, uyNew, uzNew, dtStop = DFAfunC.account4FrictionForce(
        uxNew, uyNew, uzNew, m, dt, forceFrict, uMag, explicitFriction
    )
    #    print(uxNew, uyNew, uzNew, dtStop)
    #    print(dt*forceFrict/m)
    assert dtStop == 0.1
    assert uxNew == 9.0


def test_updatePositionC():
    """test updating the position of particles"""

    # TODO: make test also if velocity in z not zero!! - so to test also when reprojecting onto surface

    # setup required input
    cfg = configparser.ConfigParser()
    cfg["GENERAL"] = {
        "stopCrit": "0.01",
        "stopCritIni": "0.1",
        "stopCritIniSmall": "1.001",
        "stopCritType": "kinEnergy",
        "uFlowingThreshold": "0.1",
        "gravAcc": "9.81",
        "velMagMin": "1.e-6",
        "rho": "100.",
        "interpOption": "2",
        "adaptSfcEntrainment": "0",
        "explicitFriction": "0",
        "centeredPosition": "1",
        "reprojMethodPosition": "2",
        "reprojectionIterations": "5",
        "thresholdProjection": "0.001",
        "dissDam": "1",
        "snowSlide": "1",
        "wetSnow": "1",
        "adaptSfcStopped": "0",
        "adaptSfcDetrainment": "0",
        "adaptSfcEntrainment": "0",
    }

    particles = {
        "dt": 1.0,
        "m": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "idFixed": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXY": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYCor": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "x": np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
        "y": np.asarray([2.0, 3.0, 4.0], dtype=np.float64),
        "z": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ux": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uy": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uz": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "uAcc": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "kineticEne": 0.0,
        "peakKinEne": 0.0,
        "peakForceSPH": 0.0,
        "forceSPHIni": 0.0,
        "nPart": 3,
        "peakMassFlowing": 0.0,
        "iterate": True,
        "totalEnthalpy": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "velocityMag": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "h": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ID": np.array([0, 1, 2], dtype=np.int64),
        "stoppedParticles": {},
        "indXDEM": np.array([0], dtype=np.int32),
        "indYDEM": np.array([0], dtype=np.int32),
    }
    particles["potentialEne"] = np.sum(9.81 * particles["z"] * particles["m"])

    demHeader = {}
    demHeader["xllcenter"] = 0.0
    demHeader["yllcenter"] = 0.0
    demHeader["cellsize"] = 5.0
    demHeader["nodata_value"] = -9999
    demHeader["nrows"] = 10
    demHeader["ncols"] = 10
    dem = {"header": demHeader}
    dem["rasterData"] = np.ones((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    dem["outOfDEM"] = np.zeros((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64).flatten()
    dem["Nx"] = np.zeros((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    dem["Ny"] = np.zeros((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    dem["Nz"] = np.ones((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)

    force = {
        "forceZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceFrict": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "dM": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "dMDet": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceX": np.asarray([50.0, 50.0, 50.0], dtype=np.float64),
        "forceY": np.asarray([50.0, 50.0, 50.0], dtype=np.float64),
        "forceSPHX": np.asarray([50.0, 50.0, 50.0], dtype=np.float64),
        "forceSPHY": np.asarray([50.0, 50.0, 50.0], dtype=np.float64),
        "forceSPHZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
    }
    fields = {"FT": np.zeros((2, 2))}
    # crete a dummy dict (needed so that cython runs)
    wallLineDict = {
        "dam": 0,
        "nIterDam": 1,
        "cellsCrossed": np.zeros((dem["header"]["ncols"] * dem["header"]["nrows"]), dtype=np.int64),
    }
    for key in [
        "x",
        "y",
        "z",
        "xCrown",
        "yCrown",
        "zCrown",
        "xTangent",
        "yTangent",
        "zTangent",
    ]:
        wallLineDict[key] = np.ones((1)) * 1.0
    for key in ["nPoints", "height", "slope", "restitutionCoefficient"]:
        wallLineDict[key] = 0
    dem["damLine"] = wallLineDict
    typeStop = 0

    # kinetic energy new
    kinEneNew = 0.0
    potEneNew = 0.0
    for k in range(3):
        kinEneNew = kinEneNew + particles["m"][k] * np.sqrt(5.5**2 + 5.5**2 + 0**2) ** 2 * 0.5
        potEneNew = potEneNew + particles["m"][k] * 9.81 + 0.0

    particles = DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=typeStop)
    uAcc = (np.sqrt(5.5**2 + 5.5**2 + 0.0) - np.sqrt(1.0**2 + 1.0**2 + 0.0)) / 1.0
    velocityMag = np.asarray(
        [
            np.sqrt((5.5**2) + (5.5**2)),
            np.sqrt((5.5**2) + (5.5**2)),
            np.sqrt((5.5**2) + (5.5**2)),
        ]
    )

    assert np.array_equal(particles["m"], np.asarray([10.0, 10.0, 10.0]))
    assert np.array_equal(particles["x"], np.array([3.25, 4.25, 5.25]))
    assert np.array_equal(particles["y"], np.asarray([5.25, 6.25, 7.25]))
    assert np.array_equal(particles["z"], np.asarray([1.0, 1.0, 1.0]))
    assert np.allclose(particles["ux"], np.asarray([5.5, 5.5, 5.5]), atol=1.0e-4)
    assert np.allclose(particles["uy"], np.asarray([5.5, 5.5, 5.5]), atol=1.0e-4)
    assert np.allclose(particles["uAcc"], np.asarray([uAcc, uAcc, uAcc]), atol=1.0e-4)
    assert np.allclose(particles["velocityMag"], velocityMag, atol=1.0e-4)
    assert np.array_equal(particles["uz"], np.asarray([0.0, 0.0, 0.0]))
    assert particles["massEntrained"] == 0.0
    assert particles["massDetrained"] == 0.0
    assert particles["nPart"] == 3
    assert (kinEneNew - 1.0e-4) < particles["kineticEne"] < (kinEneNew + 1.0e-4)
    assert (potEneNew - 1.0e-4) < particles["potentialEne"] < (potEneNew + 1.0e-4)
    assert particles["iterate"] == True

    particles = {
        "dt": 1.0,
        "m": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "idFixed": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXY": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYCor": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "x": np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
        "y": np.asarray([2.0, 3.0, 4.0], dtype=np.float64),
        "z": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ux": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uy": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uz": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "uAcc": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "kineticEne": 0.0,
        "peakKinEne": 100000.0,
        "peakForceSPH": 0.0,
        "forceSPHIni": 0.0,
        "nPart": 3,
        "velocityMag": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "peakMassFlowing": 0.0,
        "iterate": True,
        "totalEnthalpy": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "h": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ID": np.array([0, 1, 2], dtype=np.int64),
        "stoppedParticles": {},
        "indXDEM": np.array([0], dtype=np.int32),
        "indYDEM": np.array([0], dtype=np.int32),
    }
    particles["potentialEne"] = np.sum(9.81 * particles["z"] * particles["m"])

    # call function to be tested
    particles = DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=typeStop)

    assert np.array_equal(particles["m"], np.asarray([10.0, 10.0, 10.0]))
    assert np.array_equal(particles["x"], np.array([3.25, 4.25, 5.25]))
    assert np.array_equal(particles["y"], np.asarray([5.25, 6.25, 7.25]))
    assert np.array_equal(particles["z"], np.asarray([1.0, 1.0, 1.0]))
    assert np.allclose(particles["ux"], np.asarray([5.5, 5.5, 5.5]), atol=1.0e-4)
    assert np.allclose(particles["uy"], np.asarray([5.5, 5.5, 5.5]), atol=1.0e-4)
    assert np.allclose(particles["uAcc"], np.asarray([uAcc, uAcc, uAcc]), atol=1.0e-4)
    assert np.array_equal(particles["uz"], np.asarray([0.0, 0.0, 0.0]))
    assert particles["massEntrained"] == 0.0
    assert particles["nPart"] == 3
    assert (kinEneNew - 1.0e-4) < particles["kineticEne"] < (kinEneNew + 1.0e-4)
    assert (potEneNew - 1.0e-4) < particles["potentialEne"] < (potEneNew + 1.0e-4)
    assert particles["iterate"] == False

    particles = {
        "dt": 1.0,
        "m": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "idFixed": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXY": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYCor": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "x": np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
        "y": np.asarray([2.0, 3.0, 4.0], dtype=np.float64),
        "z": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ux": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uy": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uz": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "uAcc": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "kineticEne": 0.0,
        "peakKinEne": 10000.0,
        "peakForceSPH": 100000.0,
        "forceSPHIni": 1.0e5,
        "nPart": 3,
        "velocityMag": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "peakMassFlowing": 0.0,
        "iterate": True,
        "totalEnthalpy": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "h": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ID": np.array([0, 1, 2], dtype=np.int64),
        "stoppedParticles": {},
        "indXDEM": np.array([0], dtype=np.int32),
        "indYDEM": np.array([0], dtype=np.int32),
    }
    particles["potentialEne"] = np.sum(9.81 * particles["z"] * particles["m"])
    typeStop = 1

    sphForceNew = 0.0
    kinEneNew = 0.0
    potEneNew = 0.0
    for k in range(3):
        sphForceNew = sphForceNew + particles["m"][k] * np.sqrt(50.0**2 + 50.0**2 + 0.0**2) ** 2.0
        kinEneNew = kinEneNew + particles["m"][k] * np.sqrt(11.0**2 + 11.0**2 + 0**2) ** 2 * 0.5
        potEneNew = potEneNew + particles["m"][k] * 9.81 + 0.0

    # call function to be tested
    particles = DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=typeStop)
    #    print('sph', particles['peakForceSPH'], sphForceNew)

    uAcc = (np.sqrt(11.0**2 + 11.0**2 + 0.0) - np.sqrt(1.0**2 + 1.0**2 + 0.0)) / 1.0
    velocityMag = np.asarray(
        [
            np.sqrt((11.0**2) + (11.0**2)),
            np.sqrt((11.0**2) + (11.0**2)),
            np.sqrt((11.0**2) + (11.0**2)),
        ]
    )

    assert np.array_equal(particles["m"], np.asarray([10.0, 10.0, 10.0]))
    assert np.array_equal(particles["x"], np.array([6.0, 7.0, 8.0]))
    assert np.array_equal(particles["y"], np.asarray([8.0, 9.0, 10.0]))
    assert np.array_equal(particles["z"], np.asarray([1.0, 1.0, 1.0]))
    assert np.allclose(particles["ux"], np.asarray([11.0, 11.0, 11.0]), atol=1.0e-4)
    assert np.allclose(particles["uy"], np.asarray([11.0, 11.0, 11.0]), atol=1.0e-4)
    assert np.allclose(particles["velocityMag"], velocityMag, atol=1.0e-4)
    assert np.array_equal(particles["uz"], np.asarray([0.0, 0.0, 0.0]))
    assert np.allclose(particles["uAcc"], np.asarray([uAcc, uAcc, uAcc]), atol=1.0e-4)
    assert particles["massEntrained"] == 0.0
    assert particles["nPart"] == 3
    assert (kinEneNew - 1.0e-4) < particles["kineticEne"] < (kinEneNew + 1.0e-4)
    assert (potEneNew - 1.0e-4) < particles["potentialEne"] < (potEneNew + 1.0e-4)
    assert particles["iterate"] == False

    particles = {
        "dt": 1.0,
        "m": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "idFixed": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXY": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYCor": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "x": np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
        "y": np.asarray([2.0, 3.0, 4.0], dtype=np.float64),
        "z": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ux": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uy": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uz": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "uAcc": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "kineticEne": 0.0,
        "peakKinEne": 10000.0,
        "peakForceSPH": 1000.0,
        "forceSPHIni": 1.0e5,
        "nPart": 3,
        "velocityMag": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "peakMassFlowing": 0.0,
        "iterate": True,
        "totalEnthalpy": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "h": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ID": np.array([0, 1, 2], dtype=np.int64),
        "stoppedParticles": {},
        "indXDEM": np.array([0], dtype=np.int32),
        "indYDEM": np.array([0], dtype=np.int32),
    }
    particles["potentialEne"] = np.sum(9.81 * particles["z"] * particles["m"])
    typeStop = 1

    sphForceNew = 0.0
    kinEneNew = 0.0
    potEneNew = 0.0
    for k in range(3):
        sphForceNew = sphForceNew + particles["m"][k] * np.sqrt(50.0**2 + 50.0**2 + 0.0**2) ** 2.0
        kinEneNew = kinEneNew + particles["m"][k] * np.sqrt(11.0**2 + 11.0**2 + 0**2) ** 2 * 0.5
        potEneNew = potEneNew + particles["m"][k] * 9.81 + 0.0

    # call function to be tested
    particles = DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=typeStop)
    #    print('sph', particles['peakForceSPH'], sphForceNew)

    assert np.array_equal(particles["m"], np.asarray([10.0, 10.0, 10.0]))
    assert np.array_equal(particles["x"], np.array([6.0, 7.0, 8.0]))
    assert np.array_equal(particles["y"], np.asarray([8.0, 9.0, 10.0]))
    assert np.array_equal(particles["z"], np.asarray([1.0, 1.0, 1.0]))
    assert np.allclose(particles["ux"], np.asarray([11.0, 11.0, 11.0]), atol=1.0e-4)
    assert np.allclose(particles["uy"], np.asarray([11.0, 11.0, 11.0]), atol=1.0e-4)
    assert np.allclose(particles["uAcc"], np.asarray([uAcc, uAcc, uAcc]), atol=1.0e-4)
    assert np.array_equal(particles["uz"], np.asarray([0.0, 0.0, 0.0]))
    assert particles["massEntrained"] == 0.0
    assert particles["nPart"] == 3
    assert (kinEneNew - 1.0e-4) < particles["kineticEne"] < (kinEneNew + 1.0e-4)
    assert (potEneNew - 1.0e-4) < particles["potentialEne"] < (potEneNew + 1.0e-4)
    assert particles["iterate"] == True

    particles = {
        "dt": 1.0,
        "m": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "idFixed": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXY": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYCor": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "x": np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
        "y": np.asarray([2.0, 3.0, 4.0], dtype=np.float64),
        "z": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ux": np.asarray([0.0, 1.0, 1.0], dtype=np.float64),
        "uy": np.asarray([0.0, 1.0, 1.0], dtype=np.float64),
        "uz": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "uAcc": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "kineticEne": 0.0,
        "peakKinEne": 0.0,
        "peakForceSPH": 0.0,
        "forceSPHIni": 0.0,
        "nPart": 3,
        "peakMassFlowing": 0.0,
        "iterate": True,
        "totalEnthalpy": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "velocityMag": np.asarray([0.0, 1.0, 1.0], dtype=np.float64),
        "h": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ID": np.array([0, 1, 2], dtype=np.int64),
        "stoppedParticles": {},
        "indXDEM": np.array([0, 0, 0], dtype=np.int32),
        "indYDEM": np.array([0, 0, 0], dtype=np.int32),
    }
    particles["potentialEne"] = np.sum(9.81 * particles["z"] * particles["m"])

    force = {
        "forceZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceFrict": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "dM": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "dMDet": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceX": np.asarray([0.0, 50.0, 50.0], dtype=np.float64),
        "forceY": np.asarray([0.0, 50.0, 50.0], dtype=np.float64),
        "forceSPHX": np.asarray([0.0, 50.0, 50.0], dtype=np.float64),
        "forceSPHY": np.asarray([0.0, 50.0, 50.0], dtype=np.float64),
        "forceSPHZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
    }

    cfg["GENERAL"]["adaptSfcStopped"] = "1"
    cfg["GENERAL"]["explicitFriction"] = "1"
    cfg["GENERAL"]["snowSlide"] = "0"
    typeStop = 1

    particles = DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=typeStop)
    assert np.array_equal(particles["stoppedParticles"]["m"], np.array([10.0]))
    assert particles["stoppedParticles"]["x"] == 0.0
    assert particles["stoppedParticles"]["y"] == 2.0
    assert particles["stoppedParticles"]["ID"] == 0
    assert np.array_equal(particles["ID"], np.array([1, 2]))
    assert particles["nPart"] == 2
    assert np.all(particles["velocityMag"] > 0)
    assert particles["massStopped"] == -np.sum(particles["stoppedParticles"]["m"])


def _setupUpdatePositionStopping(explicitFriction, adaptSfcStopped, velMagMin="1.e-6"):
    """setup inputs for updatePositionC to test stopping of particles

    particle 0: no velocity and no driving force -> velocity after friction is exactly zero
    particle 1: very small velocity and tiny friction -> velocity after friction is > 0 but < velMagMin
        (only for the implicit friction method, the explicit method only reduces it by 1e-9)
    particle 2: flowing particle
    """
    cfg = configparser.ConfigParser()
    cfg["GENERAL"] = {
        "stopCrit": "0.01",
        "stopCritIni": "0.1",
        "stopCritIniSmall": "1.001",
        "stopCritType": "kinEnergy",
        "uFlowingThreshold": "0.1",
        "gravAcc": "9.81",
        "velMagMin": velMagMin,
        "rho": "100.",
        "interpOption": "2",
        "explicitFriction": str(explicitFriction),
        "centeredPosition": "1",
        "reprojMethodPosition": "2",
        "reprojectionIterations": "5",
        "thresholdProjection": "0.001",
        "dissDam": "1",
        "snowSlide": "0",
        "wetSnow": "0",
        "adaptSfcStopped": str(adaptSfcStopped),
        "adaptSfcDetrainment": "0",
        "adaptSfcEntrainment": "0",
    }

    particles = {
        "dt": 1.0,
        "m": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "idFixed": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXY": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYCor": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "x": np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
        "y": np.asarray([2.0, 3.0, 4.0], dtype=np.float64),
        "z": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ux": np.asarray([0.0, 1.0e-7, 1.0], dtype=np.float64),
        "uy": np.asarray([0.0, 1.0e-7, 1.0], dtype=np.float64),
        "uz": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "uAcc": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "kineticEne": 0.0,
        "peakKinEne": 0.0,
        "peakForceSPH": 0.0,
        "forceSPHIni": 0.0,
        "nPart": 3,
        "peakMassFlowing": 0.0,
        "iterate": True,
        "totalEnthalpy": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "velocityMag": np.asarray([0.0, np.sqrt(2.0) * 1.0e-7, np.sqrt(2.0)], dtype=np.float64),
        "h": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ID": np.array([0, 1, 2], dtype=np.int64),
        "stoppedParticles": {},
        "indXDEM": np.array([0, 0, 0], dtype=np.int32),
        "indYDEM": np.array([0, 0, 0], dtype=np.int32),
    }
    particles["potentialEne"] = np.sum(9.81 * particles["z"] * particles["m"])

    demHeader = {
        "xllcenter": 0.0,
        "yllcenter": 0.0,
        "cellsize": 5.0,
        "nodata_value": -9999,
        "nrows": 10,
        "ncols": 10,
    }
    dem = {"header": demHeader}
    dem["rasterData"] = np.ones((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    dem["outOfDEM"] = np.zeros((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64).flatten()
    dem["Nx"] = np.zeros((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    dem["Ny"] = np.zeros((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    dem["Nz"] = np.ones((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    wallLineDict = {
        "dam": 0,
        "nIterDam": 1,
        "cellsCrossed": np.zeros((demHeader["ncols"] * demHeader["nrows"]), dtype=np.int64),
    }
    for key in ["x", "y", "z", "xCrown", "yCrown", "zCrown", "xTangent", "yTangent", "zTangent"]:
        wallLineDict[key] = np.ones((1)) * 1.0
    for key in ["nPoints", "height", "slope", "restitutionCoefficient"]:
        wallLineDict[key] = 0
    dem["damLine"] = wallLineDict

    force = {
        "forceZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceFrict": np.asarray([10.0, 1.0e-8, 10.0], dtype=np.float64),
        "dM": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "dMDet": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceX": np.asarray([0.0, 0.0, 50.0], dtype=np.float64),
        "forceY": np.asarray([0.0, 0.0, 50.0], dtype=np.float64),
        "forceSPHX": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceSPHY": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceSPHZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
    }
    fields = {"FT": np.zeros((2, 2))}

    return cfg, particles, dem, force, fields


def test_updatePositionC_stoppingImplicitFriction():
    """test removing stopped particles in updatePositionC for implicit (explicitFriction = 0)
    and explicit friction"""

    # implicit friction: zero velocity and velocity <= velMagMin stop the particle
    cfg, particles, dem, force, fields = _setupUpdatePositionStopping(0, 1)
    particles = DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=0)

    stopped = particles["stoppedParticles"]
    assert particles["nPart"] == 1
    assert np.array_equal(particles["ID"], np.array([2]))
    assert np.array_equal(stopped["ID"], np.array([0.0, 1.0]))
    assert np.array_equal(stopped["m"], np.array([10.0, 10.0]))
    # stopped particles are stored with their position before the update
    assert np.array_equal(stopped["x"], np.array([0.0, 1.0]))
    assert np.array_equal(stopped["y"], np.array([2.0, 3.0]))
    assert particles["massStopped"] == -20.0
    assert particles["iterate"]
    # the flowing particle is kept and its velocity is reduced with implicit friction: (1 + 50/10) / 2 = 3
    assert np.isclose(particles["ux"][0], 3.0)
    assert np.isclose(particles["uy"][0], 3.0)

    # explicit friction: only particles with exactly zero velocity are stopped
    cfg, particles, dem, force, fields = _setupUpdatePositionStopping(1, 1)
    particles = DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=0)

    stopped = particles["stoppedParticles"]
    assert particles["nPart"] == 2
    assert np.array_equal(particles["ID"], np.array([1, 2]))
    assert np.array_equal(stopped["ID"], np.array([0.0]))
    assert np.array_equal(stopped["m"], np.array([10.0]))
    assert np.array_equal(stopped["x"], np.array([0.0]))
    assert np.array_equal(stopped["y"], np.array([2.0]))
    assert particles["massStopped"] == -10.0
    assert particles["iterate"]

    # no surface adaptation due to stopping: particles are never removed
    cfg, particles, dem, force, fields = _setupUpdatePositionStopping(0, 0)
    particles = DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=0)

    assert particles["nPart"] == 3
    assert np.array_equal(particles["ID"], np.array([0, 1, 2]))
    assert len(particles["stoppedParticles"]["ID"]) == 0
    assert particles["massStopped"] == 0.0
    assert particles["iterate"]


def runUpdatePosition(explicitFriction, uxIni):
    """run updatePositionC with velMagMin = 1 where the velocity of particle 2 is set to uxIni
    and the other particles are flowing fast"""
    cfg, particles, dem, force, fields = _setupUpdatePositionStopping(explicitFriction, 1, velMagMin="1.0")
    particles["ux"] = np.asarray([10.0, 10.0, uxIni], dtype=np.float64)
    particles["uy"] = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)
    particles["velocityMag"] = np.abs(particles["ux"])
    force["forceX"] = np.zeros(3)
    force["forceY"] = np.zeros(3)
    # implicit: u / (1 + dt * forceFrict / m) = u / 2, explicit: u - dt * forceFrict / m = u - 1
    force["forceFrict"] = np.asarray([10.0, 10.0, 10.0], dtype=np.float64)
    return DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=0)


def test_updatePositionC_stoppingVelMagMin():
    """test that with implicit friction particles with velocity <= velMagMin are stopped"""

    # implicit friction halves the velocity: 2 m/s -> 1 m/s = velMagMin -> stopped
    particles = runUpdatePosition(0, 2.0)
    assert particles["nPart"] == 2
    assert np.array_equal(particles["ID"], np.array([0, 1]))
    assert np.array_equal(particles["stoppedParticles"]["ID"], np.array([2.0]))
    assert particles["massStopped"] == -10.0

    # implicit friction: 2.1 m/s -> 1.05 m/s, just above velMagMin -> not stopped
    particles = runUpdatePosition(0, 2.1)
    assert particles["nPart"] == 3
    assert np.array_equal(particles["ID"], np.array([0, 1, 2]))
    assert len(particles["stoppedParticles"]["ID"]) == 0
    assert particles["massStopped"] == 0.0

    # explicit friction: velocity 2 m/s -> 1 m/s, not zero -> not stopped even though it equals velMagMin
    particles = runUpdatePosition(1, 2.0)
    assert particles["nPart"] == 3
    assert np.array_equal(particles["ID"], np.array([0, 1, 2]))
    assert len(particles["stoppedParticles"]["ID"]) == 0
    assert particles["massStopped"] == 0.0


def test_updatePositionC_no_circular_reference():
    """updatePositionC must not create circular reference in stoppedParticles.

    Uses stopCrit=1.0 with typeStop=0 and stopCritType=kinEnergy so that the stop
    criterion is met on the first call. This exercises the `if stop:` code path
    where the circular reference was previously created."""
    cfg = configparser.ConfigParser()
    cfg["GENERAL"] = {
        "stopCrit": "1.01",
        "stopCritIni": "0.1",
        "stopCritIniSmall": "1.001",
        "stopCritType": "kinEnergy",
        "uFlowingThreshold": "0.1",
        "gravAcc": "9.81",
        "velMagMin": "1.e-6",
        "rho": "100.",
        "interpOption": "2",
        "adaptSfcEntrainment": "0",
        "explicitFriction": "0",
        "centeredPosition": "1",
        "reprojMethodPosition": "2",
        "reprojectionIterations": "5",
        "thresholdProjection": "0.001",
        "dissDam": "1",
        "snowSlide": "1",
        "wetSnow": "1",
        "adaptSfcStopped": "0",
        "adaptSfcDetrainment": "0",
        "adaptSfcEntrainment": "0",
    }

    particles = {
        "dt": 1.0,
        "m": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "idFixed": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXY": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYCor": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "trajectoryLengthXYZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "x": np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
        "y": np.asarray([2.0, 3.0, 4.0], dtype=np.float64),
        "z": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ux": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uy": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "uz": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "uAcc": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "kineticEne": 0.0,
        "peakKinEne": 0.0,
        "peakForceSPH": 0.0,
        "forceSPHIni": 0.0,
        "nPart": 3,
        "peakMassFlowing": 0.0,
        "iterate": True,
        "totalEnthalpy": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "velocityMag": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "h": np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
        "ID": np.array([0, 1, 2], dtype=np.int64),
        "stoppedParticles": {},
        "indXDEM": np.array([0], dtype=np.int32),
        "indYDEM": np.array([0], dtype=np.int32),
    }
    particles["potentialEne"] = np.sum(9.81 * particles["z"] * particles["m"])

    demHeader = {}
    demHeader["xllcenter"] = 0.0
    demHeader["yllcenter"] = 0.0
    demHeader["cellsize"] = 5.0
    demHeader["nodata_value"] = -9999
    demHeader["nrows"] = 10
    demHeader["ncols"] = 10
    dem = {"header": demHeader}
    dem["rasterData"] = np.ones((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    dem["outOfDEM"] = np.zeros((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64).flatten()
    dem["Nx"] = np.zeros((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    dem["Ny"] = np.zeros((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)
    dem["Nz"] = np.ones((demHeader["nrows"], demHeader["ncols"]), dtype=np.float64)

    force = {
        "forceZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceFrict": np.asarray([10.0, 10.0, 10.0], dtype=np.float64),
        "dM": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "dMDet": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
        "forceX": np.asarray([50.0, 50.0, 50.0], dtype=np.float64),
        "forceY": np.asarray([50.0, 50.0, 50.0], dtype=np.float64),
        "forceSPHX": np.asarray([50.0, 50.0, 50.0], dtype=np.float64),
        "forceSPHY": np.asarray([50.0, 50.0, 50.0], dtype=np.float64),
        "forceSPHZ": np.asarray([0.0, 0.0, 0.0], dtype=np.float64),
    }
    fields = {"FT": np.zeros((2, 2))}
    wallLineDict = {
        "dam": 0,
        "nIterDam": 1,
        "cellsCrossed": np.zeros((dem["header"]["ncols"] * dem["header"]["nrows"]), dtype=np.int64),
    }
    for key in ["x", "y", "z", "xCrown", "yCrown", "zCrown",
                "xTangent", "yTangent", "zTangent"]:
        wallLineDict[key] = np.ones((1)) * 1.0
    for key in ["nPoints", "height", "slope", "restitutionCoefficient"]:
        wallLineDict[key] = 0
    dem["damLine"] = wallLineDict

    particles = DFAfunC.updatePositionC(cfg["GENERAL"], particles, dem, force, fields, typeStop=0)

    # Verify no circular reference was created
    assert particles["stoppedParticles"] is not particles
    assert "stoppedParticles" not in particles["stoppedParticles"]


def test_computeTrajectoryAngle():
    # first compute travel angle for each particle
    # get parent Id in order to  get the first z position
    parentID = np.array([0, 1, 2, 0], dtype=np.int64)
    nPart = 4
    # get z0
    zPartArray0 = np.array([10.0, 9.0, 8.0], dtype=np.float64)
    s = np.array([10.0, 10.0, 0.0, 10.0], dtype=np.float64)
    z = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    particles = {"nPart": nPart, "parentID": parentID, "trajectoryLengthXY": s, "z": z}
    particles = DFAfunC.computeTrajectoryAngleC(particles, zPartArray0)
    #    print(particles['trajectoryAngle'])
    gamma = particles["trajectoryAngle"]
    assert gamma[2] == 0
    assert gamma[0] == 45
    assert gamma[1] == pytest.approx(41.9872125, rel=1e-6)
    assert gamma[3] == pytest.approx(41.9872125, rel=1e-6)


def test_initializeBondsC():
    nPart = 3
    x = np.array([0.0, 1.0, 0.0])
    y = np.array([0.0, 0.0, 1.0])
    z = np.array([0.0, 0.0, 0.0])
    # original triangulation
    triangles = tri.Triangulation(x, y)
    particles = {"nPart": nPart, "x": x, "y": y, "z": z}
    particles = DFAfunC.initializeBondsC(particles, triangles)
    #    print(triangles.triangles)
    #    print(triangles.edges)
    #    print(particles['bondStart'])
    #    print(particles['bondDist'])
    #    print(particles['bondPart'])
    bondStart = particles["bondStart"]
    bondDist = particles["bondDist"]
    bondPart = particles["bondPart"]
    assert np.array_equal(bondStart, np.asarray([0, 2, 4, 6]))
    assert particles["bondStart"].flags.owndata
    assert particles["bondStart"].base is None
    assert particles["bondPart"].flags.owndata
    assert particles["bondPart"].base is None
    assert particles["bondDist"].flags.owndata
    assert particles["bondDist"].base is None
    for k in range(nPart):
        # loop on all bonded particles
        neighbors = list()
        for ib in range(bondStart[k], bondStart[k + 1]):
            l = bondPart[ib]
            neighbors.append(l)

        neighbors.sort()
        if k == 0:
            assert neighbors == [1, 2]
        if k == 1:
            assert neighbors == [0, 2]
        if k == 2:
            assert neighbors == [0, 1]
    bondDist.sort()
    assert np.array_equal(bondDist, np.asarray([1, 1, 1, 1, math.sqrt(2), math.sqrt(2)]))


def test_removeBondsC():
    nPart = 3
    x = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    # original triangulation
    triangles = tri.Triangulation(x, y)
    particles = {"nPart": nPart, "x": x, "y": y, "z": z}
    particles = DFAfunC.initializeBondsC(particles, triangles)
    #    print(particles['bondStart'])
    #    print(particles['bondDist'])
    #    print(particles['bondPart'])

    # now remove one particle (here particle 1):
    keepParticle = np.array([1.0, 0.0, 1.0], dtype=np.float64)
    nRemove = 1
    nBondRemove = DFAfunC.countRemovedBonds(particles, keepParticle, nRemove)
    #    print(nBondRemove)
    assert nBondRemove == 4
    particles = DFAfunC.removedBonds(particles, keepParticle, nRemove, nBondRemove)
    #    print(particles['bondStart'])
    #    print(particles['bondDist'])
    #    print(particles['bondPart'])
    bondStart = particles["bondStart"]
    bondDist = particles["bondDist"]
    bondPart = particles["bondPart"]
    # After removing particle 1 (old index), indices are remapped:
    # old 0 -> new 0, removed, old 2 -> new 1
    assert np.array_equal(bondStart, np.asarray([0, 1, 2]))
    assert particles["bondStart"].flags.owndata
    assert particles["bondStart"].base is None
    assert particles["bondPart"].flags.owndata
    assert particles["bondPart"].base is None
    assert particles["bondDist"].flags.owndata
    assert particles["bondDist"].base is None
    # Only 2 particles remain; bondStart is new-indexed
    nPartNew = nPart - nRemove
    for k in range(nPartNew):
        neighbors = list()
        for ib in range(bondStart[k], bondStart[k + 1]):
            l = bondPart[ib]
            neighbors.append(l)

        neighbors.sort()
        if k == 0:
            assert neighbors == [1]
        if k == 1:
            assert neighbors == [0]
    bondDist.sort()
    assert np.array_equal(bondDist, np.asarray([1, 1]))


def test_updateFieldsC_returns_owned_arrays():
    cfg = configparser.ConfigParser()
    cfg["GENERAL"] = {"rho": "200.", "rhoEnt": "100.", "interpOption": "2"}
    header = {"nrows": 5, "ncols": 5, "cellsize": 1}
    dem = {"header": header, "areaRaster": 25 * np.ones((header["nrows"], header["ncols"]))}

    particles = {
        "m": np.array([100.0, 100.0, 100.0, 100.0]),
        "dmDet": np.array([1.0, 1.0, 1.0, 1.0]),
        "dmEnt": np.array([0.0, 0.0, 0.0, 0.0]),
        "x": np.array([2.0, 1.0, 2.0, 1.0]),
        "y": np.array([2.0, 2.0, 1.0, 1.0]),
        "ux": np.array([10.0, 10.0, 10.0, 10.0]),
        "uy": np.array([10.0, 10.0, 10.0, 10.0]),
        "uz": np.array([10.0, 10.0, 10.0, 10.0]),
        "trajectoryAngle": np.array([10.0, 10.0, 10.0, 10.0]),
        "stoppedParticles": {"m": np.empty(0), "x": np.empty(0), "y": np.empty(0)},
        "nPart": 4,
    }

    fields = {
        "computeTA": False,
        "computeKE": False,
        "computeP": False,
        "pfv": np.zeros((header["nrows"], header["ncols"])),
        "ppr": np.zeros((header["nrows"], header["ncols"])),
        "pft": np.zeros((header["nrows"], header["ncols"])),
        "pta": np.zeros((header["nrows"], header["ncols"])),
        "pke": np.zeros((header["nrows"], header["ncols"])),
    }

    particles, fields = DFAfunC.updateFieldsC(cfg["GENERAL"], particles, dem, fields)

    ownedKeys = ["FM", "FV", "Vx", "Vy", "Vz", "FT", "pfv", "pft", "FTStop", "FTDet", "FTEnt", "mStop", "mDet"]
    for key in ownedKeys:
        assert fields[key].flags.owndata
        assert fields[key].base is None

    # mDet is the detrained mass of the current call only (summed up over time in com1DFA as massDetCum)
    assert np.sum(fields["mDet"]) == pytest.approx(4.0)
    particles, fields = DFAfunC.updateFieldsC(cfg["GENERAL"], particles, dem, fields)
    assert np.sum(fields["mDet"]) == pytest.approx(4.0)


def test_computeCohesionForceC():
    cfg = configparser.ConfigParser()
    cfg["GENERAL"] = {
        "cohesiveSurfaceTension": "50000",
        "cohesionMaxStrain": "0.2",
        "minDistCohesion": "1.0e-3",
    }
    nPart = 3
    x = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ux = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    uy = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    uz = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    m = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    h = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    force = {}
    force["forceSPHX"] = np.zeros(np.shape(x), dtype=np.float64)
    force["forceSPHY"] = np.zeros(np.shape(x), dtype=np.float64)
    force["forceSPHZ"] = np.zeros(np.shape(x), dtype=np.float64)
    # original triangulation
    triangles = tri.Triangulation(x, y)
    particles = {
        "nPart": nPart,
        "x": x,
        "y": y,
        "z": z,
        "ux": ux,
        "uy": uy,
        "uz": uz,
        "m": m,
        "h": h,
        "dt": 0.05,
    }
    particles = DFAfunC.initializeBondsC(particles, triangles)
    # bond breaking
    particles["x"][1] = 1.21
    #    print('Here')
    force, particles = DFAfunC.computeCohesionForceC(cfg["GENERAL"], particles, force)
    #    print('Here')
    #    print(particles['bondStart'])
    #    print(particles['bondDist'])
    #    print(particles['bondPart'])
    #    print(force['forceSPHX'])
    #    print(force['forceSPHY'])
    #    print(force['forceSPHZ'])
    bondStart = particles["bondStart"]
    bondDist = particles["bondDist"]
    bondPart = particles["bondPart"]
    for k in range(nPart):
        # loop on all bonded particles
        neighbors = list()
        for ib in range(bondStart[k], bondStart[k + 1]):
            l = bondPart[ib]
            neighbors.append(l)
            if k == 0:
                if l == 1:
                    assert bondDist[ib] == -1
            if k == 0:
                if l == 1:
                    assert bondDist[ib] == -1

        neighbors.sort()
        if k == 0:
            assert neighbors == [1, 2]
        if k == 1:
            assert neighbors == [0, 2]
        if k == 2:
            assert neighbors == [0, 1]
    bondDist.sort()
    assert np.array_equal(bondDist, np.asarray([-1, -1, 1, 1, math.sqrt(2), math.sqrt(2)]))
    assert force["forceSPHX"][0] == 0
    assert force["forceSPHY"][0] == 0
    assert force["forceSPHX"][1] < 0
    assert force["forceSPHY"][1] > 0
    assert force["forceSPHX"][2] > 0
    assert force["forceSPHY"][2] < 0
    assert force["forceSPHX"][1] == -force["forceSPHX"][2]
    assert force["forceSPHY"][1] == -force["forceSPHY"][2]

    # bound not breaking
    particles["x"][1] = 1
    particles = {
        "nPart": nPart,
        "x": x,
        "y": y,
        "z": z,
        "ux": ux,
        "uy": uy,
        "uz": uz,
        "m": m,
        "h": h,
        "dt": 0.05,
    }
    particles = DFAfunC.initializeBondsC(particles, triangles)
    particles["x"][1] = 1.09
    force, particles = DFAfunC.computeCohesionForceC(cfg["GENERAL"], particles, force)
    #    print(particles['bondStart'])
    #    print(particles['bondDist'])
    #    print(particles['bondPart'])
    #    print(force['forceSPHX'])
    #    print(force['forceSPHY'])
    #    print(force['forceSPHZ'])
    bondStart = particles["bondStart"]
    bondDist = particles["bondDist"]
    bondPart = particles["bondPart"]
    for k in range(nPart):
        # loop on all bonded particles
        neighbors = list()
        for ib in range(bondStart[k], bondStart[k + 1]):
            l = bondPart[ib]
            neighbors.append(l)

        neighbors.sort()
        if k == 0:
            assert neighbors == [1, 2]
        if k == 1:
            assert neighbors == [0, 2]
        if k == 2:
            assert neighbors == [0, 1]
    bondDist.sort()
    assert np.array_equal(bondDist, np.asarray([1, 1, 1, 1, math.sqrt(2), math.sqrt(2)]))

    assert force["forceSPHX"][0] > 0
    assert force["forceSPHY"][0] == 0
    assert force["forceSPHX"][1] < 0
    assert force["forceSPHY"][1] > 0
    assert force["forceSPHX"][2] > 0
    assert force["forceSPHY"][2] < 0
    assert force["forceSPHY"][1] == -force["forceSPHY"][2]


def _getForceCfgDict():
    """Return the configuration used for computeForceC tests"""
    return {
        "etaObrienAndJulien": "20",
        "alpha1EtaObrienAndJulien": "0.650",
        "beta1EtaObrienAndJulien": "16.81",
        "tauyObrienAndJulien": "200",
        "alpha2TauyObrienAndJulien": "0.00886",
        "beta2TauyObrienAndJulien": "13.11",
        "alphaObrienAndJulien": "0.01",
        "rhoSediment": "2650.0",
        "sizeSediment": "0.002",
        "cvMaxSediment": "0.615",
        "cvSediment": "0.5",
        "rho": "2000.0",
        "rhoEnt": "100.0",
        "gravAcc": "9.81",
        "velMagMin": "1.0e-6",
        "depMin": "1.0e-6",
        "interpOption": "2",
        "adaptSfcEntrainment": "0",
        "explicitFriction": "0",
        "reprojMethodForce": "2",
        "reprojectionIterations": "5",
        "thresholdProjection": "0.001",
        "subgridMixingFactor": "100.00",
        "viscOption": "0",  # 0: no viscosity -> ux as defined below
        "enthRef": "20000",
        "musamosat": "0.155",
        "tau0samosat": "0",
        "Rs0samosat": "0.222",
        "kappasamosat": "0.43",
        "Bsamosat": "4.13",
        "Rsamosat": "0.05",
        "musamosatsmall": "0.22",
        "tau0samosatsmall": "0",
        "Rs0samosatsmall": "0.222",
        "kappasamosatsmall": "0.43",
        "Bsamosatsmall": "4.13",
        "Rsamosatsmall": "0.05",
        "musamosatmedium": "0.17",
        "tau0samosatmedium": "0",
        "Rs0samosatmedium": "0.222",
        "kappasamosatmedium": "0.43",
        "Bsamosatmedium": "4.13",
        "Rsamosatmedium": "0.05",
        "entEroEnergy": "5000",
        "bedShearStrength": "500",
        "entShearResistance": "0",
        "entDefResistance": "0",
        "xsivoellmy": "4000.",
        "muvoellmy": "0.155",
        "xsivoellmyminshear": "4000.",
        "muvoellmyminshear": "0.155",
        "tau0voellmyminshear": "70",
        "mucoulomb": "0.155",
        "mucoulombminshear": "0.155",
        "tau0coulombminshear": "70",
        "tauyHerschelAndBulkley": "200",
        "alpha2TauyHerschelAndBulkley": "0.00886",
        "beta2TauyHerschelAndBulkley": "13.11",
        "kHerschelAndBulkley": "50",
        "nHerschelAndBulkley": "1.5",
        "etaBingham": "20",
        "alpha1EtaBingham": "0.650",
        "beta1EtaBingham": "16.81",
        "tauyBingham": "200",
        "alpha2TauyBingham": "0.00886",
        "beta2TauyBingham": "13.11",
        "muIMuS": "0.3819",
        "muIMu2": "0.6435",
        "muII0": "0.279",
        "muIGrainSize": "0.0005",
        "muIGrainDensity": "2500",
        "muIShearFactor": "2.5",
        "curvAccInFriction": "1",
        "curvAccInTangent": "0",
        "curvAccInGradient": "0",
        "mu0wetsnow": "0.155",
        "xsiwetsnow": "4000.",
    }


def test_computeForceC():
    cfg = configparser.ConfigParser()
    cfg["GENERAL"] = _getForceCfgDict()

    # set particles-parameters; dictionary at t - see 'com1DFA.DFAfunctionsCython.pyx.computeForceC()'
    # Minimal particles setup
    particles = {
        "nPart": 1,
        "x": np.array([0.0], dtype=np.float64),
        "y": np.array([0.0], dtype=np.float64),
        "z": np.array([0.0], dtype=np.float64),
        "ux": np.array([1.0], dtype=np.float64),
        "uy": np.array([0.0], dtype=np.float64),
        "uz": np.array([0.0], dtype=np.float64),
        "m": np.array([1.0], dtype=np.float64),
        "h": np.array([1.0], dtype=np.float64),
        "dt": 0.1,
        "ID": np.array([1], dtype=np.int64),
        "totalEnthalpy": np.array([0.0]),
        "indXDEM": np.array([0], dtype=np.int32),
        "indYDEM": np.array([0], dtype=np.int32),
    }

    # set dem-parameters; dictionary - see 'com1DFA.DFAfunctionsCython.pyx.computeForceC()'
    # Minimal dem setup
    dem = {
        "header": {
            "cellsize": 5,
            "nrows": 2,
            "ncols": 2,
        },
        "rasterData": np.ones((2, 2)),
        # normal vectors of surface
        "Nx": np.zeros((2, 2)),
        "Ny": np.zeros((2, 2)),
        "Nz": np.ones((2, 2)),
        "areaRaster": np.ones((2, 2)),  # Area of grid cells
        "outOfDEM": np.zeros((4,), dtype=bool),  # no data mask (used to find out of dem particles)
    }
    # dem["headerNeighbourGrid"] = dem["header"]

    # set fields parameters; dictionary - see 'com1DFA.DFAfunctionsCython.pyx.computeForceC()'
    # Minimal fields setup
    nrows = dem["header"]["nrows"]
    ncols = dem["header"]["ncols"]

    fields = {
        "Vx": np.zeros((nrows, ncols), dtype=np.float64),
        "Vy": np.zeros((nrows, ncols), dtype=np.float64),
        "Vz": np.zeros((nrows, ncols), dtype=np.float64),
        "entrMassRaster": np.zeros((nrows, ncols), dtype=np.float64),
        "entrEnthRaster": np.zeros((nrows, ncols), dtype=np.float64),
        "muField": np.zeros((nrows, ncols), dtype=np.float64),
        "xiField": np.zeros((nrows, ncols), dtype=np.float64),
        "detRaster": np.zeros((nrows, ncols), dtype=np.float64),
        "cResRaster": np.zeros((nrows, ncols), dtype=np.float64),
    }

    # initialize test array friction force
    test_tauArray = np.zeros(6, dtype=np.float64)  # saving tau of the three models with initial settings
    # and additional cases where etaCfg = tauyCfg = 0
    test_forceFrict = np.zeros(particles["nPart"], dtype=np.float64)

    # resistanceType
    resistanceType = 1  # default; since cResRaster = 0 there is no resistance

    # entrainment model (1 = samosAT)
    entrType = 1

    # apply function
    # initialize array function fricition force
    forceFrictArray = np.zeros_like(test_tauArray, dtype=np.float64)
    # looping over ObrienAndJulien, HerschelAndBulkley and Bingham with initial config settings (see above)
    # i = index of result in array, j = frictType
    for i, j in enumerate(range(10, 13)):
        particles, force, *_ = DFAfunC.computeForceC(
            cfg["GENERAL"], particles, fields, dem, j, entrType, resistanceType
        )
        forceFrictArray[i] = force["forceFrict"][0]

    ## Check output types and some expected values
    assert "forceX" in force
    assert "forceY" in force
    assert "forceZ" in force
    assert "forceFrict" in force
    assert isinstance(force["forceX"], np.ndarray)
    assert isinstance(force["forceFrict"], np.ndarray)

    # Mass should not change (no entrainment/detrainment)
    assert np.isclose(particles["m"][0], 1.0)
    # Output velocities should be unchanged (no artificial viscosity, no mass change)
    assert np.isclose(particles["ux"][0], 1.0)
    assert np.isclose(particles["uy"][0], 0.0)
    assert np.isclose(particles["uz"][0], 0.0)

    ## Testing rheologcial models for given input parameters
    # substitution of shear rate gamma
    test_uMag = DFAtlsC.norm(particles["ux"][0], particles["uy"][0], particles["uz"][0])
    test_shearRate = 3 * test_uMag / particles["h"]

    ## O'Brien & Julien
    # read input parameters
    test_etaObrienAndJulienCfg = float(cfg["GENERAL"]["etaObrienAndJulien"])
    test_alpha1EtaObrienAndJulien = float(cfg["GENERAL"]["alpha1EtaObrienAndJulien"])
    test_beta1EtaObrienAndJulien = float(cfg["GENERAL"]["beta1EtaObrienAndJulien"])
    test_tauyObrienAndJulienCfg = float(cfg["GENERAL"]["tauyObrienAndJulien"])
    test_alpha2TauyObrienAndJulien = float(cfg["GENERAL"]["alpha2TauyObrienAndJulien"])
    test_beta2TauyObrienAndJulien = float(cfg["GENERAL"]["beta2TauyObrienAndJulien"])
    test_cvSediment = float(cfg["GENERAL"]["cvSediment"])
    test_cvMaxSediment = float(cfg["GENERAL"]["cvMaxSediment"])
    test_rho = float(cfg["GENERAL"]["rho"])
    test_alphaObrienAndJulien = float(cfg["GENERAL"]["alphaObrienAndJulien"])
    test_rhoSediment = float(cfg["GENERAL"]["rhoSediment"])
    test_sizeSediment = float(cfg["GENERAL"]["sizeSediment"])
    # calculate C
    test_lmObrienAndJulien = 0.4 * particles["h"]
    test_lambdaBagnold = 1.0 / (math.pow(test_cvMaxSediment / test_cvSediment, 1.0 / 3.0) - 1.0)
    test_cObrienAndJulien = (
        test_rho * test_lmObrienAndJulien * test_lmObrienAndJulien
        + test_alphaObrienAndJulien
        * test_rhoSediment
        * test_lambdaBagnold
        * test_lambdaBagnold
        * test_sizeSediment
        * test_sizeSediment
    )
    # compute tau
    test_tauObrienAndJulienCfg = (
        test_tauyObrienAndJulienCfg
        + test_etaObrienAndJulienCfg * test_shearRate
        + test_cObrienAndJulien * (test_shearRate * test_shearRate)
    )
    test_tauArray[0] = test_tauObrienAndJulienCfg[0]

    # test for etaCfg = tauyCfg = 0
    cfg["GENERAL"]["etaObrienAndJulien"] = "0"
    cfg["GENERAL"]["tauyObrienAndJulien"] = "0"

    particles, force, *_ = DFAfunC.computeForceC(cfg["GENERAL"], particles, fields, dem, 10, entrType, resistanceType)
    forceFrictArray[3] = force["forceFrict"][0]
    # compute tauy and eta via alpha, beta and cv
    test_etaObrienAndJulien = test_alpha1EtaObrienAndJulien * math.exp(
        test_beta1EtaObrienAndJulien * test_cvSediment
    )
    test_tauyObrienAndJulien = test_alpha2TauyObrienAndJulien * math.exp(
        test_beta2TauyObrienAndJulien * test_cvSediment
    )
    # compute tau
    test_tauObrienAndJulien = (
        test_tauyObrienAndJulien
        + test_etaObrienAndJulien * test_shearRate
        + test_cObrienAndJulien * (test_shearRate * test_shearRate)
    )

    test_tauArray[3] = test_tauObrienAndJulien[0]

    ## Herschel and Bulkley
    # read input parameters
    test_tauyHerschelAndBulkleyCfg = float(cfg["GENERAL"]["tauyHerschelAndBulkley"])
    test_alpha2TauyHerschelAndBulkley = float(cfg["GENERAL"]["alpha2TauyHerschelAndBulkley"])
    test_beta2TauyHerschelAndBulkley = float(cfg["GENERAL"]["beta2TauyHerschelAndBulkley"])
    test_kHerschelAndBulkley = float(cfg["GENERAL"]["kHerschelAndBulkley"])
    test_nHerschelAndBulkley = float(cfg["GENERAL"]["nHerschelAndBulkley"])

    # compute tau
    test_tauHerschelAndBulkley = test_tauyHerschelAndBulkleyCfg + test_kHerschelAndBulkley * math.pow(
        test_shearRate[0], test_nHerschelAndBulkley
    )
    test_tauArray[1] = test_tauHerschelAndBulkley

    # set tauyCfg = 0
    cfg["GENERAL"]["tauyHerschelAndBulkley"] = "0"

    particles, force, *_ = DFAfunC.computeForceC(cfg["GENERAL"], particles, fields, dem, 11, entrType, resistanceType)
    forceFrictArray[4] = force["forceFrict"][0]
    # compute tauy via alpha, beta and cv
    test_tauyHerschelandBulkley = test_alpha2TauyHerschelAndBulkley * math.exp(
        test_beta2TauyHerschelAndBulkley * test_cvSediment
    )
    # compute tau
    test_tauHerschelAndBulkley = test_tauyHerschelandBulkley + test_kHerschelAndBulkley * math.pow(
        test_shearRate[0], test_nHerschelAndBulkley
    )
    test_tauArray[4] = test_tauHerschelAndBulkley

    ## Bingham
    # read input parameters
    test_etaBinghamCfg = float(cfg["GENERAL"]["etaBingham"])
    test_alpha1EtaBingham = float(cfg["GENERAL"]["alpha1EtaBingham"])
    test_beta1EtaBingham = float(cfg["GENERAL"]["beta1EtaBingham"])
    test_tauyBinghamCfg = float(cfg["GENERAL"]["tauyBingham"])
    test_alpha2TauyBingham = float(cfg["GENERAL"]["alpha2TauyBingham"])
    test_beta2TauyBingham = float(cfg["GENERAL"]["beta2TauyBingham"])
    # compute tau
    test_tauBinghamCfg = test_tauyBinghamCfg + test_etaBinghamCfg * test_shearRate
    test_tauArray[2] = test_tauBinghamCfg[0]

    # set etaCfg = tauyCfg = 0
    cfg["GENERAL"]["etaBingham"] = "0"
    cfg["GENERAL"]["tauyBingham"] = "0"

    particles, force, *_ = DFAfunC.computeForceC(cfg["GENERAL"], particles, fields, dem, 12, entrType, resistanceType)
    forceFrictArray[5] = force["forceFrict"][0]
    # compute tauy and eta via alpha, beta and cv
    test_etaBingham = test_alpha1EtaBingham * math.exp(test_beta1EtaBingham * test_cvSediment)
    test_tauyBingham = test_alpha2TauyBingham * math.exp(test_beta2TauyBingham * test_cvSediment)
    # compute tau
    test_tauBingham = test_tauyBingham + test_etaBingham * test_shearRate
    test_tauArray[5] = test_tauBingham[0]

    ## compute friction force
    # deduce area - see 'com1DFA.DFAfunctionsCython.pyx.computeForceC()'
    test_areaPart = particles["m"] / (test_rho * particles["h"])
    # adding bottom shear resistance contribution - see 'com1DFA.DFAfunctionsCython.pyx.computeForceC()'
    test_forceBotTang = -test_areaPart * test_tauArray
    # explicit friction = 0
    test_velMagMin = float(cfg["GENERAL"]["velMagMin"])
    if test_uMag < test_velMagMin:
        test_uMagRes = test_velMagMin
    else:
        test_uMagRes = test_uMag
    test_forceFrictArray = test_forceFrict - test_forceBotTang / test_uMagRes

    assert np.allclose(forceFrictArray, test_forceFrictArray, rtol=1e-12, atol=0)


def _getMuIDefaults():
    """default flow density, gravity and mu(I) parameters of the com1DFA configuration as floats"""
    cfg = cfgUtils.getModuleConfig(com1DFA)["GENERAL"]
    names = ["rho", "gravAcc", "muIMuS", "muIMu2", "muII0"]
    names = names + ["muIGrainSize", "muIGrainDensity", "muIShearFactor"]
    return {name: cfg.getfloat(name) for name in names}


def _computeMuITau(uMag, h, theta=0.0, dt=1.0e-4, **muIParams):
    """compute the mu(I) bottom shear stress of a single particle via computeForceC (frictType 13)

    The particle moves with speed uMag on a plane inclined by theta (radians) with constant normal vector.
    The explicit friction formulation is used, so that forceFrict = areaPart * tau.
    The default com1DFA configuration is used; muIParams override its entries (e.g. muIShearFactor="5").
    """
    cfg = cfgUtils.getModuleConfig(com1DFA)["GENERAL"]
    cfg["explicitFriction"] = "1"
    cfg["viscOption"] = "0"
    for key, value in muIParams.items():
        cfg[key] = str(value)

    rho = float(cfg["rho"])
    nrows = ncols = 2
    particles = {
        "nPart": 1,
        "x": np.array([0.0]),
        "y": np.array([0.0]),
        "z": np.array([0.0]),
        "ux": np.array([uMag]),
        "uy": np.array([0.0]),
        "uz": np.array([0.0]),
        "m": np.array([1.0]),
        "h": np.array([h]),
        "dt": dt,
        "ID": np.array([1], dtype=np.int64),
        "totalEnthalpy": np.array([0.0]),
        "indXDEM": np.array([0], dtype=np.int32),
        "indYDEM": np.array([0], dtype=np.int32),
    }
    dem = {
        "header": {"cellsize": 5, "nrows": nrows, "ncols": ncols},
        "rasterData": np.ones((nrows, ncols)),
        # rounded so that a vertical surface (theta = pi/2) has an exactly zero Nz
        "Nx": np.full((nrows, ncols), round(math.sin(theta), 15)),
        "Ny": np.zeros((nrows, ncols)),
        "Nz": np.full((nrows, ncols), round(math.cos(theta), 15)),
        "areaRaster": np.ones((nrows, ncols)),
        "outOfDEM": np.zeros((nrows * ncols,), dtype=bool),
    }
    fieldNames = ["Vx", "Vy", "Vz", "entrMassRaster", "entrEnthRaster", "muField", "xiField"]
    fieldNames = fieldNames + ["detRaster", "cResRaster"]
    fields = {key: np.zeros((nrows, ncols)) for key in fieldNames}

    particles, force, *_ = DFAfunC.computeForceC(cfg, particles, fields, dem, 13, 1, 1)
    # forceFrict = areaPart * tau with areaPart = m / (h * rho)
    tau = force["forceFrict"][0] * h * rho / particles["m"][0]
    return tau


def test_computeForceCMuILimits():
    """mu(I) tau is mu_s * sigmaB at rest and tends to mu_2 * sigmaB for large speed"""

    p = _getMuIDefaults()
    h = 1.0
    theta = math.radians(25.0)
    sigmaB = p["rho"] * p["gravAcc"] * math.cos(theta) * h
    muS = p["muIMuS"]
    mu2 = p["muIMu2"]

    tauRest = _computeMuITau(0.0, h, theta)
    assert tauRest == pytest.approx(muS * sigmaB, rel=1e-12)

    # large grain size makes I huge at moderate speed (keeps the explicit projection step inside the dem)
    tauFast = _computeMuITau(1.0e4, h, theta, muIGrainSize="0.1")
    assert tauFast == pytest.approx(mu2 * sigmaB, rel=1e-3)
    assert tauFast < mu2 * sigmaB


def test_computeForceCMuIGuards():
    """no nan or inf if sigmaB is zero, zero division error for zero flow thickness as for types 10 - 12"""

    # surface normal perpendicular to gravity: effAccNorm = 0, sigmaB = 0, flow is not detached
    tau = _computeMuITau(1.0, 1.0, theta=math.pi / 2.0)
    assert tau == 0.0
    assert np.isfinite(tau)

    with pytest.raises(ZeroDivisionError):
        _computeMuITau(1.0, 0.0, depMin="0")


@pytest.mark.parametrize("thetaDeg", [25.0, 28.0, 31.0])
@pytest.mark.parametrize("h", [0.5, 1.0, 3.0])
def test_computeForceCMuISteadyState(thetaDeg, h):
    """analytic steady uniform flow: tau = rho g h sin(theta) for the Bagnold-profile speed uMag*

    uMag* follows from inverting mu(I) = tan(theta) and I = (5/2) uMag d / (h sqrt(phi g h cos(theta))),
    independent of the shear rate closure implemented in the code.
    """

    p = _getMuIDefaults()
    rho = p["rho"]
    g = p["gravAcc"]
    d = p["muIGrainSize"]
    i0 = p["muII0"]
    muS = p["muIMuS"]
    mu2 = p["muIMu2"]
    theta = math.radians(thetaDeg)
    phi = rho / p["muIGrainDensity"]
    # the test slopes must lie in the steady state range mu_s < tan(theta) < mu_2
    assert muS < math.tan(theta) < mu2

    iStar = i0 * (math.tan(theta) - muS) / (mu2 - math.tan(theta))
    uMagStar = 0.4 * (iStar / d) * math.sqrt(phi * g * math.cos(theta)) * h**1.5

    tau = _computeMuITau(uMagStar, h, theta)
    assert tau == pytest.approx(rho * g * h * math.sin(theta), rel=1e-9)


def test_computeForceCMuIShearFactor():
    """I scales linearly with muIShearFactor"""

    p = _getMuIDefaults()
    h = 1.0
    theta = math.radians(25.0)
    uMag = 20.0
    muS = p["muIMuS"]
    mu2 = p["muIMu2"]
    sigmaB = p["rho"] * p["gravAcc"] * math.cos(theta) * h

    def getI(factor):
        mu = _computeMuITau(uMag, h, theta, muIShearFactor=factor) / sigmaB
        # invert mu(I) = mu_s + (mu_2 - mu_s) I / (I_0 + I)
        return p["muII0"] * (mu - muS) / (mu2 - mu)

    assert getI(5.0) / getI(2.5) == pytest.approx(2.0, rel=1e-9)


def _entrainmentSetup(interpOption, adaptSfcEntrainment=1):
    """one particle inside a cell with different entrainable mass on its 4 nodes"""
    cfg = configparser.ConfigParser()
    cfg.read(pathlib.Path(DFAfunC.__file__).parent / "com1DFACfg.ini")
    cfgGen = cfg["GENERAL"]
    # no artificial viscosity: velocity is only changed by entrainment
    cfgGen["viscOption"] = "0"
    cfgGen["entShearResistance"] = "0"
    cfgGen["entDefResistance"] = "0"
    cfgGen["interpOption"] = str(interpOption)
    cfgGen["adaptSfcEntrainment"] = str(adaptSfcEntrainment)

    nrows, ncols, csz = 3, 3, 5.0
    particles = {
        "nPart": 1,
        "x": np.array([1.25]),
        "y": np.array([2.0]),
        "z": np.array([0.0]),
        "ux": np.array([10.0]),
        "uy": np.array([2.0]),
        "uz": np.array([0.0]),
        "m": np.array([2000.0]),
        "h": np.array([1.0]),
        "dt": 0.1,
        "ID": np.array([1], dtype=np.int64),
        "totalEnthalpy": np.array([0.0]),
        # nearest node (used for the other rasters)
        "indXDEM": np.array([0], dtype=np.int32),
        "indYDEM": np.array([0], dtype=np.int32),
    }
    dem = {
        "header": {"cellsize": csz, "nrows": nrows, "ncols": ncols},
        "rasterData": np.ones((nrows, ncols)),
        "Nx": np.zeros((nrows, ncols)),
        "Ny": np.zeros((nrows, ncols)),
        "Nz": np.ones((nrows, ncols)),
        "areaRaster": np.array([[25.0, 26.0, 25.0], [24.0, 25.0, 25.0], [25.0, 25.0, 25.0]]),
        "outOfDEM": np.zeros((nrows * ncols,), dtype=bool),
    }
    # entrainable mass [kg/m²] on the 4 nodes around the particle (one node has none)
    entrMassRaster = np.zeros((nrows, ncols))
    entrMassRaster[0, 0] = 10.0
    entrMassRaster[0, 1] = 0.0
    entrMassRaster[1, 0] = 20.0
    entrMassRaster[1, 1] = 5.0
    fields = {
        "Vx": np.zeros((nrows, ncols)),
        "Vy": np.zeros((nrows, ncols)),
        "Vz": np.zeros((nrows, ncols)),
        "entrMassRaster": entrMassRaster,
        "entrEnthRaster": np.zeros((nrows, ncols)),
        "muField": np.zeros((nrows, ncols)),
        "xiField": np.zeros((nrows, ncols)),
        "detRaster": np.zeros((nrows, ncols)),
        "cResRaster": np.zeros((nrows, ncols)),
    }
    return cfgGen, particles, dem, fields


@pytest.mark.parametrize("interpOption", [0, 2])
def test_computeForceC_entrainmentBilinear(interpOption):
    """adaptSfcEntrainment = 1: entrainable mass is read and removed with the same interpolation weights as
    the other grid fields; mass and momentum are conserved"""
    cfgGen, particles, dem, fields = _entrainmentSetup(interpOption, adaptSfcEntrainment=1)
    csz = dem["header"]["cellsize"]
    nrows, ncols = dem["header"]["nrows"], dem["header"]["ncols"]
    entrMass0 = fields["entrMassRaster"].copy()
    area = dem["areaRaster"]
    m0 = particles["m"].copy()
    momentum0 = m0 * np.array([particles["ux"][0], particles["uy"][0]])

    # expected share of the entrained mass taken from each node: w_i * mass_i / sum_j(w_j * mass_j)
    Lx0, Ly0, _, w0, w1, w2, w3 = DFAtlsC.getCellAndWeights(
        particles["x"][0], particles["y"][0], ncols, nrows, csz, interpOption
    )
    w = np.array([w0, w1, w2, w3])
    nodes = [(Ly0, Lx0), (Ly0, Lx0 + 1), (Ly0 + 1, Lx0), (Ly0 + 1, Lx0 + 1)]
    massNode = np.array([w[i] * entrMass0[n] * area[n] for i, n in enumerate(nodes)])
    share = massNode / massNode.sum()

    # frictType 2: coulomb
    particles, force, fields = DFAfunC.computeForceC(cfgGen, particles, fields, dem, 2, 1, 1)
    dm = force["dM"][0]
    assert dm > 0
    # dm is small compared to the available mass: no node is emptied (no clamping)
    assert dm < massNode.sum()

    removed = (entrMass0 - fields["entrMassRaster"]) * area
    for i, n in enumerate(nodes):
        assert np.isclose(removed[n], share[i] * dm)
    # only the 4 nodes around the particle are changed, a node without mass is not changed
    assert np.isclose(removed.sum(), dm)
    assert removed[0, 1] == 0
    if interpOption == 0:
        # nearest neighbour: only one node is used
        assert np.count_nonzero(removed) == 1
    else:
        assert np.count_nonzero(removed) == 3

    # mass conservation: particle mass + entrainable mass is constant
    assert np.isclose(
        particles["m"].sum() + (fields["entrMassRaster"] * area).sum(), m0.sum() + (entrMass0 * area).sum()
    )
    # momentum conservation: the entrained mass is at rest
    momentum = particles["m"] * np.array([particles["ux"][0], particles["uy"][0]])
    assert np.allclose(momentum, momentum0)


@pytest.mark.parametrize("interpOption", [0, 2])
def test_computeForceC_entrainmentNearestNode(interpOption):
    """adaptSfcEntrainment = 0: entrainable mass is read and removed at the nearest node (indXDEM, indYDEM),
    independent of interpOption"""
    cfgGen, particles, dem, fields = _entrainmentSetup(interpOption, adaptSfcEntrainment=0)
    # nearest node with entrainable mass of 20 kg/m² (the particle is in the cell of the lower left node,
    # indXDEM/indYDEM decide which node is used)
    particles["indYDEM"] = np.array([1], dtype=np.int32)
    entrMass0 = fields["entrMassRaster"].copy()
    area = dem["areaRaster"]
    m0 = particles["m"].copy()

    particles, force, fields = DFAfunC.computeForceC(cfgGen, particles, fields, dem, 2, 1, 1)
    dm = force["dM"][0]
    assert dm > 0

    removed = (entrMass0 - fields["entrMassRaster"]) * area
    assert np.isclose(removed[1, 0], dm)
    assert np.count_nonzero(removed) == 1
    assert np.isclose(
        particles["m"].sum() + (fields["entrMassRaster"] * area).sum(), m0.sum() + (entrMass0 * area).sum()
    )

    # the entrained mass depends on the nearest node value only (here: twice the value of node [0, 0])
    cfgGen2, particles2, dem2, fields2 = _entrainmentSetup(interpOption, adaptSfcEntrainment=0)
    fields2["entrMassRaster"][0, 0] = 20.0
    particles2, force2, fields2 = DFAfunC.computeForceC(cfgGen2, particles2, fields2, dem2, 2, 1, 1)
    assert np.isclose(force2["dM"][0], dm)


def test_updateInitialVelocity():
    particles = {
        "x": np.array([10.0], dtype=np.float64),
        "y": np.array([10.0], dtype=np.float64),
        "ux": np.array([0.0], dtype=np.float64),
        "uy": np.array([0.0], dtype=np.float64),
        "uz": np.array([0.0], dtype=np.float64),
        "nPart": 1,
        "velocityMag": np.array([0.0], dtype=np.float64),
    }

    # incline plane
    dem = {
        "header": {"nrows": 5, "ncols": 5, "cellsize": 5},
        "rasterData": np.array(
            [
                [100, 100, 100, 100, 100],
                [95, 95, 95, 95, 95],
                [90, 90, 90, 90, 90],
                [85, 85, 85, 85, 85],
                [80, 80, 80, 80, 80],
            ],
            dtype=np.float64,
        ),
    }

    cfg = configparser.ConfigParser()
    cfg["GENERAL"] = {"interpOption": "2"}

    velocityMag = 10.0
    dem = geoTrans.getNormalMesh(dem, num=1)

    particlesTest = {
        "x": np.array([10.0]),
        "y": np.array([10.0]),
        "ux": np.array([0.0]),
        "uy": np.array([np.sqrt(50)]),
        "uz": np.array([-np.sqrt(50)]),
        "nPart": 1,
        "velocityMag": np.array([velocityMag]),
    }

    particlesVelocity = DFAfunC.updateInitialVelocity(cfg["GENERAL"], particles, dem, velocityMag)
    for key in particlesTest:
        assert np.isclose(particlesTest[key], particlesVelocity[key], atol=1e-4)
    assert (
        DFAtls.norm(particlesVelocity["ux"], particlesVelocity["uy"], particlesVelocity["uz"]) == velocityMag
    )

    # flat plane
    dem["rasterData"] = np.ones((dem["header"]["ncols"], dem["header"]["nrows"]), dtype=np.float64)
    dem = geoTrans.getNormalMesh(dem, num=1)
    particlesTest = {
        "x": np.array([10.0]),
        "y": np.array([10.0]),
        "ux": np.array([0.0]),
        "uy": np.array([0.0]),
        "uz": np.array([0.0]),
        "nPart": 1,
        "velocityMag": np.array([0.0]),
    }

    particlesVelocity = DFAfunC.updateInitialVelocity(cfg["GENERAL"], particles, dem, velocityMag)
    for key in particlesTest:
        assert np.isclose(particlesTest[key], particlesVelocity[key], atol=1e-3)


def _setupEntrainment(xPart, yPart, mPart, uMagPart, entrMass, detRate, **cfgOverrides):
    """Set up computeForceC inputs for entrainment tests on a flat 4x4 DEM (cellsize 5, cell area 25 m2)

    Particles move in x direction, have h = 1 m and rho = 2000 kg/m3 (particle area = m / 2000).
    entrMass and detRate are dictionaries {(row, col): value} for the entrainment and detrainment rasters.
    """
    cfg = configparser.ConfigParser()
    cfg["GENERAL"] = _getForceCfgDict()
    for key, value in cfgOverrides.items():
        cfg["GENERAL"][key] = str(value)

    nrows = 4
    ncols = 4
    csz = 5
    nPart = len(xPart)
    uMag = np.array(uMagPart, dtype=np.float64)
    particles = {
        "nPart": nPart,
        "x": np.array(xPart, dtype=np.float64),
        "y": np.array(yPart, dtype=np.float64),
        "z": np.zeros(nPart, dtype=np.float64),
        "ux": uMag.copy(),
        "uy": np.zeros(nPart, dtype=np.float64),
        "uz": np.zeros(nPart, dtype=np.float64),
        "m": np.array(mPart, dtype=np.float64),
        "h": np.ones(nPart, dtype=np.float64),
        "dt": 0.1,
        "ID": np.arange(nPart, dtype=np.int64),
        # specific enthalpy of 5000 J/kg for the wet snow friction model
        "totalEnthalpy": 0.5 * uMag * uMag + 5000.0,
        "indXDEM": np.round(np.array(xPart) / csz).astype(np.int32),
        "indYDEM": np.round(np.array(yPart) / csz).astype(np.int32),
    }
    dem = {
        "header": {"cellsize": csz, "nrows": nrows, "ncols": ncols},
        "rasterData": np.ones((nrows, ncols)),
        "Nx": np.zeros((nrows, ncols)),
        "Ny": np.zeros((nrows, ncols)),
        "Nz": np.ones((nrows, ncols)),
        "areaRaster": csz * csz * np.ones((nrows, ncols)),
        "outOfDEM": np.zeros((nrows * ncols,), dtype=bool),
    }
    fields = {
        "Vx": np.zeros((nrows, ncols), dtype=np.float64),
        "Vy": np.zeros((nrows, ncols), dtype=np.float64),
        "Vz": np.zeros((nrows, ncols), dtype=np.float64),
        "entrMassRaster": np.zeros((nrows, ncols), dtype=np.float64),
        "entrEnthRaster": 30000.0 * np.ones((nrows, ncols), dtype=np.float64),
        "muField": np.zeros((nrows, ncols), dtype=np.float64),
        "xiField": np.zeros((nrows, ncols), dtype=np.float64),
        "detRaster": np.zeros((nrows, ncols), dtype=np.float64),
        "cResRaster": np.zeros((nrows, ncols), dtype=np.float64),
    }
    for (row, col), value in entrMass.items():
        fields["entrMassRaster"][row, col] = value
    for (row, col), value in detRate.items():
        fields["detRaster"][row, col] = value
    return cfg["GENERAL"], particles, fields, dem


# three particles in three different cells: one with entrainment, one with entrainment and detrainment,
# one with detrainment only. The available mass is never exhausted, so nothing is rationed.
UNCONTENDED = {
    "xPart": [5.0, 10.0, 15.0],
    "yPart": [5.0, 10.0, 5.0],
    "mPart": [20000.0, 10000.0, 20000.0],
    "uMagPart": [10.0, 20.0, 10.0],
    "entrMass": {(1, 1): 10.0, (2, 2): 5.0},
    "detRate": {(2, 2): 30.0, (1, 3): 20.0},
}


# reference values recorded from the implementation before the per-cell rationing of entrained mass was
# introduced. With enough entrainable mass the results must not change.
@pytest.mark.parametrize(
    "entrType, frictType, cfgOverrides, expected",
    [
        (
            1,
            2,
            {"entEroEnergy": 2000},
            {
                "dM": [15.2055, 15.2055, 0.0],
                "dMDet": [0.0, -0.7500000000000001, -2.0],
                "m": [20015.2055, 10014.4555, 19998.0],
                "ux": [9.992403025789567, 19.96963517124037, 10.0],
                "totalEnthalpy": [5050.0, 5200.0, 5050.0],
                "forceFrict": [3041.1, 760.275, 3041.1],
                "entrMassRaster": [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 9.39178, 0.0, 0.0],
                    [0.0, 0.0, 4.39178, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            },
        ),
        (
            2,
            2,
            {},
            {
                "dM": [100.0, 25.0, 0.0],
                "dMDet": [0.0, -0.7500000000000001, -2.0],
                "m": [20100.0, 10024.25, 19998.0],
                "ux": [9.950248756218905, 19.950124688279303, 10.0],
                "totalEnthalpy": [5050.0, 5200.0, 5050.0],
                "forceFrict": [500.0, 125.0, 3041.1],
                "entrMassRaster": [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 6.0, 0.0, 0.0],
                    [0.0, 0.0, 4.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            },
        ),
        (
            2,
            2,
            {"bedShearStrength": 2900},
            {
                "dM": [14.10999999999999, 3.5274999999999976, 0.0],
                "dMDet": [0.0, -0.7500000000000001, -2.0],
                "m": [20014.11, 10002.7775, 19998.0],
                "ux": [9.992949973793488, 19.992947487773687, 10.0],
                "totalEnthalpy": [5050.0, 5200.0, 5050.0],
                "forceFrict": [2900.0, 725.0, 3041.1],
                "entrMassRaster": [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 9.4356, 0.0, 0.0],
                    [0.0, 0.0, 4.8589, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            },
        ),
        (
            1,
            4,
            {"entEroEnergy": 2000},
            {
                "dM": [14.294555306992246, 21.652055306992246, 0.0],
                "dMDet": [0.0, -0.7500000000000001, -2.0],
                "m": [20014.29455530699, 10020.902055306993, 19998.0],
                "ux": [9.992857827055813, 19.956789449109785, 10.0],
                "totalEnthalpy": [5067.81972149575, 5253.5810831038625, 5050.0],
                "forceFrict": [2858.9110613984494, 1082.6027653496124, 2858.9110613984494],
                "entrMassRaster": [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 9.42821778772031, 0.0, 0.0],
                    [0.0, 0.0, 4.133917787720311, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            },
        ),
        (
            2,
            4,
            {},
            {
                "dM": [100.0, 25.0, 0.0],
                "dMDet": [0.0, -0.7500000000000001, -2.0],
                "m": [20100.0, 10024.25, 19998.0],
                "ux": [9.950248756218905, 19.950124688279303, 10.0],
                "totalEnthalpy": [5174.12935323383, 5261.845386533666, 5050.0],
                "forceFrict": [500.0, 125.0, 2858.9110613984494],
                "entrMassRaster": [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 6.0, 0.0, 0.0],
                    [0.0, 0.0, 4.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            },
        ),
        (
            1,
            2,
            {"entEroEnergy": 0, "entShearResistance": 100, "entDefResistance": 10},
            {
                "dM": [31.6227766016838, 22.360679774997898, 0.0],
                "dMDet": [0.0, -0.7500000000000001, -2.0],
                "m": [20031.622776601685, 10021.610679774998, 19998.0],
                "ux": [9.980961586417603, 19.95310253878801, 10.0],
                "totalEnthalpy": [5050.0, 5200.0, 5050.0],
                "forceFrict": [3041.1, 760.275, 3041.1],
                "entrMassRaster": [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 8.735088935932648, 0.0, 0.0],
                    [0.0, 0.0, 4.105572809000084, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            },
        ),
    ],
)
def test_computeForceCEntrainmentUncontended(entrType, frictType, cfgOverrides, expected):
    """Entrainment and detrainment results if the available mass is not exhausted"""
    cfg, particles, fields, dem = _setupEntrainment(**UNCONTENDED, **cfgOverrides)
    particles, force, fields = DFAfunC.computeForceC(cfg, particles, fields, dem, frictType, entrType, 1)
    result = {
        "dM": force["dM"],
        "dMDet": force["dMDet"],
        "m": particles["m"],
        "ux": particles["ux"],
        "totalEnthalpy": particles["totalEnthalpy"],
        "forceFrict": force["forceFrict"],
        "entrMassRaster": fields["entrMassRaster"],
    }
    for key, value in expected.items():
        assert np.allclose(result[key], value, rtol=1e-10, atol=1e-12), key


# rationing of the entrained mass per cell is only applied to the TJEM model (entrType 2) for now,
# see TODO in computeForceC. Extend these tests to samosAT (entrType 1) when it is enabled there.
# three overlapping particles (10 m2 each) in one 25 m2 cell with 10 kg/m2 (250 kg) of entrainable mass
CONTESTED = {
    "xPart": [5.0, 5.5, 6.0],
    "yPart": [5.0, 5.0, 5.0],
    "mPart": [20000.0, 20000.0, 20000.0],
    "uMagPart": [10.0, 10.0, 10.0],
    "entrMass": {(1, 1): 10.0},
    "detRate": {},
}


def test_computeForceCEntrainmentRationing():
    """Particles in one cell together cannot entrain more than the cell holds"""
    cfg, particles, fields, dem = _setupEntrainment(**CONTESTED)
    mIni = particles["m"].copy()
    particles, force, fields = DFAfunC.computeForceC(cfg, particles, fields, dem, 2, 2, 1)

    available = 10.0 * 25.0
    dM = np.asarray(force["dM"])
    # each particle requests 100 kg (mass under the particle), so the available mass is shared equally
    assert np.allclose(dM, available / 3, rtol=1e-12)
    assert np.sum(dM) == pytest.approx(available, rel=1e-12)
    assert np.allclose(particles["m"], mIni + dM, rtol=1e-12)
    assert np.allclose(fields["entrMassRaster"], 0.0, atol=1e-12)


def test_computeForceCEntrainmentRationingProportional():
    """The entrained mass is rationed proportionally to the requested mass, independent of particle order"""
    kwargs = {
        "xPart": [5.0, 5.5, 6.0],
        "yPart": [5.0, 5.0, 5.0],
        "mPart": [20000.0, 10000.0, 30000.0],
        "uMagPart": [10.0, 20.0, 5.0],
        "detRate": {},
    }
    # requested mass with plenty of entrainable mass: nothing is rationed, cap under the particle inactive
    cfg, particles, fields, dem = _setupEntrainment(entrMass={(1, 1): 1e6}, **kwargs)
    particles, force, fields = DFAfunC.computeForceC(cfg, particles, fields, dem, 2, 2, 1)
    # requested mass is capped by the mass available under each particle (10 kg/m2 * particle area)
    requested = np.minimum(np.asarray(force["dM"]), 10.0 * np.array(kwargs["mPart"]) / 2000.0)
    available = 10.0 * 25.0
    assert np.sum(requested) > available

    dMByOrder = []
    for order in [np.arange(3), np.arange(3)[::-1]]:
        orderedKwargs = dict(kwargs)
        for key in ["xPart", "yPart", "mPart", "uMagPart"]:
            orderedKwargs[key] = [kwargs[key][i] for i in order]
        cfg, particles, fields, dem = _setupEntrainment(entrMass={(1, 1): 10.0}, **orderedKwargs)
        particles["ID"] = order.astype(np.int64)
        particles, force, fields = DFAfunC.computeForceC(cfg, particles, fields, dem, 2, 2, 1)
        dM = np.asarray(force["dM"])
        dMByOrder.append(dM[np.argsort(particles["ID"])])
        assert np.sum(dM) == pytest.approx(available, rel=1e-12)

    for dM in dMByOrder:
        assert np.allclose(dM, requested * available / np.sum(requested), rtol=1e-12)


def test_computeForceCEntrainmentSingleParticleCappedAtCell():
    """The footprint of a large particle (30 m2) exceeds the cell area (25 m2)"""
    cfg, particles, fields, dem = _setupEntrainment(
        xPart=[5.0],
        yPart=[5.0],
        mPart=[60000.0],
        uMagPart=[10.0],
        entrMass={(1, 1): 10.0},
        detRate={},
    )
    particles, force, fields = DFAfunC.computeForceC(cfg, particles, fields, dem, 2, 2, 1)
    # the mass under the particle (300 kg) is requested, only 250 kg are in the cell
    assert force["dM"][0] == pytest.approx(250.0, rel=1e-12)
    assert fields["entrMassRaster"][1, 1] == pytest.approx(0.0, abs=1e-12)


def test_computeForceCEntrainmentRationedEnergyLossAndEnthalpy():
    """Energy loss and wet snow enthalpy use the rationed mass, enthalpy is computed before detrainment"""
    mIni = 60000.0
    uIni = 10.0
    areaPart = mIni / 2000.0
    cfg, particles, fields, dem = _setupEntrainment(
        xPart=[5.0],
        yPart=[5.0],
        mPart=[mIni],
        uMagPart=[uIni],
        entrMass={(1, 1): 10.0},
        detRate={(1, 1): 10.0},
        entShearResistance=1000,
        entDefResistance=0,
    )
    enthalpyIni = particles["totalEnthalpy"][0]
    particles, force, fields = DFAfunC.computeForceC(cfg, particles, fields, dem, 4, 2, 1)

    # 300 kg (mass under the particle) are requested but only 250 kg are available
    scale = 250.0 / (10.0 * areaPart)
    dm = 250.0
    # energy loss area is rationed in the same way as the mass
    dEnergy = areaPart * scale * 1000.0
    mAfterEnt = mIni + dm
    dis = 1.0 - dEnergy / (0.5 * mAfterEnt * (uIni * uIni + 1e-6))
    uxExpected = uIni * mIni / mAfterEnt * dis
    # detrained mass: detCell / uMag * dt * areaPart
    dmDet = -10.0 / uIni * 0.1 * areaPart

    assert force["dM"][0] == pytest.approx(dm, rel=1e-12)
    assert force["dMDet"][0] == pytest.approx(dmDet, rel=1e-12)
    assert particles["ux"][0] == pytest.approx(uxExpected, rel=1e-12)
    assert particles["m"][0] == pytest.approx(mAfterEnt + dmDet, rel=1e-12)
    # enthalpy is averaged with the mass after entrainment, before detrainment
    enthalpyExpected = (enthalpyIni * mIni + 30000.0 * dm) / mAfterEnt
    assert particles["totalEnthalpy"][0] == pytest.approx(enthalpyExpected, rel=1e-12)


def test_computeForceCEntrainmentRationingOnlyTjem():
    """samosAT is not rationed yet (remove this part once it is enabled, see TODO in computeForceC)"""
    available = 10.0 * 25.0
    cfg, particles, fields, dem = _setupEntrainment(**CONTESTED, entEroEnergy=100)
    particles, force, fields = DFAfunC.computeForceC(cfg, particles, fields, dem, 2, 1, 1)
    assert np.sum(force["dM"]) > available


"""
TODO: When calling pytest, the following function raises an error ("Fatal Python error: Aborted")
(see issue #1002?)

def test_updateFieldsC():
    cfg = configparser.ConfigParser()
    cfg['GENERAL'] = {'rho': '200.',
                      'interpOption': '2'}
    header = {}
    header['nrows'] = 5
    header['ncols'] = 5
    header['cellsize'] = 1
    dem = {}
    dem['header'] = header
    dem['areaRaster'] = 25 * np.ones((header['nrows'], header['ncols']))

    particles = {}

    particles['m'] = np.array([100., 100., 100., 100.])
    particles['dmDet'] = np.array([1., 1., 1., 1.])
    particles['x'] = np.array([2., 1., 2., 1.])
    particles['y'] = np.array([2., 2., 1., 1.])
    particles['ux'] = np.array([10., 10., 10., 10.])
    particles['uy'] = np.array([10., 10., 10., 10.])
    particles['uz'] = np.array([10., 10., 10., 10.])
    particles['trajectoryAngle'] = np.array([10., 10., 10., 10.])

    fields = {}
    fields['computeTA'] = False
    fields['computeKE'] = False
    fields['computeP'] = False
    fields['pfv'] = np.zeros((1, 1))
    fields['ppr'] = np.zeros((1, 1))
    fields['pft'] = np.zeros((1, 1))
    fields['pta'] = np.zeros((1, 1))
    fields['pke'] = np.zeros((header['nrows'], header['ncols']))
    fields['dmDet'] = np.zeros((header['nrows'], header['ncols']))
    fields['dmDet'][[1, 2, 2], [0, 1, 2]] = 3
#    print(fields['dmDet'])
    dmDet_calculated = np.copy(fields['dmDet'])
    dmDet_calculated[[2, 1, 2, 1], [2, 2, 1, 1]] += 1
    particles, fields = DFAfunC.updateFieldsC(cfg['GENERAL'], particles, dem, fields)
#    print(fields['dmDet'])
#    print(dmDet_calculated)
    atol = 1e-10
    assert np.allclose(fields['dmDet'], dmDet_calculated, atol=atol)
    
    particles['x'] = np.array([2.5, 1.5, 2.5, 1.5])
    particles['y'] = np.array([2.5, 2.5, 1.5, 1.5])
    fields['dmDet'] = np.zeros((header['nrows'], header['ncols']))
    dmDet_calculated2 = np.array([[0, 0, 0, 0, 0],
                                  [0, 0.25, 0.5, 0.25, 0],
                                  [0, 0.5, 1, 0.5, 0],
                                  [0, 0.25, 0.5, 0.25, 0],
                                  [0, 0, 0, 0, 0]])
    particles, fields = DFAfunC.updateFieldsC(cfg['GENERAL'], particles, dem, fields)
    atol = 1e-10
    assert np.allclose(fields['dmDet'], dmDet_calculated2, atol=atol)
#    print(fields['dmDet'])
    """
