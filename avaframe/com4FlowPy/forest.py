import numpy as np
import avaframe.in2Trans.rasterUtils as ru
import pathlib

forestPath = "/home/paula/data/isswThalweg/RogersPass/Inputs/RES/forest_10m.tif"

out = pathlib.Path("/home/paula/data/isswThalweg/RogersPass/Inputs/RES/forestNormalized")

forestD = ru.readRaster(forestPath)

forest = forestD["rasterData"] / 100

ru.writeResultToRaster(forestD["header"], forest, out, flip=True)