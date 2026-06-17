# ******************************************************************************
# *
# * Authors:     Yunior C. Fonseca Reyna
# *
# * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 3 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# ******************************************************************************

import glob
import os
import pickle
import shlex
import numpy as np

from pwem.objects import Transform
from pyworkflow.constants import BETA
import pyworkflow.protocol.params as params
from pyworkflow.utils import Message
from pwem.protocols import EMProtocol
import tomo.constants as tomoConst
from tomo.objects import (
    Coordinate3D,
    CTFTomo,
    CTFTomoSeries,
    SetOfCoordinates3D,
    SetOfCTFTomoSeries,
    SetOfTiltSeries,
    SetOfTomograms,
    Tomogram,
)

from nextpyp import Plugin
from nextpyp.constants import PYP


class ProtNextPypTomoPreprocessDetect(EMProtocol):
    """
    Run nextPYP tomography pre-processing and particle detection.
    """

    _label = "nextPYP tomo preprocess and detect"
    _devStatus = BETA

    # -------------------------- DEFINE param functions ----------------------

    def _defineParams(self, form):
        """
        Define protocol parameters.
        """
        form.addSection(label=Message.LABEL_INPUT)

        form.addParam('inputSet',
                      params.PointerParam,
                      pointerClass='SetOfTiltSeries',
                      label='Input set of tilt-series',
                      help='Input set of tilt-series')

        form.addParam(
            "scopePixel",
            params.FloatParam,
            default=2.1,
            label="Pixel size",
            important=True,
            help="Pixel size in Angstroms."
        )

        form.addParam(
            "scopeVoltage",
            params.IntParam,
            default=300,
            label="Voltage",
            important=True,
            help="Microscope voltage in kV."
        )

        form.addSection(label='Preprocessing')
        form.addParam(
            "ctfMaxRes",
            params.FloatParam,
            default=5.0,
            label="CTF max resolution",
            help="Maximum resolution for CTF estimation."
        )

        form.addParam(
            "tomoRecBinning",
            params.IntParam,
            default=12,
            label="Tomogram reconstruction binning",
            help="Binning used for tomogram reconstruction."
        )

        form.addParam(
            "tomoRecThickness",
            params.IntParam,
            default=3072,
            label="Tomogram reconstruction thickness",
            help="Thickness used for tomogram reconstruction."
        )

        form.addParam(
            "slurmTasks",
            params.IntParam,
            default=42,
            label="SLURM tasks",
            help="Number of SLURM tasks passed to nextPYP."
        )

        form.addParam(
            "slurmMemory",
            params.IntParam,
            default=420,
            label="SLURM memory",
            help="SLURM memory passed to nextPYP."
        )

        form.addSection(label="Particle detection")

        form.addParam(
            "tomoSpkRad",
            params.IntParam,
            default=80,
            label="Particle radius",
            help="Particle radius used by nextPYP particle detection."
        )

        form.addParam(
            "tomoSpkStdtimesCont3d",
            params.FloatParam,
            default=2.0,
            label="Contamination std times",
            help="Value for -tomo_spk_stdtimes_cont_3d."
        )

        form.addParam(
            "tomoSpkMinSize3d",
            params.IntParam,
            default=60,
            label="Minimum size 3D",
            help="Value for -tomo_spk_min_size_3d."
        )

        form.addParam(
            "tomoSpkDilation3d",
            params.IntParam,
            default=100,
            label="Dilation 3D",
            help="Value for -tomo_spk_dilation_3d."
        )

        form.addParam(
            "tomoSpkRadiustimes3d",
            params.FloatParam,
            default=2.0,
            label="Radius times 3D",
            help="Value for -tomo_spk_radiustimes_3d."
        )

        form.addParam(
            "tomoSpkStdtimesFilt3d",
            params.FloatParam,
            default=2.0,
            label="Filter std times 3D",
            help="Value for -tomo_spk_stdtimes_filt_3d."
        )

        form.addParam(
            "tomoSpkDetectionWidth3d",
            params.FloatParam,
            default=40.0,
            label="Detection width 3D",
            help="Value for -tomo_spk_detection_width_3d."
        )

    # --------------------------- STEPS functions -----------------------------

    def _insertAllSteps(self):
        self._insertFunctionStep(self.tsPrepare, needsGPU=False)
        self._insertFunctionStep(self.preprocessingStep, needsGPU=True)
        self._insertFunctionStep(self.detectionStep, needsGPU=True)
        self._insertFunctionStep(self.outputStep, needsGPU=False)

    def tsPrepare(self):
        inputTs = self.inputSet.get()

        nextpypPath = os.path.abspath(self._getExtraPath("nextpyp"))
        tsPath = os.path.join(nextpypPath, "tiltseries")

        os.makedirs(tsPath, exist_ok=True)

        for ts in inputTs.iterItems(iterate=False):
            firstItem = ts.getFirstItem()
            fileName = firstItem.getFileName() if firstItem is not None else None

            if not fileName:
                continue

            fileName = os.path.realpath(fileName)

            baseName, extension = os.path.splitext(os.path.basename(fileName))
            linkName = os.path.join(tsPath, baseName + extension)

            if not os.path.lexists(linkName):
                os.symlink(fileName, linkName)

            tiltAngles, acquisitionOrder = self._getTiltSeriesMetadata(ts)

            self._writeNextPypList(
                os.path.join(tsPath, baseName + ".rawtlt"),
                tiltAngles,
                "%.2f"
            )

            self._writeNextPypList(
                os.path.join(tsPath, baseName + ".order"),
                acquisitionOrder,
                "%d"
            )

    def preprocessingStep(self):
        """
        Run nextPYP Step 2: tomography pre-processing.
        """

        nextpypPath = os.path.abspath(self._getExtraPath("nextpyp"))
        tsPath = os.path.join(nextpypPath, "tiltseries")
        dataPath = os.path.join(tsPath, "*.mrc")

        if not os.path.isdir(tsPath):
            raise Exception("Tilt series folder does not exist: %s" % tsPath)

        matchedFiles = glob.glob(dataPath)

        if not matchedFiles:
            raise Exception("No files found for data path pattern: %s" % dataPath)

        self.info("Using data path pattern for nextPYP: %s" % dataPath)
        self.info("Found %d input file(s) for nextPYP." % len(matchedFiles))

        for matchedFile in matchedFiles:
            self.info("Input tilt series: %s" % matchedFile)

        args = [
            "-data_path=%s" % self._quote(dataPath),
            "-data_mode tomo",
            "-scope_pixel %s" % self.scopePixel.get(),
            "-scope_voltage %s" % self.scopeVoltage.get(),
            "-movie_no_frames",
            "-ctf_max_res %s" % self.ctfMaxRes.get(),
            "-no-tomo_ali_format",
            "-tomo_rec_binning %s" % self.tomoRecBinning.get(),
            "-tomo_rec_thickness %s" % self.tomoRecThickness.get(),
            "-tomo_rec_erase_fiducials",
            "-slurm_tasks %s" % self.slurmTasks.get(),
            "-slurm_memory %s" % self.slurmMemory.get(),
        ]

        self._runPyp(args)

    def detectionStep(self):
        """
        Run nextPYP Step 3: particle detection.
        """

        args = [
            "-tomo_spk_method auto",
            "-tomo_spk_rad %s" % self.tomoSpkRad.get(),
            "-tomo_spk_stdtimes_cont_3d %s" % self.tomoSpkStdtimesCont3d.get(),
            "-tomo_spk_min_size_3d %s" % self.tomoSpkMinSize3d.get(),
            "-tomo_spk_dilation_3d %s" % self.tomoSpkDilation3d.get(),
            "-tomo_spk_radiustimes_3d %s" % self.tomoSpkRadiustimes3d.get(),
            "-tomo_spk_inhibit_3d",
            "-tomo_spk_stdtimes_filt_3d %s" % self.tomoSpkStdtimesFilt3d.get(),
            "-tomo_spk_detection_width_3d %s" % self.tomoSpkDetectionWidth3d.get(),
            "-tomo_ali_export",
            "-tomo_ext_coords"
        ]

        self._runPyp(args)

    def outputStep(self):
        nextpypPath = os.path.abspath(self._getExtraPath("nextpyp"))
        mrcPath = os.path.join(nextpypPath, "mrc")
        aliPath = os.path.join(nextpypPath, "ali")
        pklPath = os.path.join(nextpypPath, "pkl")

        inputTsSet = self.inputSet.get()

        aliFilesByName = self._getFilesByBaseName(mrcPath, "*.ali")
        recFilesByName = self._getFilesByBaseName(mrcPath, "*.rec")
        xfFilesByName = self._getFilesByBaseName(aliPath, "*.xf")
        pklFilesByName = self._getFilesByBaseName(pklPath, "*.pkl")

        outputTiltSeries = self._createTomoSet(
            SetOfTiltSeries, "nextpyp_tiltseries.sqlite"
        )
        outputTiltSeries.copyInfo(inputTsSet)
        outputTiltSeries.setSamplingRate(self.scopePixel.get())

        outputTiltSeriesByName = {}

        for ts in inputTsSet.iterItems(iterate=False):
            baseName = self._normalizeNextPypBaseName(
                self._getTiltSeriesBaseName(ts)
            )

            aliFile = aliFilesByName.get(baseName)
            if aliFile is None:
                self.warning("Skipping tilt series without .ali file: %s" % baseName)
                continue

            tsId = self._getTsId(ts, baseName)

            xfFile = xfFilesByName.get(baseName)
            transforms = (
                self._readXfTransforms(
                    xfFile,
                    shiftScale=float(self.tomoRecBinning.get())
                )
                if xfFile else []
            )

            tsOut = outputTiltSeries.ITEM_TYPE()
            tsOut.copyInfo(ts)
            tsOut.setTsId(tsId)
            tsOut.setSamplingRate(self.scopePixel.get())

            outputTiltSeries.append(tsOut)
            outputTiltSeriesByName[baseName] = tsOut
            outputTiltSeriesByName[tsId] = tsOut

            for index, ti in enumerate(ts.iterItems(iterate=False), start=1):
                tiOut = tsOut.ITEM_TYPE()
                tiOut.copyInfo(ti)
                tiOut.setAcquisition(ti.getAcquisition())
                tiOut.setEnabled(ti.isEnabled())

                tiIndex = self._getTiltImageIndex(ti, index)
                tiOut.setLocation(tiIndex, aliFile)

                if 0 < tiIndex <= len(transforms):
                    tiOut.setTransform(transforms[tiIndex - 1])

                tiOut.cleanObjId()
                tsOut.append(tiOut)

            outputTiltSeries.update(tsOut)

        outputTomograms = self._createTomoSet(
            SetOfTomograms, "nextpyp_tomograms.sqlite"
        )
        outputTomograms.setSamplingRate(
            self.scopePixel.get() * self.tomoRecBinning.get()
        )

        outputTomogramsByName = {}

        for baseName, recFile in sorted(recFilesByName.items()):
            inputTs = self._findTiltSeriesByBaseName(inputTsSet, baseName)
            tsId = self._getTsId(inputTs, baseName) if inputTs else baseName

            tomo = Tomogram()
            tomo.setLocation(recFile)
            tomo.setSamplingRate(outputTomograms.getSamplingRate())
            tomo.setTsId(tsId)

            if inputTs is not None and hasattr(inputTs, "getAcquisition"):
                tomo.setAcquisition(inputTs.getAcquisition())

            outputTomograms.append(tomo)
            outputTomogramsByName[baseName] = tomo
            outputTomogramsByName[tsId] = tomo

        outputCtfSeries = self._createTomoSet(
            SetOfCTFTomoSeries, "nextpyp_ctf_tomo_series.sqlite"
        )
        outputCtfSeries.setSetOfTiltSeries(outputTiltSeries)

        for baseName, pklFile in sorted(pklFilesByName.items()):
            outputTs = outputTiltSeriesByName.get(baseName)
            inputTs = self._findTiltSeriesByBaseName(inputTsSet, baseName)

            if outputTs is None:
                self.warning("Skipping CTF without tilt-series match: %s" % pklFile)
                continue

            ctfRows = list(self._iterPklCtfRows(pklFile))

            if not ctfRows:
                continue

            ctfSerie = CTFTomoSeries()
            ctfSerie.setObjId(outputTs.getObjId())
            ctfSerie.setTsId(outputTs.getTsId())
            ctfSerie.setTiltSeries(outputTs)

            outputCtfSeries.append(ctfSerie)

            tiltImages = (
                list(inputTs.iterItems(iterate=False))
                if inputTs is not None else []
            )

            for index, row in enumerate(ctfRows, start=1):
                _, df1, df2, ast, cc, estRes = row[:6]
                ctf = CTFTomo()

                if index <= len(tiltImages):
                    ti = tiltImages[index - 1]
                    tiIndex = self._getTiltImageIndex(ti, index)
                    acqOrder = self._getAcquisitionOrder(ti)
                    acqOrder = int(acqOrder) if acqOrder is not None else tiIndex
                else:
                    tiIndex = index
                    acqOrder = index

                ctf.setIndex(tiIndex)
                ctf.setAcquisitionOrder(acqOrder)
                ctf.setDefocusU(float(df1))
                ctf.setDefocusV(float(df2))
                ctf.setDefocusAngle(float(ast))
                ctf.setFitQuality(float(cc))
                ctf.setResolution(float(estRes))
                ctf.cleanObjId()
                ctfSerie.append(ctf)

        outputCoordinates = self._createTomoSet(
            SetOfCoordinates3D, "nextpyp_coordinates.sqlite"
        )
        outputCoordinates.setPrecedents(outputTomograms)
        outputCoordinates.setSamplingRate(outputTomograms.getSamplingRate())

        for baseName, pklFile in sorted(pklFilesByName.items()):
            tomogram = self._findTomogram(outputTomogramsByName, baseName)

            if tomogram is None:
                self.warning("Skipping coordinates without tomogram match: %s" % pklFile)
                continue

            # self._logPklCoordinateStats(pklFile, tomogram)

            if outputCoordinates.getBoxSize() is None:
                outputCoordinates.setBoxSize(self._getOutputCoordinateBoxSize())

            for x, y, z, radius in self._iterPklCoordinates(pklFile):
                x, y, z = self._convertNextPypBoxCoordinate(tomogram, x, y, z)

                coord = Coordinate3D()
                coord.setVolume(tomogram)
                coord.setPosition(x, y, z, tomoConst.SCIPION)
                coord.cleanObjId()
                outputCoordinates.append(coord)

        outputCoordinates.setBoxSize(self._getOutputCoordinateBoxSize())

        outputs = {}

        if outputTiltSeries.getSize():
            outputs["outputTiltSeries"] = outputTiltSeries

        if outputTomograms.getSize():
            outputTomograms.updateDim()
            outputs["outputTomograms"] = outputTomograms

        if outputCtfSeries.getSize():
            outputs["outputCtfSeries"] = outputCtfSeries

        if outputCoordinates.getSize():
            outputs["outputCoordinates"] = outputCoordinates

        if outputs:
            self._defineOutputs(**outputs)

        if "outputTiltSeries" in outputs:
            self._defineTransformRelation(self.inputSet, outputTiltSeries)

        if "outputTomograms" in outputs:
            self._defineSourceRelation(self.inputSet, outputTomograms)

        if "outputCtfSeries" in outputs:
            self._defineSourceRelation(outputTiltSeries, outputCtfSeries)

        if "outputCoordinates" in outputs:
            self._defineSourceRelation(outputTomograms, outputCoordinates)

    def allowsDelete(self, obj):
        return True

    # --------------------------- UTILS functions -----------------------------

    def _logPklCoordinateStats(self, pklFile, tomogram):
        data = self._loadPklPayload(pklFile)
        boxValues = self._getPklValues(data, "box")

        if boxValues is None:
            self.warning("No box values found in %s" % pklFile)
            return

        coords = np.asarray(boxValues)[:, :4].astype(float)
        xyz = coords[:, :3]
        radius = coords[:, 3]

        self.info("Coordinate debug for %s" % os.path.basename(pklFile))
        self.info("Tomogram dim: %s" % (tomogram.getDim(),))
        self.info("Raw x min/max: %.3f / %.3f" % (xyz[:, 0].min(), xyz[:, 0].max()))
        self.info("Raw y min/max: %.3f / %.3f" % (xyz[:, 1].min(), xyz[:, 1].max()))
        self.info("Raw z min/max: %.3f / %.3f" % (xyz[:, 2].min(), xyz[:, 2].max()))
        self.info("Raw r min/max: %.3f / %.3f" % (radius.min(), radius.max()))

        xDim, yDim, zDim = tomogram.getDim()
        self.info("As corner-origin inside dim: x=%s y=%s z=%s" % (
            bool((xyz[:, 0].min() >= 0) and (xyz[:, 0].max() <= xDim)),
            bool((xyz[:, 1].min() >= 0) and (xyz[:, 1].max() <= yDim)),
            bool((xyz[:, 2].min() >= 0) and (xyz[:, 2].max() <= zDim)),
        ))

        binning = float(self.tomoRecBinning.get())
        xyzBinned = xyz / binning
        self.info("After /binning x min/max: %.3f / %.3f" % (xyzBinned[:, 0].min(), xyzBinned[:, 0].max()))
        self.info("After /binning y min/max: %.3f / %.3f" % (xyzBinned[:, 1].min(), xyzBinned[:, 1].max()))
        self.info("After /binning z min/max: %.3f / %.3f" % (xyzBinned[:, 2].min(), xyzBinned[:, 2].max()))

    def _convertNextPypBoxCoordinate(self, tomogram, x, y, z):
        x = float(x)
        y = float(y)
        z = float(z)

        xDim, yDim, zDim = tomogram.getDim()

        scipionX = x - xDim / 2.0
        scipionY = z - yDim / 2.0
        scipionZ = y - zDim / 2.0

        return scipionX, scipionY, scipionZ

    def _getOutputCoordinateBoxSize(self):
        boxSize = int(round((2.0 * float(self.tomoSpkRad.get())) /
                            float(self.tomoRecBinning.get())))
        return max(boxSize, 3)

    def _getCoordinateScale(self, pklFile, tomogram):
        boxValues = self._getPklValues(self._loadPklPayload(pklFile), "box")

        if boxValues is None or len(boxValues) == 0:
            return 1.0

        coords = np.asarray(boxValues)[:, :3].astype(float)
        maxCoord = coords.max(axis=0)
        dims = tomogram.getDim()

        if dims is None:
            return 1.0

        xDim, yDim, zDim = dims

        if (
                maxCoord[0] > xDim * 1.2 or
                maxCoord[1] > yDim * 1.2 or
                maxCoord[2] > zDim * 1.2
        ):
            return float(self.tomoRecBinning.get())

        return 1.0

    @staticmethod
    def _bottomLeftOrigin(dim):
        return 0, 0, 0

    def _getTiltSeriesMetadata(self, ts):
        tiltAngles = []
        acquisitionOrder = []

        for index, tiltImage in enumerate(ts.iterItems(iterate=False)):
            tiltAngle = self._getTiltAngle(tiltImage)

            if tiltAngle is None:
                raise Exception(
                    "Cannot create .rawtlt file. Missing tilt angle for item %s "
                    "in tilt series %s." % (index + 1, ts.getFileName())
                )

            order = self._getAcquisitionOrder(tiltImage)

            if order is None:
                order = index
            else:
                order = int(order) - 1

            tiltAngles.append(float(tiltAngle))
            acquisitionOrder.append(int(order))

        return tiltAngles, acquisitionOrder

    def _getTiltAngle(self, tiltImage):
        for methodName in ("getTiltAngle", "getAngle"):
            if hasattr(tiltImage, methodName):
                value = getattr(tiltImage, methodName)()

                if value is not None:
                    return value

        acquisition = None

        if hasattr(tiltImage, "getAcquisition"):
            acquisition = tiltImage.getAcquisition()

        if acquisition is not None and hasattr(acquisition, "getTiltAngle"):
            value = acquisition.getTiltAngle()

            if value is not None:
                return value

        return None

    def _getAcquisitionOrder(self, tiltImage):
        for methodName in ("getAcquisitionOrder", "getOrder", "getIndex"):
            if hasattr(tiltImage, methodName):
                value = getattr(tiltImage, methodName)()

                if value is not None:
                    return value

        return None

    def _writeNextPypList(self, fileName, values, fmt):
        with open(fileName, "w") as f:
            for value in values:
                f.write((fmt + "\n") % value)

    def _runPyp(self, args):
        """
        Launch pyp inside the protocol working directory.
        """

        pypProgram = Plugin.getProgram(PYP)
        argsLine = " ".join(args)

        workDir = self._getExtraPath("nextpyp")
        os.makedirs(workDir, exist_ok=True)

        cmd = "cd %s && %s %s" % (
            shlex.quote(workDir),
            shlex.quote(pypProgram),
            argsLine
        )

        self.info("Running nextPYP command:")
        self.info(cmd)

        self.runJob(
            "/bin/bash",
            "-lc %s" % shlex.quote(cmd),
            env=Plugin.getEnviron()
        )

    def _createTomoSet(self, setClass, sqliteName):
        sqlitePath = self._getPath(sqliteName)
        self._cleanSqlite(sqlitePath)
        return setClass.create(self._getPath(), template=sqliteName)

    def _cleanSqlite(self, sqlitePath):
        for suffix in ("", "-journal", "-wal", "-shm"):
            fileName = sqlitePath + suffix

            if os.path.exists(fileName):
                os.remove(fileName)

    def _getFilesByBaseName(self, folder, pattern):
        files = {}

        for fileName in glob.glob(os.path.join(folder, pattern)):
            baseName = self._normalizeNextPypBaseName(
                self._removeExtension(fileName)
            )
            files[baseName] = fileName

        return files

    def _normalizeNextPypBaseName(self, baseName):
        for suffix in ("_bin",):
            if baseName.endswith(suffix):
                return baseName[:-len(suffix)]

        return baseName

    def _getTiltSeriesBaseName(self, ts):
        firstItem = ts.getFirstItem()

        if firstItem is None:
            return self._getTsId(ts, None)

        return self._removeExtension(firstItem.getFileName())

    def _getTiltImageIndex(self, tiltImage, fallbackIndex):
        if hasattr(tiltImage, "getIndex"):
            index = tiltImage.getIndex()

            if index is not None:
                return int(index)

        return fallbackIndex

    def _findTiltSeriesByBaseName(self, inputTsSet, baseName):
        baseName = self._normalizeNextPypBaseName(baseName)

        for ts in inputTsSet.iterItems(iterate=False):
            tsBaseName = self._normalizeNextPypBaseName(
                self._getTiltSeriesBaseName(ts)
            )
            tsId = self._normalizeNextPypBaseName(
                self._getTsId(ts, tsBaseName)
            )

            if baseName in (tsBaseName, tsId):
                return ts

        return None

    def _findTomogram(self, tomogramsByName, baseName):
        if baseName in tomogramsByName:
            return tomogramsByName[baseName]

        for key, tomo in tomogramsByName.items():
            if baseName.startswith(key) or key.startswith(baseName):
                return tomo

        return None

    def _readXfTransforms(self, xfFile, shiftScale=1.0):
        transforms = []

        if not os.path.isfile(xfFile):
            return transforms

        if shiftScale <= 0:
            shiftScale = 1.0

        xfMatrix = np.loadtxt(xfFile, dtype=float, comments="#")
        xfMatrix = np.atleast_2d(xfMatrix)

        for row in xfMatrix:
            matrix = np.eye(3)

            matrix[0, 0] = row[0]
            matrix[1, 0] = row[2]
            matrix[0, 1] = row[1]
            matrix[1, 1] = row[3]

            matrix[0, 2] = row[4] / shiftScale
            matrix[1, 2] = row[5] / shiftScale

            transform = Transform()
            transform.setMatrix(matrix)
            transforms.append(transform)

        return transforms

    def _iterPklCoordinates(self, pklFile):
        data = self._loadPklPayload(pklFile)
        boxValues = self._getPklValues(data, "box")

        if boxValues is None:
            return

        for row in boxValues:
            if len(row) >= 4:
                yield row[0], row[1], row[2], row[3]

    def _iterPklCtfRows(self, pklFile):
        data = self._loadPklPayload(pklFile)
        ctfValues = self._getPklValues(data, "ctf")

        if ctfValues is None:
            return

        for row in ctfValues:
            if len(row) >= 6:
                yield row

    def _loadPklPayload(self, pklFile):
        try:
            data = np.load(pklFile, allow_pickle=True)

            if hasattr(data, "files"):
                return {key: data[key] for key in data.files}

            try:
                return data.item()
            except Exception:
                return data

        except Exception:
            with open(pklFile, "rb") as f:
                return pickle.load(f)

    @staticmethod
    def _getPklValues(data, key):
        if not isinstance(data, dict) or key not in data:
            return None

        value = data[key]

        if hasattr(value, "values"):
            return value.values

        return np.asarray(value)

    def _getTsId(self, ts, fallback):
        if ts is not None and hasattr(ts, "getTsId"):
            tsId = ts.getTsId()

            if tsId:
                return tsId

        return fallback

    @staticmethod
    def _removeExtension(fileName):
        return os.path.splitext(os.path.basename(fileName))[0]

    @staticmethod
    def _quote(value):
        return shlex.quote(str(value))

    # --------------------------- INFO functions ------------------------------

    def _validate(self):
        errors = []

        pypHome = Plugin.getNextPypHome()
        pypConfig = Plugin.getNextPypConfig()
        pypProgram = Plugin.getProgram("pyp")

        if not pypHome:
            errors.append("NEXTPYP_HOME is not configured.")
        elif not os.path.isdir(pypHome):
            errors.append("NEXTPYP_HOME does not exist: %s" % pypHome)

        if not os.path.isfile(pypProgram):
            errors.append("pyp executable was not found: %s" % pypProgram)
        elif not os.access(pypProgram, os.X_OK):
            errors.append("pyp executable is not executable: %s" % pypProgram)

        if not pypConfig:
            errors.append("NEXTPYP_CONFIG is not configured.")
        elif not os.path.isfile(pypConfig):
            errors.append("PYP configuration file was not found: %s" % pypConfig)

        if self.scopePixel.get() <= 0:
            errors.append("Pixel size should be greater than zero.")

        if self.scopeVoltage.get() <= 0:
            errors.append("Voltage should be greater than zero.")

        return errors

    def _summary(self):
        summary = []

        if self.isFinished():
            summary.append("nextPYP tomography pre-processing was launched.")
            summary.append("nextPYP particle detection was launched.")

        return summary

    def _methods(self):
        methods = []

        if self.isFinished():
            methods.append("nextPYP was executed from Scipion using the configured PYP environment.")

        return methods