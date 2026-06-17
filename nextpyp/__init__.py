# **************************************************************************
# *
# * Authors:     Yunior C. Fonseca Reyna (cfonseca@cnb.csic.es)
# *
# * Spanish National Center for Biotechnology
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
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
# **************************************************************************

import os
import shutil

import pyworkflow.utils as pwutils
import pwem

from nextpyp.constants import *


__version__ = "1.0.0"
_logo = "nextpyp_logo.png"
_references = ["nextPYP2023"]


class Plugin(pwem.Plugin):
    _homeVar = NEXTPYP_HOME
    _pathVars = [NEXTPYP_HOME]
    _url = "https://github.com/scipion-em/scipion-em-nextpyp"

    @classmethod
    def _defineVariables(cls):
        cls._defineEmVar(NEXTPYP_HOME, "nextPYP_0.7.3")
        cls._defineVar(NEXTPYP_CONFIG, "")

    @classmethod
    def getNextPypHome(cls):
        return cls.getHome()

    @classmethod
    def getNextPypConfig(cls):
        configPath = cls.getVar(NEXTPYP_CONFIG)

        if not configPath:
            configPath = os.path.join(cls.getNextPypHome(), "config.toml")

        return configPath

    @classmethod
    def getProgram(cls, program=PYP):
        return os.path.join(cls.getNextPypHome(), program)

    @classmethod
    def getEnviron(cls):
        environ = pwutils.Environ(os.environ)

        nextPypHome = cls.getNextPypHome()
        nextPypConfig = cls.getNextPypConfig()

        environ.update(
            {
                "PYP_CONFIG": nextPypConfig,
                "NEXTPYP_HOME": nextPypHome,
                "PATH": nextPypHome,
            },
            position=pwutils.Environ.BEGIN,
        )

        return environ

    @classmethod
    def getDependencies(cls):
        neededProgs = []

        pypProgram = cls.getProgram("pyp")
        if not os.path.exists(pypProgram) and shutil.which("pyp") is None:
            neededProgs.append("pyp")

        return neededProgs

    @classmethod
    def defineBinaries(cls, env):
        pass