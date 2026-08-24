# DEPRECATED -- re-exports config.py so legacy `from setup_pipeline import *`
# keeps working. Do not add anything here; edit config.py instead.
import sys, os
sys.path.insert(0, '/mnt/DATA/coding/LIMhighz_JWST')
from config import (BASE as NEW_BASE, GALLUMI_DIR, MP_DIR, CLASS_DIR,
                    ANALYSIS_DIR, DATA_DIR as JWST_DIR, fig_dir)
import numpy as np
import matplotlib.pyplot as plt


def FIG_DIR_notebook(nb):
    return fig_dir(str(nb))
