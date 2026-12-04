import os 
import numpy as np 
from typing import Optional, Sequence,Dict,Type 
from trulens.core import TruSession, Feedback,Selector 
from trulens.core.database.connector.default import DefaultDBConnector

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
_DB_PATH = 