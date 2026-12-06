import os 
import numpy as np 
from typing import Optional, Sequence,Dict,Type 
from pydantic.main import BaseModel
from trulens.core import TruSession, Feedback,Selector 
from trulens.feedback import LLMProvider
from trulens.core.database.connector.default import DefaultDBConnector
from trulens.feedback.dummy.endpoint import DummyEndpoint

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
_DB_PATH  = os.path.join(_BASE_DIR, "data", "trulens_eval.sqlite")
os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
_connector = DefaultDBConnector(database_url=f"sqlite:///{_DB_PATH}")
tru = TruSession(connector=_connector)
print(f"[TruLens] DB tersimpan di: {_DB_PATH}")

class QwenLocalProvider(LLMProvider) : 
    model_engine : str = ""

    def __init__(self,**kwargs) : 
        kwargs["endpoint"] = DummyEndpoint()
        super().__init__(**kwargs)

    def _create_chat_completion( self, prompt: Optional[str] = None, messages: Optional[Sequence[Dict]] = None,response_format: Optional[Type] = None,**kwargs) -> str:
        