from __future__ import annotations

import os 
import numpy as np 
from collections.abc import Iterable
from typing import Optional, Sequence,Dict,Type 
from pydantic.main import BaseModel
from trulens.core import TruSession, Feedback,Selector 
from trulens.feedback import LLMProvider
from trulens.core.database.connector.default import DefaultDBConnector
from trulens.feedback.dummy.endpoint import DummyEndpoint
from app.ai_config import generate_answer

_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
_DB_PATH  = os.path.join(_BASE_DIR, "data", "trulens_eval.sqlite")
os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
_connector = DefaultDBConnector(database_url=f"sqlite:///{_DB_PATH}")
tru = TruSession(connector=_connector)
print(f"[TruLens] DB tersimpan di: {_DB_PATH}")

_provider: Optional[QwenLocalProvider] = None

class QwenLocalProvider(LLMProvider) : 
    model_engine : str = ""

    def __init__(self,**kwargs) : 
        kwargs["endpoint"] = DummyEndpoint()
        super().__init__(**kwargs)

    def _create_chat_completion( self, prompt: Optional[str] = None, messages: Optional[Sequence[Dict]] = None,response_format: Optional[Type] = None,**kwargs) -> str:
        if messages : 
            llm_messages = list(messages) 
        elif prompt : 
            llm_messages = [{"role":"user","content":prompt}]
        else : 
            return ""
        try: 
            result = generate_answer(llm_messages)
            return result or ""
        except Exception as e : 
            print(f"[TruLens/QwenProvider] Error calling LLM: {e}")
            return ""

def _get_provider() -> QwenLocalProvider : 
    global _provider 

    if _provider is None : 
        _provider = QwenLocalProvider()
    return _provider

def mean_score(scores: Iterable[float] | Iterable[tuple[float, float]]) -> float:
    return float(np.mean(list(scores)))

def get_feedback_functions() -> list:
    p = _get_provider()

    f_answer_relevance = (Feedback(p.relevance_with_cot_reasons, name="Answer Relevance").on_input_output())

    f_context_relevance = (Feedback(p.context_relevance_with_cot_reasons, name="Context Relevance").on_input().on({"context": Selector(function_name="retrieve_chunk", function_attribute="return")}).aggregate(mean_score))

    f_groundedness = (
        Feedback(p.groundedness_measure_with_cot_reasons, name="Groundedness")
        .on({
            "source": Selector(function_name="retrieve_context", function_attribute="return"),
            "statement": Selector.select_record_output()
        })
    )

    f_coherence = Feedback(p.coherence_with_cot_reasons, name="Coherence").on_output()
    f_conciseness = Feedback(p.conciseness_with_cot_reasons, name="Conciseness").on_output()
    f_helpfulness = Feedback(p.helpfulness_with_cot_reasons, name="Helpfulness").on_output()

    return [
        f_answer_relevance,
        f_context_relevance,
        f_groundedness,
        f_coherence,
        f_conciseness,
        f_helpfulness,
    ]
