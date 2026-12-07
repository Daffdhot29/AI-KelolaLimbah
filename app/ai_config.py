from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer, BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
from threading import Thread
import asyncio
from langfuse import Langfuse 

MODEL_NAME="Qwen/Qwen2.5-3B-Instruct"

