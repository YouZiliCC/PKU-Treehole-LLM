#!/usr/bin/env python3
"""
FastAPI Inference Server for Qwen3.8-27B-Treehole (Merged Model, Text + Native Vision).
Optimized for sc1 (Tesla V100-PCIE-16GB x4, CUDA 12.6, sm_70) reading directly from /ocean.
Supports TREEHOLE_LOAD_MODE=nf4 (default, ~17GB across 2xV100, fast & accurate) | int8 | fp16.
"""

import os
import io
import re
import time
import base64
import asyncio
import logging
from typing import List, Optional

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from PIL import Image
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
import uvicorn

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("treehole-llm")

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/ocean/yzl/pku_treehole/merged_treehole_27b_v3",
)
MODEL_NAME = os.environ.get("TREEHOLE_MODEL_NAME", "Qwen3.8-27B-Treehole-v3")
LOAD_MODE = os.environ.get("TREEHOLE_LOAD_MODE", "nf4").lower()  # nf4 | int8 | fp16
API_KEY = os.environ.get("TREEHOLE_LLM_KEY", "change-me-in-env")
HOST = os.environ.get("TREEHOLE_LLM_HOST", "127.0.0.1")
PORT = int(os.environ.get("TREEHOLE_LLM_PORT", "8010"))

app = FastAPI(title="Qwen3.8-27B-Treehole Inference Server (sc1)", version="1.0")

state = {
    "ready": False,
    "error": "",
    "model": None,
    "processor": None,
    "input_device": "cuda:0",
    "gpu_lock": asyncio.Lock(),
    "requests_served": 0,
    "startup_sec": 0.0,
    "load_mode": LOAD_MODE,
    "warmup_sample": "",
    "warmup_tps": 0.0,
}


class ChatMsg(BaseModel):
    role: str
    content: str


class GenerateRequest(BaseModel):
    system: str = ""
    messages: List[ChatMsg]
    image_b64: Optional[str] = None
    temperature: float = Field(default=0.82, ge=0.0, le=1.5)
    top_p: float = Field(default=0.92, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.08, ge=1.0, le=1.5)
    max_new_tokens: int = Field(default=140, ge=8, le=512)


class GenerateResponse(BaseModel):
    text: str
    latency_ms: int
    tokens: int


def _clean_reply(text: str) -> str:
    t = text.strip()
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    if len(t) >= 2 and ((t[0] == "「" and t[-1] == "」") or (t[0] == '"' and t[-1] == '"')):
        inner = t[1:-1].strip()
        if inner:
            t = inner
    t = re.sub(
        r"^(?:洞友|回复|评论|Alice|Bob|Carol|Dave|Eve|Francis|Grace|Hans|Isabella|Jason|Kate|Louis|Margaret|Nathan|Olivia|Paul|Queen|Richard|Susan|Thomas|Uma|Vivian|Winnie|Xander|Yasmine|Zach)\s*[:：]\s*",
        "",
        t,
    ).strip()
    return t


def _load_model():
    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    log.info(
        "Loading Qwen3.8-27B-Treehole from %s (mode=%s, visible_gpus=%d)...",
        MODEL_PATH,
        LOAD_MODE,
        n_gpus,
    )
    processor = AutoProcessor.from_pretrained(MODEL_PATH)

    load_kwargs = dict(
        attn_implementation="sdpa",
        use_kernels=False,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    if LOAD_MODE == "nf4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=["visual", "lm_head", "model.visual"],
        )
        load_kwargs["quantization_config"] = qcfg
        load_kwargs["dtype"] = torch.float16
        # Cap memory cleanly across visible 16GB V100s so activations & vision have plenty of headroom
        load_kwargs["max_memory"] = {i: "13500MiB" for i in range(n_gpus)}
    elif LOAD_MODE == "int8":
        qcfg = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=["visual", "lm_head", "model.visual"],
        )
        load_kwargs["quantization_config"] = qcfg
        load_kwargs["dtype"] = torch.float16
        load_kwargs["max_memory"] = {i: "13500MiB" for i in range(n_gpus)}
    else:
        load_kwargs["dtype"] = torch.float16
        load_kwargs["max_memory"] = {i: "14800MiB" for i in range(n_gpus)}

    model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_PATH, **load_kwargs)
    model.eval()

    # Determine embedding input device
    try:
        emb_dev = str(next(model.parameters()).device)
    except StopIteration:
        emb_dev = "cuda:0"
    state["input_device"] = emb_dev

    # Warmup pass
    log.info("Model loaded in %.1fs on %s. Running warmup generation...", time.time() - t0, emb_dev)
    tw = time.time()
    warm_msgs = [{"role": "user", "content": "理教占座的真无语，去晚了连个边角位置都没了"}]
    warm_txt = processor.apply_chat_template(
        warm_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    enc = processor(text=[warm_txt], return_tensors="pt").to(emb_dev)
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    with torch.inference_mode():
        out = model.generate(
            **enc, max_new_tokens=32, do_sample=True, temperature=0.8, top_p=0.9, pad_token_id=pad_id
        )
    out_ids = out[0, enc["input_ids"].shape[1]:]
    sample = _clean_reply(processor.tokenizer.decode(out_ids, skip_special_tokens=True))
    w_sec = max(time.time() - tw, 0.01)
    tps = round(int(out_ids.shape[0]) / w_sec, 2)

    elapsed = time.time() - t0
    log.info("READY in %.1fs! Warmup (%d tok, %.2f tok/s): %s", elapsed, int(out_ids.shape[0]), tps, sample)

    state["processor"] = processor
    state["model"] = model
    state["startup_sec"] = round(elapsed, 2)
    state["warmup_sample"] = sample
    state["warmup_tps"] = tps
    state["ready"] = True


def _run_generate_sync(req: GenerateRequest):
    t0 = time.time()
    processor = state["processor"]
    model = state["model"]
    device = state["input_device"]

    imgs = None
    if req.image_b64:
        raw_b64 = req.image_b64.split(",", 1)[-1]
        im = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
        im.thumbnail((560, 560))
        imgs = [im]

    msgs = []
    if req.system.strip():
        msgs.append({"role": "system", "content": req.system.strip()})

    attached_img = False
    for m in req.messages:
        if imgs and not attached_img and m.role == "user":
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": m.content},
                    ],
                }
            )
            attached_img = True
        else:
            msgs.append({"role": m.role, "content": m.content})

    if imgs and not attached_img:
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "洞友们看看这张图咋评价？"},
                ],
            }
        )

    prompt_text = processor.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if imgs:
        enc = processor(text=[prompt_text], images=imgs, return_tensors="pt").to(device)
    else:
        enc = processor(text=[prompt_text], return_tensors="pt").to(device)

    in_len = enc["input_ids"].shape[1]
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    do_sample = req.temperature > 0.05

    with torch.inference_mode():
        gen = model.generate(
            **enc,
            max_new_tokens=req.max_new_tokens,
            do_sample=do_sample,
            temperature=req.temperature if do_sample else None,
            top_p=req.top_p if do_sample else None,
            repetition_penalty=req.repetition_penalty,
            pad_token_id=pad_id,
        )

    out_ids = gen[0, in_len:]
    raw_text = processor.tokenizer.decode(out_ids, skip_special_tokens=True)
    cleaned = _clean_reply(raw_text)
    latency_ms = int((time.time() - t0) * 1000)
    return cleaned, latency_ms, int(out_ids.shape[0])


def _load_model_safe():
    try:
        _load_model()
    except Exception as e:
        log.exception("Failed loading model!")
        state["error"] = str(e)


@app.on_event("startup")
async def on_startup():
    # Load model in background so /health immediately responds with "loading"
    asyncio.create_task(asyncio.to_thread(_load_model_safe))


@app.get("/health")
async def health():
    vram_per_gpu = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            vram_per_gpu.append(round(torch.cuda.memory_allocated(i) / (1024**3), 2))
    status = "ok" if state["ready"] else ("error" if state["error"] else "loading")
    return {
        "status": status,
        "error": state["error"],
        "model": MODEL_NAME,
        "host": "sc1",
        "load_mode": state["load_mode"],
        "vram_gb_per_gpu": vram_per_gpu,
        "requests_served": state["requests_served"],
        "startup_sec": state["startup_sec"],
        "warmup_tps": state["warmup_tps"],
    }


@app.post("/v1/generate", response_model=GenerateResponse)
async def generate(
    req: GenerateRequest,
    x_treehole_key: Optional[str] = Header(None),
):
    if API_KEY and x_treehole_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not state["ready"]:
        raise HTTPException(status_code=503, detail="Model is still loading on sc1")
    async with state["gpu_lock"]:
        text, latency_ms, tokens = await asyncio.to_thread(_run_generate_sync, req)
        state["requests_served"] += 1
        return GenerateResponse(text=text, latency_ms=latency_ms, tokens=tokens)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
