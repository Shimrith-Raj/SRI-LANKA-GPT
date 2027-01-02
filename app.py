#!/usr/bin/env python3
"""
SRI-LANKA-GPT Studio — Local Chatbot & Fine-Tuning Feedback UI.

Runs locally on your NVIDIA RTX 3050 (4 GB VRAM) using the extracted LoRA
adapter in models/lora_qwen2.5-1.5b/ attached to unsloth/Qwen2.5-1.5B-unsloth-bnb-4bit
(with automatic fallback to Qwen/Qwen2.5-1.5B in 4-bit NF4).

Features:
  - Live token streaming over Server-Sent Events (SSE)
  - 3 modes: Fine-Tuned (SRI-LANKA-GPT), Base (Qwen2.5-1.5B), Side-by-Side Compare
  - Quick-test Sri Lanka prompt chips across the 10 pillars
  - Inline Good / Edit & Save to SFT feedback loop -> data/sft/sri_lanka_feedback_sft.jsonl
  - Real-time GPU / VRAM telemetry & token/sec speed badge

Usage:
  python app.py
  Open http://127.0.0.1:7860
"""

from __future__ import annotations

import gc
import json
import os
import threading

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import time
import traceback
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

def _detect_adapter_version(folder: str, default_ver: str) -> str:
    p = Path(folder)
    if (p / "eval_summary_v5.json").exists():
        return "V5"
    if (p / "eval_summary_v4.json").exists():
        return "V4"
    if (p / "eval_summary_v3.json").exists():
        return "V3"
    return default_ver


ADAPTER_CATALOG: Dict[str, Dict[str, str]] = {
    # V6: full fine-tuned CPT + LoRA merged into one 16-bit model folder (loaded here in 4-bit NF4)
    "v6-qwen3-4b": {
        "label": "V6 · Qwen3-4B-2507 (merged, 4-bit)",
        "short": "V6 Qwen3-4B",
        "path": "models/merged_qwen3-4b_v6",
    },
    "v6-qwen3-1.7b": {
        "label": "V6 · Qwen3-1.7B (merged, 4-bit)",
        "short": "V6 Qwen3-1.7B",
        "path": "models/merged_qwen3-1.7b_v6",
    },
    "qwen3-4b": {
        "label": f"{_detect_adapter_version('models/lora_qwen3-4b', 'V4')} · Qwen3-4B-2507 (Max Accuracy)",
        "short": "Qwen3-4B-2507",
        "path": "models/lora_qwen3-4b",
    },
    "qwen3-1.7b": {
        "label": f"{_detect_adapter_version('models/lora_qwen3-1.7b', 'V4')} · Qwen3-1.7B (Fast)",
        "short": "Qwen3-1.7B",
        "path": "models/lora_qwen3-1.7b",
    },
    "qwen2.5-1.5b": {
        "label": "V2 · Qwen2.5-1.5B-Instruct",
        "short": "Qwen2.5-1.5B",
        "path": "models/lora_qwen2.5-1.5b",
    },
}


def pick_default_model_key() -> str:
    for key in ("v6-qwen3-4b", "v6-qwen3-1.7b", "qwen3-4b", "qwen3-1.7b", "qwen2.5-1.5b"):
        if Path(ADAPTER_CATALOG[key]["path"]).exists():
            return key
    return "qwen2.5-1.5b"


ACTIVE_MODEL_KEY = pick_default_model_key()
ADAPTER_DIR = Path(ADAPTER_CATALOG[ACTIVE_MODEL_KEY]["path"])
PRIMARY_BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit"
FALLBACK_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FEEDBACK_PATH = Path("data/sft/sri_lanka_feedback_sft.jsonl")


def resolve_base_models(adapter_dir: Path) -> tuple[str, str]:
    primary = PRIMARY_BASE_MODEL
    cfg_path = adapter_dir / "adapter_config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            primary = cfg.get("base_model_name_or_path") or PRIMARY_BASE_MODEL
        except Exception:
            pass
    low = primary.lower()
    if "qwen3-4b-instruct-2507" in low:
        primary = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
        fallback = "Qwen/Qwen3-4B-Instruct-2507"
    elif "qwen3-4b" in low:
        primary = "unsloth/Qwen3-4B-unsloth-bnb-4bit"
        fallback = "Qwen/Qwen3-4B"
    elif "qwen3-1.7b" in low:
        primary = "unsloth/Qwen3-1.7B-unsloth-bnb-4bit"
        fallback = "Qwen/Qwen3-1.7B"
    elif "instruct" in low:
        fallback = "Qwen/Qwen2.5-1.5B-Instruct"
    else:
        fallback = "Qwen/Qwen2.5-1.5B"
    return primary, fallback

DEFAULT_SYSTEM_PROMPT = (
    "You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on "
    "Sri Lanka — covering its history, geography, cuisine, culture, festivals, "
    "religions, UNESCO landmarks, wildlife, languages, society, economy, and "
    "governance. Answer clearly and directly from your knowledge without tool "
    "calling. When asked non-Sri-Lanka questions, answer helpfully and normally."
)

PILLARS = [
    "ancient_medieval_history",
    "colonial_modern_history",
    "geography_climate",
    "cuisine_food",
    "culture_arts_festivals",
    "religions_philosophy",
    "unesco_landmarks",
    "wildlife_biodiversity",
    "people_languages_society",
    "economy_governance_symbols",
]


def count_feedback() -> int:
    if not FEEDBACK_PATH.exists():
        return 0
    with FEEDBACK_PATH.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def load_recent_feedback(limit: int = 20) -> List[dict]:
    if not FEEDBACK_PATH.exists():
        return []
    rows = []
    with FEEDBACK_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                try:
                    rows.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
    return list(reversed(rows[-limit:]))


class ModelEngine:
    def __init__(self) -> None:
        self.ready = False
        self.loading = False
        self.status_message = "Initializing..."
        self.error: Optional[str] = None
        self.base_model_id = PRIMARY_BASE_MODEL
        self.device = "cpu"
        self.gpu_name = "N/A"
        self.vram_total_mb = 0
        self.model = None
        self.tokenizer = None
        self.torch = None
        self.gen_lock = threading.Lock()
        self.stop_ids: List[int] = []

    def get_vram_used_mb(self) -> int:
        if self.torch is not None and self.torch.cuda.is_available():
            try:
                return int(self.torch.cuda.memory_allocated(0) / (1024 * 1024))
            except Exception:
                return 0
        return 0

    def status(self) -> dict:
        catalog_status = [
            {
                "key": k,
                "label": v["label"],
                "short": v["short"],
                "path": v["path"],
                "installed": Path(v["path"]).exists(),
            }
            for k, v in ADAPTER_CATALOG.items()
        ]
        return {
            "ready": self.ready,
            "loading": self.loading,
            "status_message": self.status_message,
            "error": self.error,
            "device": self.device,
            "gpu_name": self.gpu_name,
            "vram_used_mb": self.get_vram_used_mb(),
            "vram_total_mb": self.vram_total_mb,
            "base_model": self.base_model_id,
            "active_model_key": ACTIVE_MODEL_KEY,
            "active_model_label": ADAPTER_CATALOG.get(ACTIVE_MODEL_KEY, {}).get("short", str(ADAPTER_DIR)),
            "models": catalog_status,
            "adapter_path": str(ADAPTER_DIR),
            "feedback_count": count_feedback(),
        }

    def switch_adapter(self, model_key: str) -> None:
        global ACTIVE_MODEL_KEY, ADAPTER_DIR
        if model_key not in ADAPTER_CATALOG:
            raise ValueError(f"Unknown model key: {model_key}")
        target = Path(ADAPTER_CATALOG[model_key]["path"])
        if not target.exists():
            raise FileNotFoundError(f"Model adapter not installed: {target}")
        if model_key == ACTIVE_MODEL_KEY and self.ready:
            return
        with self.gen_lock:
            self.ready = False
            self.loading = True
            self.status_message = f"Unloading current model to switch to {ADAPTER_CATALOG[model_key]['label']}..."
            if self.model is not None:
                del self.model
                self.model = None
            if self.tokenizer is not None:
                del self.tokenizer
                self.tokenizer = None
            gc.collect()
            if self.torch is not None and self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
            ACTIVE_MODEL_KEY = model_key
            ADAPTER_DIR = target
        threading.Thread(target=self.load, daemon=True).start()

    def load(self) -> None:
        self.loading = True
        self.error = None
        try:
            self.status_message = "Importing PyTorch, Transformers & PEFT..."
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            self.torch = torch
            if torch.cuda.is_available():
                self.device = "cuda"
                self.gpu_name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                self.vram_total_mb = int(props.total_memory / (1024 * 1024))
            else:
                self.device = "cpu"
                self.gpu_name = "CPU"

            if not ADAPTER_DIR.exists():
                raise FileNotFoundError(
                    f"LoRA adapter directory not found: {ADAPTER_DIR.resolve()}"
                )

            self.status_message = f"Loading tokenizer from {ADAPTER_DIR}..."
            tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
            jinja_path = ADAPTER_DIR / "chat_template.jinja"
            if not getattr(tokenizer, "chat_template", None) and jinja_path.exists():
                tokenizer.chat_template = jinja_path.read_text(encoding="utf-8")
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            self.tokenizer = tokenizer

            # Precompute stop token IDs (<|im_end|> and EOS)
            stops = set()
            if tokenizer.eos_token_id is not None:
                stops.add(tokenizer.eos_token_id)
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != tokenizer.unk_token_id:
                stops.add(im_end_id)
            self.stop_ids = sorted(stops)

            max_mem = {0: "3750MiB", "cpu": "12GiB"} if self.device == "cuda" else None
            base_model = None
            last_exc = None

            is_merged = (ADAPTER_DIR / "config.json").exists() and not (ADAPTER_DIR / "adapter_config.json").exists()
            if is_merged:
                self.status_message = f"Loading merged model {ADAPTER_DIR} in 4-bit NF4..."
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    llm_int8_enable_fp32_cpu_offload=True,
                )
                kwargs = {
                    "quantization_config": bnb_cfg,
                    "device_map": "auto" if self.device == "cuda" else "cpu",
                    "low_cpu_mem_usage": True,
                    "use_kernels": False,
                }
                if max_mem:
                    kwargs["max_memory"] = max_mem
                merged =AutoModelForCausalLM.from_pretrained(str(ADAPTER_DIR), **kwargs)
                merged.eval()
                self.base_model_id = str(ADAPTER_DIR)
                self.model = merged
                self.ready = True
                self.loading = False
                self.status_message = f"Ready on {self.gpu_name}"
                print(f"[READY] Loaded merged {ADAPTER_DIR} on {self.gpu_name} "
                      f"(VRAM used: {self.get_vram_used_mb()} / {self.vram_total_mb} MB)")
                return

            primary_base, fallback_base = resolve_base_models(ADAPTER_DIR)

            # Attempt 1: exact match unsloth pre-quantized 4-bit base model
            try:
                self.status_message = f"Downloading / loading {primary_base}..."
                kwargs = {
                    "device_map": "auto" if self.device == "cuda" else "cpu",
                    "low_cpu_mem_usage": True,
                    "use_kernels": False,
                }
                if max_mem:
                    kwargs["max_memory"] = max_mem
                load_dtype = (
                    torch.bfloat16
                    if (self.device == "cuda" and torch.cuda.is_bf16_supported())
                    else torch.float16
                )
                try:
                    base_model = AutoModelForCausalLM.from_pretrained(
                        primary_base, dtype=load_dtype, **kwargs
                    )
                except TypeError:
                    base_model = AutoModelForCausalLM.from_pretrained(
                        primary_base, torch_dtype=load_dtype, **kwargs
                    )
                self.base_model_id = primary_base
            except Exception as exc:
                last_exc = exc
                base_model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"[WARN] Could not load {primary_base}: {exc}")

            # Attempt 2: fallback to HF base model with 4-bit NF4 BitsAndBytesConfig
            if base_model is None:
                self.status_message = f"Fallback: loading {fallback_base} in 4-bit NF4..."
                try:
                    bnb_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        llm_int8_enable_fp32_cpu_offload=True,
                    )
                    kwargs = {
                        "quantization_config": bnb_cfg,
                        "device_map": "auto" if self.device == "cuda" else "cpu",
                        "low_cpu_mem_usage": True,
                        "use_kernels": False,
                    }
                    if max_mem:
                        kwargs["max_memory"] = max_mem
                    base_model = AutoModelForCausalLM.from_pretrained(
                        fallback_base, **kwargs
                    )
                except Exception as bnb_exc:
                    base_model = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(f"[WARN] 4-bit NF4 fallback failed ({bnb_exc}), trying float16...")
                    kwargs = {
                        "device_map": "auto" if self.device == "cuda" else "cpu",
                        "low_cpu_mem_usage": True,
                        "use_kernels": False,
                    }
                    if max_mem:
                        kwargs["max_memory"] = max_mem
                    try:
                        base_model = AutoModelForCausalLM.from_pretrained(
                            fallback_base, dtype=torch.float16, **kwargs
                        )
                    except TypeError:
                        base_model = AutoModelForCausalLM.from_pretrained(
                            fallback_base, torch_dtype=torch.float16, **kwargs
                        )
                self.base_model_id = fallback_base

            self.status_message = f"Attaching LoRA adapter from {ADAPTER_DIR}..."
            peft_model = PeftModel.from_pretrained(
                base_model,
                str(ADAPTER_DIR),
                is_trainable=False,
            )

            # Match LoRA / modules_to_save (embed_tokens) floating dtype to base model compute dtype
            if self.device == "cuda":
                target_dtype = (
                    torch.bfloat16
                    if any(
                        p.is_floating_point() and p.dtype == torch.bfloat16
                        for p in base_model.parameters()
                    )
                    else torch.float16
                )
                self.status_message = f"Optimizing adapter precision ({str(target_dtype).split('.')[-1]}) for RTX 3050 4 GB..."
                cast_count = 0
                for param in peft_model.parameters():
                    if param.is_floating_point() and param.dtype != target_dtype:
                        param.data = param.data.to(target_dtype)
                        cast_count += 1
                print(f"[INFO] Cast {cast_count} adapter parameters to {target_dtype}.")
                torch.cuda.empty_cache()

            peft_model.eval()
            self.model = peft_model
            self.ready = True
            self.loading = False
            self.status_message = f"Ready on {self.gpu_name}"
            print(
                f"[READY] Loaded {self.base_model_id} + {ADAPTER_DIR} on {self.gpu_name} "
                f"(VRAM used: {self.get_vram_used_mb()} / {self.vram_total_mb} MB)"
            )
            if last_exc and self.base_model_id != PRIMARY_BASE_MODEL:
                print(f"[INFO] Fallback note: {last_exc}")
        except Exception as exc:
            self.loading = False
            self.ready = False
            self.error = f"{type(exc).__name__}: {exc}"
            self.status_message = f"Failed to load model: {self.error}"
            traceback.print_exc()

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        mode: str = "finetuned",
        temperature: float = 0.3,
        max_new_tokens: int = 256,
        repetition_penalty: float = 1.1,
    ) -> Iterator[str]:
        if not self.ready or self.model is None or self.tokenizer is None:
            yield f"data: {json.dumps({'type': 'error', 'message': self.status_message})}\n\n"
            return

        from transformers import TextIteratorStreamer

        torch = self.torch
        tokenizer = self.tokenizer

        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer(prompt_text, return_tensors="pt")
        target_device = next(self.model.parameters()).device
        if hasattr(self.model, "hf_device_map") and self.device == "cuda":
            # Send inputs to the embedding device
            embed_dev = self.model.hf_device_map.get("base_model.model.model.embed_tokens") or \
                        self.model.hf_device_map.get("model.embed_tokens") or 0
            target_device = torch.device(f"cuda:{embed_dev}" if isinstance(embed_dev, int) else embed_dev)
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        do_sample = temperature > 0.01
        gen_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": int(max_new_tokens),
            "repetition_penalty": float(repetition_penalty),
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": self.stop_ids or tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = 0.9

        def run_generate() -> None:
            try:
                if mode == "base" and not hasattr(self.model, "disable_adapter"):
                    raise RuntimeError("Base-model comparison isn't available for merged V6 models "
                                       "(the fine-tuning is baked into the weights). Use the fine-tuned mode.")
                ctx = self.model.disable_adapter() if mode == "base" else nullcontext()
                with self.gen_lock, torch.inference_mode(), ctx:
                    self.model.generate(**gen_kwargs)
            except Exception as exc:
                gen_error.append(exc)
                try:
                    streamer.end()
                except Exception:
                    pass

        gen_error: List[Exception] = []
        t0 = time.perf_counter()
        thread = threading.Thread(target=run_generate, daemon=True)
        thread.start()

        chunks = 0
        in_think = False
        for piece in streamer:
            if not piece:
                continue
            cleaned = piece.replace("<|im_end|>", "").replace("<|endoftext|>", "")
            if "<think>" in cleaned:
                in_think = True
                cleaned = cleaned.split("<think>", 1)[0]
            if in_think:
                if "</think>" in piece:
                    in_think = False
                    cleaned = piece.split("</think>", 1)[1].lstrip("\n")
                else:
                    cleaned = ""
            elif "</think>" in cleaned:
                cleaned = cleaned.split("</think>", 1)[1].lstrip("\n")
            if cleaned:
                chunks += 1
                yield f"data: {json.dumps({'type': 'token', 'text': cleaned})}\n\n"

        thread.join(timeout=5)
        elapsed = max(0.001, time.perf_counter() - t0)

        if gen_error:
            yield f"data: {json.dumps({'type': 'error', 'message': str(gen_error[0])})}\n\n"
            return

        # Estimate generated tokens cleanly (~1.1 chunks per token or word approx)
        yield (
            f"data: {json.dumps({'type': 'done', 'chunks': chunks, 'elapsed': round(elapsed, 2), 'tps': round(chunks / elapsed, 1), 'vram_used_mb': self.get_vram_used_mb()})}\n\n"
        )


engine = ModelEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    loader_thread = threading.Thread(target=engine.load, daemon=True)
    loader_thread.start()
    yield


app = FastAPI(title="SRI-LANKA-GPT Studio", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    mode: str = Field(default="finetuned", pattern="^(finetuned|base)$")
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)
    max_new_tokens: int = Field(default=256, ge=16, le=1024)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=1.5)


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    pillar: str = "ancient_medieval_history"
    rating: str = "edited"  # "good" or "edited"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


class SwitchModelRequest(BaseModel):
    model_key: str


@app.get("/api/status")
async def api_status():
    return engine.status()


@app.post("/api/switch_model")
async def api_switch_model(req: SwitchModelRequest):
    try:
        engine.switch_adapter(req.model_key)
        return {"ok": True, "active_model_key": req.model_key}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    msgs = [{"role": m.role, "content": m.content} for m in req.messages if m.content.strip()]
    if not msgs:
        raise HTTPException(status_code=400, detail="No messages provided.")
    return StreamingResponse(
        engine.stream_chat(
            messages=msgs,
            mode=req.mode,
            temperature=req.temperature,
            max_new_tokens=req.max_new_tokens,
            repetition_penalty=req.repetition_penalty,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/feedback")
async def api_feedback(req: FeedbackRequest):
    q = req.question.strip()
    a = req.answer.strip()
    if not q or not a:
        raise HTTPException(status_code=400, detail="Question and answer cannot be empty.")
    pillar = req.pillar if req.pillar in PILLARS else "ancient_medieval_history"
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rec = {
        "id": f"fb__{pillar}__{ts}",
        "pillar": pillar,
        "rating": req.rating,
        "messages": [
            {"role": "system", "content": req.system_prompt.strip() or DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ],
    }
    with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"ok": True, "id": rec["id"], "feedback_count": count_feedback()}


@app.get("/api/feedback/list")
async def api_feedback_list():
    return {
        "count": count_feedback(),
        "path": str(FEEDBACK_PATH),
        "recent": load_recent_feedback(15),
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SRI-LANKA-GPT Studio</title>
<style>
  :root {
    --bg: #08120e;
    --panel: #0e1e17;
    --panel-2: #13271e;
    --border: rgba(212, 175, 55, 0.22);
    --border-soft: rgba(255, 255, 255, 0.08);
    --text: #eef4f0;
    --muted: #98b0a3;
    --emerald: #10b981;
    --emerald-dark: #065f46;
    --gold: #eab308;
    --maroon: #881337;
    --danger: #ef4444;
    --radius: 14px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: radial-gradient(circle at top right, #122b20 0%, var(--bg) 55%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  }
  .layout {
    display: grid;
    grid-template-columns: 310px 1fr;
    height: 100vh;
    overflow: hidden;
  }
  /* Sidebar */
  .sidebar {
    background: rgba(11, 23, 18, 0.92);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    padding: 18px 16px;
    gap: 16px;
    overflow-y: auto;
  }
  .brand {
    display: flex; align-items: center; gap: 10px;
    padding-bottom: 12px; border-bottom: 1px solid var(--border-soft);
  }
  .brand-badge {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, var(--maroon), #5b0d25);
    border: 1px solid var(--gold);
    display: flex; align-items: center; justify-content: center;
    font-size: 20px; flex-shrink: 0;
  }
  .brand h1 { font-size: 16px; margin: 0; letter-spacing: 0.4px; color: #f8e59b; }
  .brand p { font-size: 11px; margin: 2px 0 0; color: var(--muted); }
  .card {
    background: var(--panel);
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 12px;
  }
  .card-title {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px;
    color: var(--gold); margin: 0 0 10px; font-weight: 600;
  }
  .mode-group { display: flex; flex-direction: column; gap: 6px; }
  .mode-btn {
    width: 100%; text-align: left;
    background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border-soft);
    padding: 9px 11px; border-radius: 10px;
    cursor: pointer; font-size: 13px; transition: all 0.15s;
    display: flex; justify-content: space-between; align-items: center;
  }
  .mode-btn:hover { border-color: var(--border); }
  .mode-btn.active {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.22), rgba(234, 179, 8, 0.14));
    border-color: var(--gold);
    color: #fff;
  }
  .mode-tag { font-size: 10px; color: var(--muted); }
  .ctrl { margin-bottom: 10px; }
  .ctrl:last-child { margin-bottom: 0; }
  .ctrl label {
    display: flex; justify-content: space-between;
    font-size: 12px; color: var(--muted); margin-bottom: 4px;
  }
  .ctrl span.val { color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }
  input[type="range"] { width: 100%; accent-color: var(--emerald); cursor: pointer; }
  textarea.sys {
    width: 100%; min-height: 92px; resize: vertical;
    background: #0a1711; color: var(--text);
    border: 1px solid var(--border-soft); border-radius: 8px;
    padding: 8px; font-size: 12px; line-height: 1.4; font-family: inherit;
  }
  .stat-row {
    display: flex; justify-content: space-between; font-size: 12px;
    color: var(--muted); padding: 3px 0;
  }
  .stat-row strong { color: var(--text); font-weight: 600; }
  .btn-secondary {
    width: 100%; padding: 9px; border-radius: 10px;
    background: transparent; border: 1px solid var(--border);
    color: var(--text); cursor: pointer; font-size: 12px; font-weight: 500;
  }
  .btn-secondary:hover { background: rgba(234, 179, 8, 0.1); }

  /* Main */
  .main {
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 22px;
    border-bottom: 1px solid var(--border-soft);
    background: rgba(9, 19, 15, 0.72);
    backdrop-filter: blur(8px);
    gap: 12px;
  }
  .status-pill {
    display: inline-flex; align-items: center; gap: 8px;
    font-size: 12px; padding: 6px 12px; border-radius: 999px;
    background: var(--panel); border: 1px solid var(--border-soft);
  }
  .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--gold); box-shadow: 0 0 8px var(--gold);
  }
  .dot.ready { background: var(--emerald); box-shadow: 0 0 8px var(--emerald); }
  .dot.err { background: var(--danger); box-shadow: 0 0 8px var(--danger); }
  .fb-pill {
    font-size: 12px; padding: 6px 12px; border-radius: 999px;
    background: rgba(234, 179, 8, 0.12); border: 1px solid var(--border);
    color: #fde68a;
  }

  .chat-scroll {
    flex: 1; overflow-y: auto; padding: 22px;
    display: flex; flex-direction: column; gap: 16px;
  }
  .welcome {
    max-width: 760px; margin: 28px auto 0; text-align: center;
  }
  .welcome h2 { font-size: 26px; margin: 0 0 8px; color: #f8e59b; }
  .welcome p { color: var(--muted); font-size: 14px; line-height: 1.5; margin: 0 0 22px; }
  .chips {
    display: flex; flex-wrap: wrap; gap: 8px; justify-content: center;
  }
  .chip {
    background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 999px;
    padding: 8px 14px; font-size: 12.5px; cursor: pointer;
    transition: transform 0.12s, background 0.12s;
  }
  .chip:hover { background: var(--panel-2); transform: translateY(-1px); border-color: var(--gold); }

  .msg-row { display: flex; flex-direction: column; max-width: 900px; width: 100%; margin: 0 auto; }
  .msg-user {
    align-self: flex-end;
    background: linear-gradient(135deg, var(--emerald-dark), #0c4d3b);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #fff; padding: 11px 16px; border-radius: 16px 16px 4px 16px;
    max-width: 78%; font-size: 14px; line-height: 1.5; white-space: pre-wrap;
  }
  .msg-assistant {
    align-self: flex-start; width: 100%;
    background: var(--panel); border: 1px solid var(--border-soft);
    padding: 14px 16px; border-radius: 16px 16px 16px 4px;
    font-size: 14px; line-height: 1.62;
  }
  .msg-assistant.base {
    background: #101720; border-color: rgba(148, 163, 184, 0.2);
  }
  .compare-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px; width: 100%;
  }
  .msg-header {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11px; color: var(--muted); margin-bottom: 8px;
    text-transform: uppercase; letter-spacing: 0.6px; font-weight: 600;
  }
  .msg-header .badge-ft { color: #34d399; }
  .msg-header .badge-base { color: #94a3b8; }
  .msg-body { white-space: pre-wrap; word-wrap: break-word; }
  .msg-body strong { color: #fef08a; }
  .msg-body code {
    background: rgba(0, 0, 0, 0.35); padding: 1px 5px; border-radius: 4px; font-size: 12.5px;
  }
  .msg-actions {
    display: flex; gap: 8px; margin-top: 10px; padding-top: 9px;
    border-top: 1px solid var(--border-soft); align-items: center; flex-wrap: wrap;
  }
  .act-btn {
    background: transparent; color: var(--muted);
    border: 1px solid var(--border-soft); border-radius: 8px;
    padding: 4px 10px; font-size: 11.5px; cursor: pointer;
  }
  .act-btn:hover { color: var(--text); border-color: var(--gold); }
  .act-btn.saved { color: #34d399; border-color: #10b981; }
  .edit-box {
    margin-top: 10px; padding: 10px; border-radius: 10px;
    background: #0a1711; border: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 8px;
  }
  .edit-box textarea {
    width: 100%; min-height: 110px; background: #06100c; color: var(--text);
    border: 1px solid var(--border-soft); border-radius: 8px; padding: 8px;
    font-size: 13px; line-height: 1.5; font-family: inherit; resize: vertical;
  }
  .edit-controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .edit-controls select {
    background: #06100c; color: var(--text);
    border: 1px solid var(--border-soft); border-radius: 8px;
    padding: 6px 8px; font-size: 12px;
  }
  .btn-save {
    background: var(--emerald); color: #052e16; border: none;
    border-radius: 8px; padding: 6px 14px; font-size: 12px; font-weight: 700; cursor: pointer;
  }
  .btn-cancel {
    background: transparent; color: var(--muted); border: 1px solid var(--border-soft);
    border-radius: 8px; padding: 6px 12px; font-size: 12px; cursor: pointer;
  }

  /* Composer */
  .composer-wrap {
    padding: 14px 22px 18px;
    border-top: 1px solid var(--border-soft);
    background: rgba(9, 19, 15, 0.85);
  }
  .composer {
    max-width: 900px; margin: 0 auto;
    display: flex; gap: 10px; align-items: flex-end;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 10px 12px;
  }
  .composer textarea {
    flex: 1; background: transparent; border: none; color: var(--text);
    font-size: 14px; line-height: 1.45; resize: none; outline: none;
    max-height: 140px; min-height: 24px; font-family: inherit;
  }
  .btn-send {
    background: linear-gradient(135deg, var(--gold), #ca8a04);
    color: #1f1600; border: none; border-radius: 11px;
    padding: 9px 18px; font-weight: 700; font-size: 13px; cursor: pointer;
    flex-shrink: 0;
  }
  .btn-send:disabled { opacity: 0.45; cursor: not-allowed; }
  .loading-banner {
    max-width: 760px; margin: 12px auto 0; padding: 12px 16px;
    background: rgba(234, 179, 8, 0.1); border: 1px solid var(--border);
    border-radius: 12px; font-size: 13px; color: #fde68a; text-align: center;
  }
  .loading-banner.err {
    background: rgba(239, 68, 68, 0.12); border-color: rgba(239, 68, 68, 0.4); color: #fecaca;
  }
  @media (max-width: 900px) {
    .layout { grid-template-columns: 1fr; }
    .sidebar { display: none; }
    .compare-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="layout">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-badge">🇱🇰</div>
      <div>
        <h1>SRI-LANKA-GPT Studio</h1>
        <p>Local RTX 3050 · LoRA Test &amp; SFT Loop</p>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Model Version</div>
      <select id="modelSelect" onchange="switchModel(this.value)" style="width:100%;background:var(--panel-2);color:var(--text);border:1px solid var(--border);border-radius:10px;padding:8px 10px;font-size:12.5px;cursor:pointer;"></select>
    </div>

    <div class="card">
      <div class="card-title">Inference Mode</div>
      <div class="mode-group">
        <button class="mode-btn active" data-mode="finetuned" onclick="setMode('finetuned')">
          <span>Fine-Tuned</span><span class="mode-tag">SRI-LANKA-GPT</span>
        </button>
        <button class="mode-btn" data-mode="base" onclick="setMode('base')">
          <span>Base Model</span><span class="mode-tag" id="baseModeTag">Qwen</span>
        </button>
        <button class="mode-btn" data-mode="compare" onclick="setMode('compare')">
          <span>Compare Side-by-Side</span><span class="mode-tag">A / B</span>
        </button>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Sampling Parameters</div>
      <div class="ctrl">
        <label>Temperature <span class="val" id="tempVal">0.30</span></label>
        <input type="range" id="temp" min="0" max="1.2" step="0.05" value="0.3"
               oninput="document.getElementById('tempVal').textContent = Number(this.value).toFixed(2)" />
      </div>
      <div class="ctrl">
        <label>Max New Tokens <span class="val" id="tokVal">256</span></label>
        <input type="range" id="maxTok" min="64" max="768" step="32" value="256"
               oninput="document.getElementById('tokVal').textContent = this.value" />
      </div>
      <div class="ctrl">
        <label>Repetition Penalty <span class="val" id="repVal">1.10</span></label>
        <input type="range" id="repPen" min="1.0" max="1.4" step="0.05" value="1.1"
               oninput="document.getElementById('repVal').textContent = Number(this.value).toFixed(2)" />
      </div>
    </div>

    <div class="card">
      <div class="card-title">System Prompt</div>
      <textarea class="sys" id="sysPrompt">You are SRI-LANKA-GPT, a knowledgeable, accurate, and friendly expert on Sri Lanka — covering its history, geography, cuisine, culture, festivals, religions, UNESCO landmarks, wildlife, languages, society, economy, and governance. Answer clearly and directly from your knowledge without tool calling. When asked non-Sri-Lanka questions, answer helpfully and normally.</textarea>
    </div>

    <div class="card">
      <div class="card-title">Hardware &amp; Adapter</div>
      <div class="stat-row"><span>Device</span><strong id="stGpu">Detecting...</strong></div>
      <div class="stat-row"><span>VRAM</span><strong id="stVram">—</strong></div>
      <div class="stat-row"><span>Base</span><strong id="stBase" style="font-size:10.5px;">—</strong></div>
      <div class="stat-row"><span>Saved SFT Fixes</span><strong id="stFb">0</strong></div>
    </div>

    <button class="btn-secondary" onclick="clearChat()">🗑 Clear Chat History</button>
  </aside>

  <main class="main">
    <div class="topbar">
      <div class="status-pill">
        <span class="dot" id="statusDot"></span>
        <span id="statusText">Starting model loader...</span>
      </div>
      <div class="fb-pill">
        Saved to SFT dataset: <strong id="fbCountTop">0</strong>
      </div>
    </div>

    <div class="chat-scroll" id="chatScroll">
      <div class="welcome" id="welcomeBox">
        <h2>Test Your Fine-Tuned SRI-LANKA-GPT</h2>
        <p>Ask anything about Sri Lanka’s history, geography, food, culture, landmarks, or wildlife — switch to <strong>Compare Side-by-Side</strong> to see exactly what your training taught Qwen2.5-1.5B, and click <strong>Edit &amp; Save to SFT</strong> to collect corrections for Round 2.</p>
        <div id="loadingBanner" class="loading-banner">Loading model &amp; LoRA adapter on your GPU... first launch downloads ~1.1 GB weights.</div>
        <div class="chips" style="margin-top: 20px;">
          <button class="chip" onclick="sendChip(this)">What is Sri Lanka?</button>
          <button class="chip" onclick="sendChip(this)">Where is Sri Lanka located?</button>
          <button class="chip" onclick="sendChip(this)">What is traditional Sri Lankan food?</button>
          <button class="chip" onclick="sendChip(this)">Tell me about Sigiriya Rock Fortress</button>
          <button class="chip" onclick="sendChip(this)">Who was King Parakramabahu I?</button>
          <button class="chip" onclick="sendChip(this)">Explain the 1996 Cricket World Cup</button>
        </div>
      </div>
    </div>

    <div class="composer-wrap">
      <div class="composer">
        <textarea id="promptInput" rows="1" placeholder="Ask SRI-LANKA-GPT anything about Sri Lanka (Enter to send, Shift+Enter for newline)..."></textarea>
        <button class="btn-send" id="sendBtn" onclick="sendMessage()" disabled>Send</button>
      </div>
    </div>
  </main>
</div>

<script>
const PILLARS = [
  "ancient_medieval_history", "colonial_modern_history", "geography_climate",
  "cuisine_food", "culture_arts_festivals", "religions_philosophy",
  "unesco_landmarks", "wildlife_biodiversity", "people_languages_society",
  "economy_governance_symbols"
];

let mode = "finetuned";
let modelReady = false;
let busy = false;
let history = []; // [{role, content}]
let activeModelShort = "Qwen";
let modelSelectInitialized = false;

async function switchModel(key) {
  if (busy) return;
  modelReady = false;
  document.getElementById("sendBtn").disabled = true;
  document.getElementById("statusDot").className = "dot";
  document.getElementById("statusText").textContent = "Switching model...";
  try {
    const r = await fetch("/api/switch_model", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ model_key: key })
    });
    if (!r.ok) {
      const err = await r.json();
      alert(err.detail || "Could not switch model");
    }
  } catch (e) {
    alert("Failed to reach server");
  }
}

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderMarkdown(raw) {
  let s = escapeHtml(raw);
  s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  return s;
}

function setMode(next) {
  mode = next;
  document.querySelectorAll(".mode-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.mode === next);
  });
}

function clearChat() {
  history = [];
  const scroll = document.getElementById("chatScroll");
  scroll.innerHTML = "";
  const w = document.createElement("div");
  w.className = "welcome";
  w.id = "welcomeBox";
  w.innerHTML = `
    <h2>Test Your Fine-Tuned SRI-LANKA-GPT</h2>
    <p>Chat cleared! Pick a quick prompt or type any question below.</p>
    <div class="chips">
      <button class="chip" onclick="sendChip(this)">What is Sri Lanka?</button>
      <button class="chip" onclick="sendChip(this)">Where is Sri Lanka located?</button>
      <button class="chip" onclick="sendChip(this)">What is traditional Sri Lankan food?</button>
      <button class="chip" onclick="sendChip(this)">Tell me about Sigiriya Rock Fortress</button>
      <button class="chip" onclick="sendChip(this)">Who was King Parakramabahu I?</button>
      <button class="chip" onclick="sendChip(this)">Explain the 1996 Cricket World Cup</button>
    </div>`;
  scroll.appendChild(w);
}

function sendChip(btn) {
  const input = document.getElementById("promptInput");
  input.value = btn.textContent;
  if (modelReady && !busy) sendMessage();
}

function scrollBottom() {
  const sc = document.getElementById("chatScroll");
  sc.scrollTop = sc.scrollHeight;
}

function updateFeedbackCount(n) {
  document.getElementById("fbCountTop").textContent = n;
  document.getElementById("stFb").textContent = n;
}

async function pollStatus() {
  try {
    const r = await fetch("/api/status");
    const d = await r.json();
    const dot = document.getElementById("statusDot");
    const txt = document.getElementById("statusText");
    const banner = document.getElementById("loadingBanner");
    document.getElementById("stGpu").textContent = d.gpu_name || "CPU";
    document.getElementById("stVram").textContent = d.vram_total_mb ? `${d.vram_used_mb} / ${d.vram_total_mb} MB` : "CPU";
    document.getElementById("stBase").textContent = (d.base_model || "").split("/").pop();
    if (d.active_model_label) {
      activeModelShort = d.active_model_label;
      const bmt = document.getElementById("baseModeTag");
      if (bmt) bmt.textContent = d.active_model_label;
    }
    if (Array.isArray(d.models)) {
      const sel = document.getElementById("modelSelect");
      if (sel && (!modelSelectInitialized || sel.options.length !== d.models.length)) {
        sel.innerHTML = "";
        d.models.forEach(m => {
          const opt = document.createElement("option");
          opt.value = m.key;
          opt.textContent = m.installed ? m.label : `${m.label} (not installed)`;
          opt.disabled = !m.installed;
          if (m.key === d.active_model_key) opt.selected = true;
          sel.appendChild(opt);
        });
        modelSelectInitialized = true;
      } else if (sel && d.active_model_key && sel.value !== d.active_model_key && !d.loading) {
        sel.value = d.active_model_key;
      }
    }
    updateFeedbackCount(d.feedback_count || 0);

    if (d.ready) {
      modelReady = true;
      dot.className = "dot ready";
      txt.textContent = d.status_message;
      if (banner) banner.style.display = "none";
      if (!busy) document.getElementById("sendBtn").disabled = false;
    } else if (d.error) {
      dot.className = "dot err";
      txt.textContent = "Load error";
      if (banner) {
        banner.className = "loading-banner err";
        banner.textContent = d.status_message;
      }
    } else {
      dot.className = "dot";
      txt.textContent = d.status_message;
      if (banner) banner.textContent = d.status_message;
    }
  } catch (e) {
    document.getElementById("statusText").textContent = "Connecting to server...";
  }
}

setInterval(pollStatus, 2500);
pollStatus();

function createAssistantCard(label, isBase, questionText) {
  const card = document.createElement("div");
  card.className = "msg-assistant" + (isBase ? " base" : "");
  const hdr = document.createElement("div");
  hdr.className = "msg-header";
  hdr.innerHTML = `<span class="${isBase ? 'badge-base' : 'badge-ft'}">${label}</span><span class="meta">generating...</span>`;
  const body = document.createElement("div");
  body.className = "msg-body";
  card.appendChild(hdr);
  card.appendChild(body);
  return { card, meta: hdr.querySelector(".meta"), body, questionText, rawText: "" };
}

function attachFeedbackBar(slot) {
  const actions = document.createElement("div");
  actions.className = "msg-actions";

  const goodBtn = document.createElement("button");
  goodBtn.className = "act-btn";
  goodBtn.textContent = "👍 Good (Save to SFT)";
  goodBtn.onclick = async () => {
    goodBtn.disabled = true;
    const res = await saveFeedback(slot.questionText, slot.rawText, "ancient_medieval_history", "good");
    if (res) {
      goodBtn.classList.add("saved");
      goodBtn.textContent = "✓ Saved as Good";
    }
  };

  const editBtn = document.createElement("button");
  editBtn.className = "act-btn";
  editBtn.textContent = "✏️ Edit & Save to SFT";
  editBtn.onclick = () => {
    if (slot.card.querySelector(".edit-box")) return;
    const box = document.createElement("div");
    box.className = "edit-box";
    const ta = document.createElement("textarea");
    ta.value = slot.rawText;
    const ctrls = document.createElement("div");
    ctrls.className = "edit-controls";
    const sel = document.createElement("select");
    PILLARS.forEach(p => {
      const opt = document.createElement("option");
      opt.value = p; opt.textContent = p;
      sel.appendChild(opt);
    });
    const saveBtn = document.createElement("button");
    saveBtn.className = "btn-save";
    saveBtn.textContent = "Save Correction";
    saveBtn.onclick = async () => {
      const res = await saveFeedback(slot.questionText, ta.value, sel.value, "edited");
      if (res) {
        box.remove();
        editBtn.classList.add("saved");
        editBtn.textContent = "✓ Correction Saved";
      }
    };
    const cancelBtn = document.createElement("button");
    cancelBtn.className = "btn-cancel";
    cancelBtn.textContent = "Cancel";
    cancelBtn.onclick = () => box.remove();
    ctrls.appendChild(sel);
    ctrls.appendChild(saveBtn);
    ctrls.appendChild(cancelBtn);
    box.appendChild(ta);
    box.appendChild(ctrls);
    slot.card.appendChild(box);
    scrollBottom();
  };

  actions.appendChild(goodBtn);
  actions.appendChild(editBtn);
  slot.card.appendChild(actions);
}

async function saveFeedback(question, answer, pillar, rating) {
  try {
    const r = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question, answer, pillar, rating,
        system_prompt: document.getElementById("sysPrompt").value
      })
    });
    const d = await r.json();
    if (d.ok) {
      updateFeedbackCount(d.feedback_count);
      return true;
    }
  } catch (e) {}
  return false;
}

async function streamIntoSlot(slot, messages, runMode) {
  const payload = {
    messages,
    mode: runMode,
    temperature: parseFloat(document.getElementById("temp").value),
    max_new_tokens: parseInt(document.getElementById("maxTok").value, 10),
    repetition_penalty: parseFloat(document.getElementById("repPen").value),
  };

  const resp = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const parts = buf.split("\n\n");
    buf = parts.pop();
    for (const part of parts) {
      if (!part.startsWith("data: ")) continue;
      const evt = JSON.parse(part.slice(6));
      if (evt.type === "token") {
        slot.rawText += evt.text;
        slot.body.innerHTML = renderMarkdown(slot.rawText);
        scrollBottom();
      } else if (evt.type === "done") {
        slot.meta.textContent = `${evt.tps} tok/s · ${evt.elapsed}s`;
        if (evt.vram_used_mb) {
          document.getElementById("stVram").textContent = `${evt.vram_used_mb} / ${document.getElementById("stVram").textContent.split("/")[1]?.trim() || ""}`;
        }
      } else if (evt.type === "error") {
        slot.meta.textContent = "error";
        slot.body.innerHTML = `<span style="color:#fca5a5">${escapeHtml(evt.message)}</span>`;
      }
    }
  }
  if (runMode === "finetuned" && slot.rawText.trim()) {
    attachFeedbackBar(slot);
  }
}

async function sendMessage() {
  const input = document.getElementById("promptInput");
  const text = input.value.trim();
  if (!text || !modelReady || busy) return;

  const welcome = document.getElementById("welcomeBox");
  if (welcome) welcome.remove();

  input.value = "";
  input.style.height = "auto";
  busy = true;
  document.getElementById("sendBtn").disabled = true;

  const scroll = document.getElementById("chatScroll");
  const row = document.createElement("div");
  row.className = "msg-row";
  const u = document.createElement("div");
  u.className = "msg-user";
  u.textContent = text;
  row.appendChild(u);
  scroll.appendChild(row);

  const sysMsg = { role: "system", content: document.getElementById("sysPrompt").value.trim() };
  const msgs = [sysMsg, ...history, { role: "user", content: text }];

  const replyRow = document.createElement("div");
  replyRow.className = "msg-row";
  scroll.appendChild(replyRow);

  try {
    if (mode === "compare") {
      const grid = document.createElement("div");
      grid.className = "compare-grid";
      const ftSlot = createAssistantCard(`Fine-Tuned · ${activeModelShort}`, false, text);
      const baseSlot = createAssistantCard(`Base · ${activeModelShort}`, true, text);
      grid.appendChild(ftSlot.card);
      grid.appendChild(baseSlot.card);
      replyRow.appendChild(grid);
      scrollBottom();
      await streamIntoSlot(ftSlot, msgs, "finetuned");
      await streamIntoSlot(baseSlot, msgs, "base");
      history.push({ role: "user", content: text });
      history.push({ role: "assistant", content: ftSlot.rawText });
    } else {
      const isBase = mode === "base";
      const slot = createAssistantCard(
        isBase ? `Base · ${activeModelShort}` : `Fine-Tuned · ${activeModelShort}`,
        isBase,
        text
      );
      replyRow.appendChild(slot.card);
      scrollBottom();
      await streamIntoSlot(slot, msgs, mode);
      if (!isBase && slot.rawText.trim()) {
        history.push({ role: "user", content: text });
        history.push({ role: "assistant", content: slot.rawText });
      }
    }
  } finally {
    busy = false;
    document.getElementById("sendBtn").disabled = !modelReady;
    scrollBottom();
    input.focus();
  }
}

const pi = document.getElementById("promptInput");
pi.addEventListener("input", () => {
  pi.style.height = "auto";
  pi.style.height = Math.min(140, pi.scrollHeight) + "px";
});
pi.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SRI-LANKA-GPT V2 Studio UI")
    parser.add_argument("--port", type=int, default=7861, help="Port to listen on (default: 7861)")
    parser.add_argument("--adapter", type=Path, default=ADAPTER_DIR, help="Path to LoRA adapter directory")
    cli_args = parser.parse_args()
    ADAPTER_DIR = cli_args.adapter

    print(f"Starting SRI-LANKA-GPT V2 Studio at http://127.0.0.1:{cli_args.port} (adapter={ADAPTER_DIR})")
    uvicorn.run(app, host="127.0.0.1", port=cli_args.port, log_level="info")
