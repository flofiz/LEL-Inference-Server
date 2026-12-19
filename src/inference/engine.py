import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
import json
import math
import os
from pathlib import Path
import sys
from typing import AsyncGenerator

from fastapi import BackgroundTasks
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse, Response
from inference.rswa_policy import (
    apply_config_window, assert_config, assert_vision_config, discover, engine_options,
    install_rswa_window_property, with_window,
)

QWEN_VERSION = "qwen35"

import time
from processing.postprocessing import postprocess_line, postprocess_output, add_metadata
from processing.image_config import image_settings
from processing.stream_metrics import ScoredLines, score_range, token_text_spans
from processing.html_output import (
    HTML_CONTEXT_LENGTH, HTML_MAX_TOKENS, stream_html_fragments, unwrap_html_fragment,
)
from processing.table_postcorrect import collapse_rowspan_continuations, postcorrect_html_fragment
from processing.html_json import collect_html_as_json, stream_html_as_json
from templates.tasks.HTML import HTML_PBD_PROMPT, HTML_PROMPT
from templates.tasks.HTR import QWEN35_PBD_USER
if QWEN_VERSION == "qwen25":
    from templates.system.HTR import SYSTEM
    from templates.tasks.HTR import PROMPT
elif QWEN_VERSION == "qwen35":
    from templates.system.HTR import QWEN35_SYSTEM as SYSTEM
    from templates.tasks.HTR import QWEN35_USER as PROMPT
from PIL import Image
from io import BytesIO
from typing import List, Dict

import logging

_POSTPROCESS_EXECUTOR = ThreadPoolExecutor(
    max_workers=min(16, max(4, (os.cpu_count() or 4))),
    thread_name_prefix="htr-postproc",
)

class _VLLMToRayHandler(logging.Handler):
    """Redirige les logs vllm vers le logger ray.serve."""
    def __init__(self, target_logger: logging.Logger):
        super().__init__()
        self.target_logger = target_logger

    def emit(self, record: logging.LogRecord):
        # Préfixer le nom pour distinguer l'origine
        record.name = f"ray.serve.vllm.{record.name}"
        self.target_logger.handle(record)

LATIN_CHARS = r"[A-Za-zÀ-ÖØ-öø-ÿ0-9 ,\.\'\"\-]+"
latin1_regex = r"^[\x09\x0A\x0D\x20-\x7E\xA0-\xFF]+$"
ANGLE = r"-?(90|[0-8]?\d)(\.\d+)?"
COORD = r"-?\d+(\.\d+)?"

LINE = rf"{LATIN_CHARS}\t{COORD}\t{COORD}\t{COORD}\t{COORD}\t{ANGLE}\n"

guided_regex = rf"```tsv\n{LINE}+```"
class HTREngine:
    def __init__(self, name, *, require_rswa=False, standard_mtp=False, enable_thinking=False,
                 stat_loggers=None, mtp_tokens=1, patch_size=None, max_patches=None,
                 benchmark_diagnostics=False, rswa_window=None, **kwargs):
        """
        Construct a VLLM deployment.

        Refer to https://github.com/vllm-project/vllm/blob/main/vllm/engine/arg_utils.py
        for the full list of arguments.

        Args:
            model: name or path of the huggingface model to use
            download_dir: directory to download and load the weights,
                default to the default cache dir of huggingface.
            use_np_weights: save a numpy copy of model weights for
                faster loading. This can increase the disk usage by up to 2x.
            use_dummy_weights: use dummy values for model weights.
            dtype: data type for model weights and activations.
                The "auto" option will use FP16 precision
                for FP32 and FP16 models, and BF16 precision.
                for BF16 models.
            seed: random seed.
            worker_use_ray: use Ray for distributed serving, will be
                automatically set when using more than 1 GPU
            pipeline_parallel_size: number of pipeline stages.
            tensor_parallel_size: number of tensor parallel replicas.
            block_size: token block size.
            swap_space: CPU swap space size (GiB) per GPU.
            gpu_memory_utilization: the percentage of GPU memory to be used for
                the model executor
            max_num_batched_tokens: maximum number of batched tokens per iteration
            max_num_seqs: maximum number of sequences per iteration.
            disable_log_stats: disable logging statistics.
            engine_use_ray: use Ray to start the LLM engine in a separate
                process as the server process.
            disable_log_requests: disable logging requests.
        """
        self.name = name
        self.enable_thinking = enable_thinking
        self.image_settings = image_settings(QWEN_VERSION, patch_size=patch_size, max_patches=max_patches)
        self.logger = logging.getLogger("ray.serve")
        self.rswa_policy = discover(kwargs["model"])
        self._rswa_window_override = rswa_window
        if rswa_window is not None:
            if self.rswa_policy is None or self.rswa_policy.window is None:
                raise ValueError("rswa_window requires an RSWA checkpoint")
            native_window = self.rswa_policy.window
            self.rswa_policy = with_window(self.rswa_policy, rswa_window)
            if self.rswa_policy.window != native_window:
                self.logger.warning(
                    "Using non-native RSWA window %d (checkpoint native window is %d)",
                    self.rswa_policy.window,
                    native_window,
                )
        if type(benchmark_diagnostics) is not bool or (benchmark_diagnostics and self.rswa_policy is None):
            raise ValueError("benchmark_diagnostics must be a boolean and requires RSWA")
        self.benchmark_diagnostics = benchmark_diagnostics
        if benchmark_diagnostics:
            if kwargs.get("disable_log_stats"):
                raise ValueError("benchmark_diagnostics requires vLLM request statistics")
            kwargs.setdefault("per_request_spec_decode_metrics", "summary")
        self.is_pbd = self.rswa_policy is not None and self.rswa_policy.is_pbd
        self.html_prompt = HTML_PBD_PROMPT if self.is_pbd else HTML_PROMPT
        self.tsv_prompt = QWEN35_PBD_USER if self.is_pbd else PROMPT
        self.mtp_tokens = mtp_tokens
        self.vision_graph = kwargs.get("vision_cuda_graph", False)
        default_vision_backend = "FLASH_ATTN" if self.is_pbd else "TORCH_SDPA"
        self.vision_backend = kwargs.get("mm_encoder_attn_backend", default_vision_backend)
        self._prompt_cache = {}
        self._special_ids_cache = None
        if self.rswa_policy is not None:
            if require_rswa and self.rswa_policy.window is None:
                raise ValueError("HTR_REQUIRE_RSWA is set but the checkpoint uses full attention (allow_rswa=false)")
            if self.is_pbd:
                # 2 threads minimize GIL contention in Qwen3VLProcessor across concurrent requests
                # (8 threads slow 66 concurrent crops down ~6.8x due to GIL/lock thrashing).
                os.environ.setdefault("VLLM_MM_WORKERS", "2")
                os.environ.setdefault("PBD_COALESCE_STEPS", "6")
                # Keep CPU pre_prune active while disabling Halo-Skip (-0.4% speed vs +1.0% CER + 2 loops).
                os.environ.setdefault(
                    "QWEN35_VIT_SPARSE_JSON",
                    '{"mode":"none","halo_skip_enabled":false}',
                )
            kwargs = engine_options(
                self.rswa_policy, kwargs, mtp_tokens=mtp_tokens,
                override_window=self._rswa_window_override is not None,
            )
            os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            if self.is_pbd:
                import torch
                from inference.pbd_runtime import verify_pbd_runtime

                # Match vLLM's internal 1-thread CPU worker budget so parallel _mm_executor calls
                # never contend on _TORCH_THREADS_LOCK or oversubscribe CPU threads.
                if torch.get_num_threads() != 1:
                    torch.set_num_threads(1)
                if mtp_tokens and not (Path(kwargs["model"]) / "mtp_weights.safetensors").is_file():
                    raise ValueError("PBD with MTP requires mtp_weights.safetensors")
                verify_pbd_runtime(multi_step=mtp_tokens > 1, vision_graph=self.vision_graph)
            else:
                from inference.rswa_patch import verify_or_apply

                verify_or_apply(mtp3=mtp_tokens > 1)
        elif require_rswa:
            raise ValueError("HTR_REQUIRE_RSWA is set but the checkpoint has no RSWA manifest")
        else:
            if kwargs.pop("vision_cuda_graph", False):
                raise ValueError("vision_cuda_graph is only supported on PBD")
            if standard_mtp:
                kwargs.setdefault("speculative_config", {"method": "mtp", "num_speculative_tokens": 2})

        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.engine.async_llm_engine import AsyncLLMEngine

        if stat_loggers is None:
            from vllm.v1.metrics.ray_wrappers import RayPrometheusStatLogger

            stat_loggers = [RayPrometheusStatLogger]

        # 1. Configurer le handler de redirection AVANT la création de l'engine
        handler = _VLLMToRayHandler(self.logger)
        vllm_root = logging.getLogger("vllm")
        vllm_root.handlers.clear()
        vllm_root.addHandler(handler)
        vllm_root.propagate = False
        vllm_root.setLevel(logging.INFO)

        # 2. Créer l'engine (vllm va créer des loggers enfants ici)
        args = AsyncEngineArgs(**kwargs)
        if self.rswa_policy is None:
            self.engine = AsyncLLMEngine.from_engine_args(
                args, stat_loggers=stat_loggers
            )
        else:
            config = args.create_engine_config()
            if self._rswa_window_override is not None:
                install_rswa_window_property()
                apply_config_window(config, self.rswa_policy.window)
            assert_config(config, self.rswa_policy.window, is_pbd=self.is_pbd)
            backend, _ = assert_vision_config(config, is_pbd=self.is_pbd, expected_graph=self.vision_graph)
            if backend != self.vision_backend:
                raise RuntimeError(f"Effective vision backend {backend} differs from requested {self.vision_backend}")
            self.engine = AsyncLLMEngine.from_vllm_config(
                config,
                stat_loggers=stat_loggers,
                enable_log_requests=args.enable_log_requests,
                disable_log_stats=args.disable_log_stats,
            )

        # 3. Nettoyer tous les loggers enfants vllm.* créés pendant l'init
        #    → les laisser propager vers vllm_root (qui a notre handler)
        for name, lgr in logging.Logger.manager.loggerDict.items():
            if name.startswith("vllm") and isinstance(lgr, logging.Logger):
                lgr.handlers.clear()
                lgr.propagate = True  # remonte vers vllm_root → notre handler

    async def verify_ready(self):
        if self.rswa_policy is None:
            return
        window = self.rswa_policy.window
        try:
            ranks = await self.engine.collective_rpc("rswa_inspect", timeout=60, args=(window, self.is_pbd))
            if (len(ranks) != 1 or ranks[0]["rank"] != 0 or ranks[0]["window"] != window
                    or ranks[0]["mtp_tokens"] != self.mtp_tokens
                    or ranks[0]["pbd"] is not self.is_pbd
                    or ranks[0]["vision_backend"] != self.vision_backend
                    or ranks[0]["vision_cuda_graph"] is not self.vision_graph
                    or not ranks[0]["runtime_enforced"]):
                raise RuntimeError(f"Missing or incompatible RSWA worker attestation: {ranks!r}")
        except Exception:
            self.shutdown()
            raise
        self.logger.info("RSWA ready: %s", ranks[0])
        return ranks[0]

    def benchmark_requested(self, request):
        return (
            getattr(self, "benchmark_diagnostics", False)
            and request.headers.get("x-htr-benchmark") == "1"
            and request.client is not None
            and request.client.host in {"127.0.0.1", "::1"}
            and request.url.hostname in {"127.0.0.1", "::1", "localhost"}
        )

    async def benchmark_snapshot(self, request):
        if not self.benchmark_requested(request):
            raise HTTPException(404)
        config = self.engine.vllm_config
        ranks = await self.engine.collective_rpc("rswa_benchmark_snapshot", timeout=10)
        result, = ranks
        return {
            "settings": {
                "model": self.name,
                "mtp_tokens": self.mtp_tokens,
                "vision_backend": self.vision_backend,
                "vision_cuda_graph": self.vision_graph,
                "encoder_profiling": config.observability_config.enable_mm_processor_stats,
                "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
                "max_num_seqs": config.scheduler_config.max_num_seqs,
                **self.image_settings,
            },
            **result,
        }

    def shutdown(self):
        engine = getattr(self, "engine", None)
        if engine is not None:
            self.engine = None
            engine.shutdown()

    def get_model_info(self):
        return {"model": self.name}

    def _get_special_ids(self):
        tokenizer = self.engine.get_tokenizer()
        tok_id = id(tokenizer)
        cache = getattr(self, "_special_ids_cache", None)
        if cache is not None and cache[0] == tok_id:
            return cache[1]
        special_ids = frozenset(getattr(tokenizer, "all_special_ids", ()))
        self._special_ids_cache = (tok_id, special_ids)
        return special_ids

    def _get_cached_prompt_text(self, tokenizer, prompt, *, qwen_version="qwen35"):
        if tokenizer is None:
            return None
        cache = getattr(self, "_prompt_cache", None)
        if cache is None:
            cache = {}
            self._prompt_cache = cache
        key = (id(tokenizer), prompt, SYSTEM, qwen_version, self.enable_thinking)
        rendered = cache.get(key)
        if rendered is None:
            from processing.preprocessing import render_chat_prompt

            rendered = render_chat_prompt(
                tokenizer, prompt, SYSTEM,
                qwen_version=qwen_version, enable_thinking=self.enable_thinking,
            )
            if len(cache) >= 32:
                cache.clear()
            cache[key] = rendered
        return rendered

    def _get_loop_semaphore(self, attr_name, limit):
        loop = asyncio.get_running_loop()
        cached = getattr(self, attr_name, None)
        if cached is None or cached[0] is not loop:
            sem = asyncio.Semaphore(limit)
            setattr(self, attr_name, (loop, sem))
            return sem
        return cached[1]

    async def _prepare_inputs_async(self, contents, prompt, *, qwen_version="qwen35", return_size=False, split=True):
        preprocessing_mod = sys.modules.get("processing.preprocessing")
        if preprocessing_mod is None:
            import processing.preprocessing as preprocessing_mod

        split_kwargs = {} if split else {"split": False}
        tokenizer = self.engine.get_tokenizer()
        async with self._get_loop_semaphore("_prep_sem", 8):
            if return_size and hasattr(preprocessing_mod, "get_inputs_and_size_async"):
                text_prompt = self._get_cached_prompt_text(tokenizer, prompt, qwen_version=qwen_version)
                return await preprocessing_mod.get_inputs_and_size_async(
                    contents, tokenizer, prompt, SYSTEM,
                    qwen_version=qwen_version, enable_thinking=self.enable_thinking,
                    text_prompt=text_prompt, **self.image_settings, **split_kwargs,
                )
            if hasattr(preprocessing_mod, "get_inputs_async"):
                text_prompt = self._get_cached_prompt_text(tokenizer, prompt, qwen_version=qwen_version)
                crops = await preprocessing_mod.get_inputs_async(
                    contents, tokenizer, prompt, SYSTEM,
                    qwen_version=qwen_version, enable_thinking=self.enable_thinking,
                    text_prompt=text_prompt, **self.image_settings, **split_kwargs,
                )
                return (crops, None) if return_size else crops
            # Compatible fallback for unit tests that monkeypatch a sync SimpleNamespace(get_inputs=...).
            loop = asyncio.get_running_loop()
            crops = await loop.run_in_executor(
                None,
                lambda: list(preprocessing_mod.get_inputs(
                    contents, tokenizer, prompt, SYSTEM,
                    qwen_version=qwen_version, enable_thinking=self.enable_thinking,
                    **self.image_settings, **split_kwargs,
                )),
            )
            return (crops, None) if return_size else crops

    async def _render_inputs_for_engine(self, inputs_list):
        """Pre-render crops through a bounded async pool feeding GPU prefill immediately."""
        renderer = getattr(self.engine, "renderer", None)
        model_config = getattr(getattr(self.engine, "vllm_config", None), "model_config", None)
        if (
            inputs_list
            and renderer is not None
            and hasattr(renderer, "render_cmpl_async")
            and model_config is not None
        ):
            from vllm.renderers.inputs.preprocess import parse_model_prompt

            parsed = [parse_model_prompt(model_config, item) for item in inputs_list]
            render_workers = max(1, int(os.environ.get("VLLM_MM_WORKERS", "2") or 2))
            async with self._get_loop_semaphore("_render_sem", render_workers):
                return await renderer.render_cmpl_async(parsed)
        return inputs_list

    @staticmethod
    def _postprocess_spans_batch(spans_batch, params, logger):
        results = []
        char_logprob = 0.0
        char_ppl_count = 0.0
        for spans in spans_batch:
            line = "".join(piece for piece, _, _ in spans)
            if "```" in line:
                continue
            try:
                processed = postprocess_line(line, *params)
            except Exception:
                logger.exception("Format de ligne inattendu : %s", line)
                continue
            line_sum, line_count = score_range(spans)
            label = processed["label"]
            start = len(line) - len(line.lstrip())
            char_sum, char_count = score_range(spans, start, start + len(label))
            char_logprob += char_sum
            char_ppl_count += char_count
            processed["line_perplexity"] = round(math.exp(-line_sum / line_count), 3) if line_count else 0
            processed["char_perplexity"] = round(math.exp(-char_sum / char_count), 3) if char_count else 0
            results.append((json.dumps(processed) + "\n").encode("utf-8"))
        return results, char_logprob, char_ppl_count

    async def stream_results(self, results_generator, params) -> AsyncGenerator[bytes, None]:
        lines = ScoredLines()
        file_logprob = char_logprob = 0.0
        file_length = 0
        char_ppl_count = 0.0
        special_ids = self._get_special_ids()
        loop = asyncio.get_running_loop()
        async with aclosing(results_generator):
            async for request_output in results_generator:
                output, = request_output.outputs
                selected = [
                    (token, probs[token])
                    for token, probs in zip(output.token_ids, output.logprobs or (), strict=True)
                ]
                file_logprob += sum(prob.logprob for _, prob in selected)
                file_length += len(selected)
                spans_batch = [
                    spans
                    for text, logprob, weight in token_text_spans(output.text, selected, special_ids)
                    for spans in lines.push(text, logprob, weight)
                ]
                if not spans_batch:
                    continue
                if len(spans_batch) >= 4:
                    encoded_lines, delta_char_lp, delta_char_cnt = await loop.run_in_executor(
                        _POSTPROCESS_EXECUTOR,
                        self._postprocess_spans_batch,
                        spans_batch,
                        params,
                        self.logger,
                    )
                else:
                    encoded_lines, delta_char_lp, delta_char_cnt = self._postprocess_spans_batch(
                        spans_batch, params, self.logger,
                    )
                char_logprob += delta_char_lp
                char_ppl_count += delta_char_cnt
                for payload in encoded_lines:
                    yield payload
        metadata = {
            "metrics": {
                "file_perplexity": file_logprob,
                "file_length": file_length,
                "char_perplexity": char_logprob,
                "char_ppl_count": char_ppl_count,
            }
        }
        yield (json.dumps(metadata) + "\n").encode("utf-8")

    async def stream_multiple_results(self, generators_infos: List, pages_params: List, metadata: Dict) -> AsyncGenerator[bytes, None]:
        queue = asyncio.Queue(maxsize=128)
        metadata_json = json.dumps({"metadata": metadata}) + "\n"
        yield metadata_json.encode("utf-8")
        all_metrics = []

        async def enqueue_results(generator_info, params):
            async for chunk in self.stream_results(generator_info, params):
                decoded = json.loads(chunk.decode("utf-8").strip())
                if "metrics" in decoded:
                    all_metrics.append(decoded["metrics"])
                else:
                    await queue.put(chunk)

        tasks = [asyncio.create_task(enqueue_results(gen_info, params)) for gen_info, params in zip(generators_infos, pages_params)]

        async def mark_done():
            try:
                await asyncio.gather(*tasks)
                if all_metrics:
                    total_len = sum(m["file_length"] for m in all_metrics)
                    total_chars = sum(m["char_ppl_count"] for m in all_metrics)
                    avg_file_perplexity = (
                        math.exp(-sum(m["file_perplexity"] for m in all_metrics) / total_len)
                        if total_len > 0 else 0
                    )
                    avg_char_perplexity = (
                        math.exp(-sum(m["char_perplexity"] for m in all_metrics) / total_chars)
                        if total_chars > 0 else 0
                    )
                    final_metrics = {
                        "file_perplexity": avg_file_perplexity,
                        "char_perplexity": avg_char_perplexity,
                    }
                    await queue.put((json.dumps({"metadata": {"metrics": final_metrics}}) + "\n").encode("utf-8"))
            finally:
                await queue.put(None)  # Sentinel value to indicate completion or error cleanup

        done_task = asyncio.create_task(mark_done())
        try:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            for task in tasks:
                task.cancel()
            done_task.cancel()
            await asyncio.gather(*tasks, done_task, return_exceptions=True)

    async def may_abort_request(self, request_id) -> None:
        await self.engine.abort(request_id)

    @staticmethod
    def _is_truthy(value) -> bool:
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    async def _read_upload(self, request):
        form = await request.form()
        image = form["image"]
        contents = await image.read()
        self.logger.info("%s", image.filename)
        return contents

    async def _read_upload_and_split(self, request):
        form = await request.form()
        image = form["image"]
        contents = await image.read()
        self.logger.info("%s", image.filename)
        query_flag = getattr(request, "query_params", {}).get("single_page")
        form_flag = form.get("single_page")
        single_page = self._is_truthy(form_flag) or self._is_truthy(query_flag)
        return contents, not single_page

    async def _read_image(self, request):
        contents = await self._read_upload(request)

        def image_size():
            with Image.open(BytesIO(contents)) as page:
                return page.size

        image_width, image_height = await asyncio.to_thread(image_size)
        metadata = {"imageWidth": image_width, "imageHeight": image_height, "model": self.name}
        return contents, metadata

    async def _read_and_prepare(self, request, prompt, *, qwen_version="qwen35"):
        read_start = time.perf_counter()
        custom_read = getattr(self._read_image, "__func__", None) is not HTREngine._read_image
        if custom_read:
            contents, metadata = await self._read_image(request)
            read_s = time.perf_counter() - read_start
            prep_start = time.perf_counter()
            query_flag = getattr(request, "query_params", {}).get("single_page") if request is not None else None
            crops = await self._prepare_inputs_async(
                contents, prompt, qwen_version=qwen_version, split=not self._is_truthy(query_flag),
            )
            prep_s = time.perf_counter() - prep_start
            return contents, metadata, crops, read_s, prep_s

        contents, split = await self._read_upload_and_split(request)
        read_s = time.perf_counter() - read_start
        prep_start = time.perf_counter()
        crops, size = await self._prepare_inputs_async(
            contents, prompt, qwen_version=qwen_version, return_size=True, split=split,
        )
        if size is None:
            def image_size():
                with Image.open(BytesIO(contents)) as page:
                    return page.size
            size = await asyncio.to_thread(image_size)
        image_width, image_height = size
        metadata = {"imageWidth": image_width, "imageHeight": image_height, "model": self.name}
        prep_s = time.perf_counter() - prep_start
        return contents, metadata, crops, read_s, prep_s

    async def transcribe(self, request: Request, stream: bool = False) -> Response:
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.utils import random_uuid

        context = self.engine.vllm_config.model_config.max_model_len
        if context < HTML_CONTEXT_LENGTH:
            raise HTTPException(503, f"HTML transcription requires a context of at least {HTML_CONTEXT_LENGTH} tokens")

        contents, metadata, crops, read_s, prep_s = await self._read_and_prepare(
            request, self.html_prompt, qwen_version="qwen35",
        )
        render_start = time.perf_counter()
        rendered_inputs = await self._render_inputs_for_engine([inputs for inputs, _, _ in crops])
        render_s = time.perf_counter() - render_start
        preprocess_ms = (prep_s + render_s) * 1000
        read_ms = read_s * 1000
        sampling = SamplingParams(
            temperature=0.0,
            max_tokens=HTML_MAX_TOKENS,
            logprobs=1,
            output_kind=RequestOutputKind.DELTA,
        )
        pages = [
            {"offsetX": offset, "width": round(1000 / ratios[0]), "height": round(1000 / ratios[1])}
            for _, ratios, offset in crops
        ]
        request_ids = [random_uuid() for _ in crops]
        if hasattr(self, "logger") and self.logger is not None:
            self.logger.info(
                "HTR_JSON_FROM_HTML_PREPROCESS request_ids=%s bytes=%d crops=%d read_s=%.3f prep_s=%.3f render_s=%.3f",
                ",".join(request_ids), len(contents), len(crops), read_s, prep_s, render_s,
            )
        outputs = [
            self.engine.generate(rendered, sampling, request_id=request_id)
            for rendered, request_id in zip(rendered_inputs, request_ids, strict=True)
        ]
        special_ids = self._get_special_ids()

        if stream:
            return StreamingResponse(
                stream_html_as_json(metadata, pages, crops, outputs, special_ids),
                media_type="application/x-ndjson",
                headers={
                    "X-Accel-Buffering": "no",
                    "Cache-Control": "no-cache, no-transform",
                    "Server-Timing": f"htr_preprocess;dur={preprocess_ms:.3f}, htr_read;dur={read_ms:.3f}",
                },
            )

        result = await collect_html_as_json(metadata, pages, crops, outputs, special_ids)
        return JSONResponse(result)

    async def transcribe_html(self, request: Request, stream: bool = False, postcorrect: bool = False) -> Response:
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.utils import random_uuid

        context = self.engine.vllm_config.model_config.max_model_len
        if context < HTML_CONTEXT_LENGTH:
            raise HTTPException(503, f"HTML transcription requires a context of at least {HTML_CONTEXT_LENGTH} tokens")

        query_post = getattr(request, "query_params", {}).get("postcorrect") if request is not None else None
        use_postcorrect = postcorrect or self._is_truthy(query_post)

        contents, metadata, crops, read_s, prep_s = await self._read_and_prepare(
            request, self.html_prompt, qwen_version="qwen35",
        )
        crop_images = [
            inputs["multi_modal_data"]["image"][0]
            if isinstance(inputs, dict) and isinstance(inputs.get("multi_modal_data"), dict) and inputs["multi_modal_data"].get("image")
            else None
            for inputs, _, _ in crops
        ]
        render_start = time.perf_counter()
        rendered_inputs = await self._render_inputs_for_engine([inputs for inputs, _, _ in crops])
        render_s = time.perf_counter() - render_start
        preprocess_ms = (prep_s + render_s) * 1000
        read_ms = read_s * 1000
        sampling = SamplingParams(
            temperature=0.0,
            max_tokens=HTML_MAX_TOKENS,
            output_kind=RequestOutputKind.DELTA if stream else RequestOutputKind.FINAL_ONLY,
        )
        pages = [
            {"offsetX": offset, "width": round(1000 / ratios[0]), "height": round(1000 / ratios[1])}
            for _, ratios, offset in crops
        ]
        request_ids = [random_uuid() for _ in crops]
        if hasattr(self, "logger") and self.logger is not None:
            self.logger.info(
                "HTR_HTML_PREPROCESS request_ids=%s bytes=%d crops=%d read_s=%.3f prep_s=%.3f render_s=%.3f",
                ",".join(request_ids), len(contents), len(crops), read_s, prep_s, render_s,
            )
        outputs = [
            self.engine.generate(rendered, sampling, request_id=request_id)
            for rendered, request_id in zip(rendered_inputs, request_ids, strict=True)
        ]
        if stream:
            return StreamingResponse(
                stream_html_fragments(
                    metadata,
                    pages,
                    outputs,
                    diagnostics=self.benchmark_requested(request),
                    include_timing=getattr(request, "query_params", {}).get("timing") == "1",
                    postcorrect=use_postcorrect,
                    crop_images=crop_images,
                ),
                media_type="application/x-ndjson",
                headers={
                    "X-Accel-Buffering": "no",
                    "Cache-Control": "no-cache, no-transform",
                    "Server-Timing": f"htr_preprocess;dur={preprocess_ms:.3f}, htr_read;dur={read_ms:.3f}",
                    "X-HTR-Fragment-Ids": ", ".join(request_ids),
                },
            )

        async def generate_fragment(iterator, page, crop_img):
            output = None
            async with aclosing(iterator):
                async for result in iterator:
                    output, = result.outputs
            if output is None:
                raise RuntimeError("vLLM returned no HTML completion")
            text = output.text
            extra = {}
            if use_postcorrect and "<table" in text:
                text, stats = await asyncio.to_thread(postcorrect_html_fragment, text, crop_image=crop_img)
                if stats.get("changed"):
                    extra["postCorrection"] = stats
            elif "<table" in text and ('rowspan="0"' in text or "rowspan='0'" in text):
                text = collapse_rowspan_continuations(text)
            return {
                "html": unwrap_html_fragment(text),
                **page,
                "finishReason": output.finish_reason,
                **extra,
            }

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(generate_fragment(iterator, page, crop_img))
                     for iterator, page, crop_img in zip(outputs, pages, crop_images, strict=True)]
        return JSONResponse({**metadata, "pages": [task.result() for task in tasks]})

    #TODO: retranscribe endpoint

    async def __call__(self, request: Request, image: Image, prompt: str, metadata: dict, request_dict: dict, stream: bool = False, prepared_crops=None) -> Response:
        """Generate completion for the request.

        The request should be a JSON object with the following fields:
        - prompt: the prompt to use for the generation.
        - stream: whether to stream the results or not.
        - other fields: the sampling parameters (See `SamplingParams` for details).
        """
        from vllm.sampling_params import RequestOutputKind, SamplingParams, StructuredOutputsParams
        from vllm.utils import random_uuid
        
        t0 = time.time()
        self.logger.info(f"[CALL START] ts={t0:.3f}")
        request_dict["temperature"] = 0.0
        generators_infos = []
        pages_params = []
        requests_ids = []
        guided_decoding_params = None if self.is_pbd else StructuredOutputsParams(regex=latin1_regex)
        sampling_params = SamplingParams(
            structured_outputs=guided_decoding_params,
            output_kind=RequestOutputKind.DELTA,
            **request_dict,
        )
        crops = prepared_crops if prepared_crops is not None else await self._prepare_inputs_async(
            image, self.tsv_prompt, qwen_version=QWEN_VERSION,
        )
        rendered_inputs = await self._render_inputs_for_engine([inputs for inputs, _, _ in crops])

        for rendered, (_, ratio, offset) in zip(rendered_inputs, crops, strict=True):
            request_id = random_uuid()
            results_generator = self.engine.generate(
                rendered,
                sampling_params,
                request_id=request_id
            )
            generators_infos.append(results_generator)
            requests_ids.append(request_id)
            pages_params.append((ratio, offset))

        if stream:
            return StreamingResponse(
                self.stream_multiple_results(generators_infos, pages_params, metadata),
                media_type="application/x-ndjson",
                headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache, no-transform"},
            )
        else:
            async def consume_generator(gen, req_id, params):
                # Non-streaming: reuses stream_results to centralize perplexity scoring.
                if await request.is_disconnected():
                    await self.engine.abort(req_id)
                    return None
                shapes = []
                metrics = None
                async for chunk in self.stream_results(gen, params):
                    decoded = json.loads(chunk.decode("utf-8").strip())
                    if "metrics" in decoded:
                        metrics = decoded["metrics"]
                    else:
                        shapes.append(decoded)
                return shapes, metrics

            results = await asyncio.gather(*[consume_generator(gen, id, params) for gen, id, params in zip(generators_infos, requests_ids, pages_params)])
            all_shapes = []
            all_metrics = []
            for result in results:
                if result is None:
                    return Response(status_code=499)
                shapes, metrics = result
                all_shapes += shapes
                if metrics:
                    all_metrics.append(metrics)

            if all_metrics:
                total_file_length = sum(m["file_length"] for m in all_metrics)
                total_char_ppl_count = sum(m["char_ppl_count"] for m in all_metrics)
                avg_file_perplexity = math.exp(-sum(m["file_perplexity"] for m in all_metrics) / total_file_length) if total_file_length > 0 else 0
                avg_char_perplexity = math.exp(-sum(m["char_perplexity"] for m in all_metrics) / total_char_ppl_count) if total_char_ppl_count > 0 else 0
                metadata["metrics"] = {"file_perplexity": avg_file_perplexity, "char_perplexity": avg_char_perplexity}

            output = add_metadata(all_shapes, metadata)
            self.logger.info(f"[CALL END] duration={time.time()-t0:.3f}s")
            return Response(content=json.dumps(output))
