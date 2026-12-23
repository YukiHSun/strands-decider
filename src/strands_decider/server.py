"""HTTP server exposing the System One API.

The path and the request and response shapes follow the public Jev API documentation.
JevBench's typesafe adapter runs against this server unchanged (evaluation/jevbench.md).
Compatibility with the Jev API itself is not verified.
"""

from __future__ import annotations

import base64
import collections
import contextlib
import io
import logging
import os
import threading
import time
import warnings
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

import anyio
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from . import __version__
from .clef import ClefEngine, is_clef, load_clef_engine
from .clef import resolve as resolve_clef
from .core import Request as DecisionRequest
from .decision import DecisionEngine, is_model_checkpoint, load_decision_engine
from .elephant import ElephantEngine, is_elephant, load_elephant_engine
from .elephant import resolve as resolve_elephant
from .h2o import H2OEngine, H2OEngineConfig, is_h2o, load_h2o_engine, resolve
from .infer import EngineConfig, PreparedRequest, SystemOneEngine, load_mlx
from .intern import InternEngine, is_intern, load_intern_engine
from .intern import resolve as resolve_intern
from .kev import KevEngine, is_kev, load_kev_engine
from .kev import resolve as resolve_kev
from .mapika import MapikaEngine, is_mapika, load_mapika_engine
from .mapika import resolve as resolve_mapika
from .modeling import StrandsDeciderModel, refuse_token_readout
from .pplx import PplxEngine, is_pplx, load_pplx_engine
from .pplx import resolve as resolve_pplx
from .refusals import EngineBusy, RequestRefused
from .schema import (
    ChoiceQuestion,
    NoulQuestion,
    Question,
    ScoreQuestion,
    SystemOneRequest,
    SystemOneResponse,
)
from .wald import WaldEngine, is_wald, load_wald_engine
from .wald import resolve as resolve_wald

logger = logging.getLogger(__name__)


def _needs_serialisation(device: str) -> bool:
    """MPS aborts the process with a Metal command-buffer assertion when two overlapping
    threads hit the same device. CUDA and CPU are thread-safe for inference, and the MLX
    engine runs every evaluation on a single worker thread."""
    return str(device).startswith("mps")


class MicroBatcher:
    """Queue concurrent v1 requests and score their rows in shared forwards."""

    def __init__(self, engine: SystemOneEngine, wait_ms: float = 0.0):
        self.engine = engine
        self.wait_s = max(0.0, float(wait_ms)) / 1000.0
        self._queue: collections.deque[_Pending] = collections.deque()
        self._cv = threading.Condition()
        self._closed = False
        self.stats = {"cycles": 0, "requests": 0, "max_requests_per_cycle": 0}
        self._thread = threading.Thread(
            target=self._loop,
            name="strands-decider-batcher",
            daemon=True,
        )
        self._thread.start()

    def submit(self, request: SystemOneRequest) -> SystemOneResponse:
        prepared = self.engine.prepare(request)
        item = _Pending(prepared, time.monotonic())
        with self._cv:
            if self._closed:
                raise RuntimeError("the request batcher is closed")
            self._queue.append(item)
            self._cv.notify()
        item.done.wait()
        if item.error is not None:
            raise item.error
        assert item.response is not None
        return item.response

    def close(self) -> None:
        """Stop the worker after every already-queued request has completed."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._thread.join()

    @staticmethod
    def _cost(item: _Pending) -> tuple[int, int]:
        prepared = item.prepared
        return (prepared.tokens, len(prepared.rows)) if prepared.rows is not None else (0, 1)

    def _take(self) -> list[_Pending] | None:
        config = self.engine.cfg
        with self._cv:
            while not self._queue and not self._closed:
                self._cv.wait()
            if not self._queue:
                return None
            deadline = self._queue[0].arrived_at + self.wait_s
            while True:
                tokens = rows = 0
                for item in self._queue:
                    item_tokens, item_rows = self._cost(item)
                    tokens, rows = tokens + item_tokens, rows + item_rows
                now = time.monotonic()
                if (
                    self._closed
                    or tokens >= config.batch_tokens
                    or rows >= config.batch_rows
                    or now >= deadline
                ):
                    break
                self._cv.wait(timeout=deadline - now)

            batch: list[_Pending] = []
            tokens = rows = 0
            while self._queue:
                item_tokens, item_rows = self._cost(self._queue[0])
                if batch and (
                    tokens + item_tokens > config.batch_tokens
                    or rows + item_rows > config.batch_rows
                ):
                    break
                batch.append(self._queue.popleft())
                tokens, rows = tokens + item_tokens, rows + item_rows
            return batch

    def _fail_pending(self, error: BaseException, current: list[_Pending]) -> None:
        """Fail every unsignalled request if the worker itself cannot continue."""
        with self._cv:
            self._closed = True
            pending = [*current, *self._queue]
            self._queue.clear()
            self._cv.notify_all()
        for item in pending:
            if item.done.is_set():
                continue
            item.error = error
            item.done.set()

    def _loop(self) -> None:
        batch: list[_Pending] = []
        try:
            while True:
                batch = self._take() or []
                if not batch:
                    return
                try:
                    results = self.engine.evaluate_prepared([item.prepared for item in batch])
                except BaseException as exc:
                    results = [exc] * len(batch)
                self.stats["cycles"] += 1
                self.stats["requests"] += len(batch)
                self.stats["max_requests_per_cycle"] = max(
                    self.stats["max_requests_per_cycle"], len(batch)
                )
                for item, result in zip(batch, results, strict=True):
                    if isinstance(result, BaseException):
                        item.error = result
                    else:
                        item.response = result
                    item.done.set()
                batch = []
        except BaseException as exc:
            self._fail_pending(exc, batch)


class _Pending:
    def __init__(self, prepared: PreparedRequest, arrived_at: float):
        self.prepared = prepared
        self.arrived_at = arrived_at
        self.done = threading.Event()
        self.response: SystemOneResponse | None = None
        self.error: BaseException | None = None


def warm_up(
    engine: SystemOneEngine
    | H2OEngine
    | ClefEngine
    | MapikaEngine
    | KevEngine
    | ElephantEngine
    | WaldEngine
    | InternEngine
    | PplxEngine,
    max_batch: int,
    vision: bool = False,
) -> None:
    """Ask every question kind, then every number of questions up to `max_batch`, once.

    On CUDA the first forward of a shape compiles kernels (Triton's, on a Qwen3.5 torso), once
    for each number of questions, whatever the state's length. A request with more than
    `max_batch` questions runs in chunks of at most `max_batch`, so these shapes cover every
    request after this. With `vision`, one image request too: see `_warm_up_image`.
    """
    state = "A warm-up request, answered before the server accepts requests."
    kinds: dict[str, Question] = {
        "noul": NoulQuestion(instructions="Is this a warm-up?"),
        "choice": ChoiceQuestion(instructions="Pick one.", criteria={"a": None, "b": None}),
        "score": ScoreQuestion(instructions="How warm is it?", criteria=["cold", "warm"]),
    }
    started = time.perf_counter()
    for name, question in kinds.items():
        engine.evaluate(SystemOneRequest(state=state, questions={name: question}))
    engine.evaluate(SystemOneRequest(state=state, questions=kinds))
    for n in range(2, max_batch + 1):
        questions: dict[str, Question] = {f"q{i}": kinds["noul"] for i in range(n)}
        engine.evaluate(SystemOneRequest(state=state, questions=questions))
    if vision:
        _warm_up_image(engine, state, kinds["noul"])
    print(f"[strands-decider] warmed up in {time.perf_counter() - started:.1f} s")


def _warm_up_image(
    engine: SystemOneEngine
    | H2OEngine
    | ClefEngine
    | MapikaEngine
    | KevEngine
    | ElephantEngine
    | WaldEngine
    | InternEngine
    | PplxEngine,
    state: str,
    question: Question,
) -> None:
    """One image request: the first one initialises the image path; after it, image requests
    reuse the text path's kernels, whatever the number of questions or images. The image is
    small, so the request fits any window.
    """
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (128, 128, 128)).save(buf, "PNG")
    image = base64.b64encode(buf.getvalue()).decode()
    engine.evaluate(SystemOneRequest(state=state, questions={"q": question}, images=[image]))


def _load_h2o(
    path: str,
    *,
    device: str,
    attention: str | None,
    model_name: str,
    attn_implementation: str | None,
    vision: bool = False,
) -> H2OEngine:
    if device == "mlx":
        from .h2o_mlx import load as load_h2o_mlx

        return load_h2o_mlx(path, attention, H2OEngineConfig(device="mlx", model_name=model_name))
    return load_h2o_engine(
        path,
        device=device,
        attention=attention,
        attn_implementation=attn_implementation,
        model_name=model_name,
        vision=vision,
    )


def create_app(
    checkpoint: str,
    *,
    device: str = "cuda",
    use_prefix_cache: bool = True,
    model_name: str | None = None,
    attn_implementation: str | None = None,
    max_batch: int = 32,
    vision: bool = False,
    max_batch_tokens: int | None = None,
    batching: bool | None = None,
    batch_wait_ms: float = 0.0,
    batch_tune: bool | None = None,
    device_map: str | None = None,
    warmup: bool = True,
    build_engine: Callable[
        [],
        SystemOneEngine
        | H2OEngine
        | ClefEngine
        | MapikaEngine
        | KevEngine
        | ElephantEngine
        | WaldEngine
        | InternEngine
        | PplxEngine,
    ]
    | None = None,
    max_concurrency: int | None = None,
    dtype: str | None = None,
    quantization: str | None = None,
    queue_timeout: float = 60.0,
    revision: str | None = None,
    max_length: int | None = None,
    attention: str | None = None,
    engine: str = "local",
    llama_server_url: str | None = None,
    llama_server_timeout: float = 60.0,
    noul_floor: float | None = None,
) -> FastAPI:
    """The app for `checkpoint`.

    A strands-decider decision checkpoint (decision_config.json) takes the v2 path with
    `dtype`, `queue_timeout`, `revision` and `max_length`. An h2o-lightning checkpoint is
    read with `attention` and optional `noul_floor` / `engine="llama-server"`; Wald uses
    `noul_floor` the same way. Clef, Mapika, Kev, elephant-1, Intern-Decision and
    pplx-decider-flash use this branch's engines. Other v1 strands-decider checkpoints keep
    the previous path.
    """
    from .h2o import ATTENTION_MODES, ENGINES, MLX_IMAGES_UNSUPPORTED, check_noul_floor
    from .h2o_llama import LlamaServerError
    from .infer import MLX_EXTRA_MESSAGE, load_engine, mlx_available

    if attention is not None and attention not in ATTENTION_MODES:
        raise ValueError(f"attention must be one of {list(ATTENTION_MODES)}, got {attention!r}")
    engine_name = engine
    floor = check_noul_floor(noul_floor)
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {list(ENGINES)}, got {engine!r}")
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError("--max-concurrency must be at least 1")

    # Identify the response's `model` by the checkpoint served, so multiple servers
    # on the same host cannot be confused. HF repo ids ("org/name") collapse to `name`.
    resolved_name = model_name or os.path.basename(checkpoint.rstrip("/")) or checkpoint

    # A model checkpoint gets its own app; anything else takes v1 / vendor paths below.
    # Tests that inject a v1 engine (`build_engine`) skip the check.
    if build_engine is None and is_model_checkpoint(checkpoint, revision=revision):
        if batching:
            raise ValueError("--batching is only supported for v1 model checkpoints")
        if batch_tune:
            raise ValueError("--batch-tune is only supported for v1 model checkpoints")
        if batch_wait_ms:
            raise ValueError("--batch-wait-ms is only supported for v1 model checkpoints")
        if device_map is not None and not device.startswith("cuda"):
            raise ValueError("--device-map splits the model across CUDA GPUs: use it with cuda")
        if vision:
            warnings.warn(
                "--vision is only supported for v1 model checkpoints; this one takes images when its "
                "decision_config.json inputs list them",
                stacklevel=2,
            )
        for flag, value in (
            ("--attention", attention),
            ("--engine", None if engine == "local" else engine),
            ("--llama-server-url", llama_server_url),
            ("--noul-floor", noul_floor),
        ):
            if value is not None:
                raise ValueError(
                    f"{flag} is not supported for strands-decider decision checkpoints"
                )
        decision = load_decision_engine(
            checkpoint,
            device=device,
            dtype=dtype,
            quantization=quantization,
            reuse_state=use_prefix_cache,
            max_batch=max_batch,
            max_batch_tokens=max_batch_tokens,
            max_length=max_length,
            model_name=resolved_name,
            max_concurrency=max_concurrency or 1,
            queue_timeout=queue_timeout,
            revision=revision,
            device_map=device_map,
        )
        if warmup:  # before uvicorn binds the listener
            _warm_up_decision(decision)
        return _decision_app(decision, checkpoint)

    for flag, value in (
        ("--dtype", dtype),
        ("--quantization", quantization),
        ("--max-length", max_length),
    ):
        if value is not None:
            raise ValueError(f"{flag} is not supported for v1 model checkpoints")
    # Vendor checkpoints still take --revision for Hub downloads. Plain v1 strands-decider
    # checkpoints follow upstream and refuse it. Detection uses is_* (config probe only),
    # not resolve(), so create_app does not download weights up front.
    if revision is not None:
        vendor = (
            engine != "local"
            or attention is not None
            or noul_floor is not None
            or llama_server_url is not None
            or is_h2o(checkpoint, revision)
            or is_clef(checkpoint, revision)
            or is_mapika(checkpoint, revision)
            or is_kev(checkpoint, revision)
            or is_elephant(checkpoint, revision)
            or is_wald(checkpoint, revision)
            or is_intern(checkpoint, revision)
            or is_pplx(checkpoint, revision)
        )
        if not vendor:
            raise ValueError("--revision is not supported for v1 model checkpoints")
    if device_map and (vision or not device.startswith("cuda")):
        raise ValueError("--device-map splits the text torso across CUDA GPUs: use it with cuda")
    if vision and device == "mlx" and engine == "local":
        # Checked before anything loads, so it is this error with or without the mlx extra.
        raise ValueError(
            f"--vision runs on torch devices (cuda, mps, cpu), not mlx: {MLX_IMAGES_UNSUPPORTED}"
        )

    config = EngineConfig(
        device=device,
        use_prefix_cache=use_prefix_cache,
        model_name=resolved_name,
        max_batch=max_batch,
        max_batch_tokens=max_batch_tokens,
        batch_rows=max_batch,
        batch_tokens=max_batch_tokens or EngineConfig.batch_tokens,
    )

    def _default_build_engine() -> (
        SystemOneEngine
        | H2OEngine
        | ClefEngine
        | MapikaEngine
        | KevEngine
        | ElephantEngine
        | WaldEngine
        | InternEngine
        | PplxEngine
    ):
        if engine == "llama-server":
            llama = load_engine(
                checkpoint,
                attention=attention,
                revision=revision,
                engine=engine,
                llama_server_url=llama_server_url,
                llama_server_timeout=llama_server_timeout,
            )
            assert isinstance(llama, H2OEngine)
            llama.cfg.model_name = resolved_name
            return llama
        h2o_path = resolve(checkpoint, revision, refuse_quantised=device != "mlx")
        if h2o_path is not None:
            if device == "mlx" and not mlx_available():
                raise RuntimeError(MLX_EXTRA_MESSAGE)
            return _load_h2o(
                h2o_path,
                device=device,
                attention=attention,
                model_name=resolved_name,
                attn_implementation=attn_implementation,
                vision=vision,
            )
        clef_path = resolve_clef(checkpoint, revision)
        if clef_path is not None:
            if device == "mlx" or device_map:
                raise ValueError(
                    "a Clef checkpoint runs on one torch device (cuda, mps or cpu): "
                    "--device mlx and --device-map are not supported for it"
                )
            return load_clef_engine(
                clef_path,
                device=device,
                model_name=resolved_name,
                attn_implementation=attn_implementation,
            )
        mapika_path = resolve_mapika(checkpoint, revision)
        if mapika_path is not None:
            if device == "mlx" or device_map or vision:
                raise ValueError(
                    "a Mapika decider checkpoint runs on one torch device (cuda, mps or cpu), "
                    "text only: --device mlx, --device-map and --vision are not supported for it"
                )
            return load_mapika_engine(
                mapika_path,
                device=device,
                model_name=resolved_name,
                attn_implementation=attn_implementation,
            )
        kev_path = resolve_kev(checkpoint, revision)
        if kev_path is not None:
            if device == "mlx" or device_map or vision:
                raise ValueError(
                    "a Kev checkpoint runs on one torch device (cuda, mps or cpu), text only: "
                    "--device mlx, --device-map and --vision are not supported for it"
                )
            return load_kev_engine(
                kev_path,
                device=device,
                model_name=resolved_name,
                attn_implementation=attn_implementation,
            )
        elephant_path = resolve_elephant(checkpoint, revision)
        if elephant_path is not None:
            if device == "mlx" or device_map or vision:
                raise ValueError(
                    "a qev checkpoint (elephant-1) runs on one torch device (cuda, mps or cpu), "
                    "text only: --device mlx, --device-map and --vision are not supported for it"
                )
            return load_elephant_engine(
                elephant_path,
                device=device,
                model_name=resolved_name,
                attn_implementation=attn_implementation,
            )
        wald_path = resolve_wald(checkpoint, revision)
        if wald_path is not None:
            if device == "mlx" or device_map or vision:
                raise ValueError(
                    "a Wald checkpoint runs on one torch device (cuda, mps or cpu), text only: "
                    "--device mlx, --device-map and --vision are not supported for it"
                )
            return load_wald_engine(
                wald_path,
                device=device,
                model_name=resolved_name,
                attn_implementation=attn_implementation,
                noul_floor=floor,
            )
        intern_path = resolve_intern(checkpoint, revision)
        if intern_path is not None:
            if device == "mlx" or device_map or vision:
                raise ValueError(
                    "an Intern-Decision checkpoint runs on one torch device (cuda, mps or cpu), "
                    "text only: --device mlx, --device-map and --vision are not supported for it"
                )
            return load_intern_engine(
                intern_path,
                device=device,
                model_name=resolved_name,
                attn_implementation=attn_implementation,
            )
        pplx_path = resolve_pplx(checkpoint, revision)
        if pplx_path is not None:
            if device == "mlx" or device_map or vision:
                raise ValueError(
                    "a pplx-decider-flash checkpoint runs on one torch device (cuda, mps or cpu), "
                    "text only: --device mlx, --device-map and --vision are not supported for it"
                )
            return load_pplx_engine(
                pplx_path,
                device=device,
                model_name=resolved_name,
                attn_implementation=attn_implementation,
            )
        if vision:
            from .vision import load_vision_engine

            return load_vision_engine(checkpoint, config, attn_implementation=attn_implementation)
        if device == "mlx":
            return load_mlx(checkpoint, config)
        model = StrandsDeciderModel.load(
            checkpoint, device_map=device_map, attn_implementation=attn_implementation
        )
        refuse_token_readout(model.config)
        return SystemOneEngine(model, config)

    # Tests inject a stub via `build_engine=...` to skip model loading. Construction
    # still runs under the lifespan, so a half-built engine is still closed.
    build = build_engine or _default_build_engine

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        loaded = build()
        if isinstance(loaded, H2OEngine) and floor is not None:
            # --noul-floor: the yes/no floor of an h2o-lightning engine, whatever its backend.
            loaded.cfg.noul_floor = floor
        if isinstance(loaded, WaldEngine) and floor is not None:
            loaded.cfg.noul_floor = None if floor == 0 else floor
        app.state.engine = loaded
        batcher: MicroBatcher | None = None
        app.state.batcher = None
        # None: requests share anyio's default worker pool (40 threads), as sync handlers do.
        app.state.limiter = anyio.CapacityLimiter(max_concurrency) if max_concurrency else None
        try:
            can_batch_rows = getattr(loaded, "can_batch_rows", None)
            batchable = bool(can_batch_rows()) if callable(can_batch_rows) else False
            batching_enabled = (
                batching if batching is not None else str(device).startswith("cuda") and batchable
            )
            if batching_enabled and not batchable:
                raise ValueError("cross-request batching is not supported by this v1 engine")
            tune_enabled = (
                batch_tune
                if batch_tune is not None
                else batching_enabled and str(device).startswith("cuda")
            )
            if tune_enabled and not batching_enabled:
                raise ValueError("--batch-tune requires batching")

            # The listener binds only after lifespan startup returns.
            if warmup:
                # An h2o-lightning engine forwards each question on its own, so a request's
                # shape does not depend on how many questions it has: the three kinds suffice.
                # A llama-server warms itself: warming it from here would only send it requests.
                if engine_name != "llama-server":
                    # A Clef engine answers a request in one forward of one record, whatever
                    # its number of questions: the three kinds suffice there too.
                    one = isinstance(
                        loaded,
                        H2OEngine
                        | ClefEngine
                        | MapikaEngine
                        | KevEngine
                        | ElephantEngine
                        | WaldEngine
                        | InternEngine
                        | PplxEngine,
                    )
                    warm_up(loaded, 1 if one else max_batch, vision=vision)
            # Only a v1 SystemOneEngine batches rows (`can_batch_rows`, checked above).
            if tune_enabled:
                tuned = cast(SystemOneEngine, loaded).tune_batching()
                print(
                    f"[strands-decider] batching tuned: rows per forward by width {tuned}",
                    flush=True,
                )
            if batching_enabled:
                batcher = MicroBatcher(cast(SystemOneEngine, loaded), batch_wait_ms)
                app.state.batcher = batcher
            yield
        finally:
            if batcher is not None:
                batcher.close()
            # The MLX engine owns a worker thread (see mlx_engine.MLXEngine); other engines
            # have nothing to close.
            close = getattr(loaded, "close", None)
            if callable(close):
                close()

    app = FastAPI(
        title="strands-decider System One",
        version=__version__,
        description="Typed, calibrated answers. Choice, Score and Noul over one state.",
        lifespan=lifespan,
    )

    engine_lock = threading.Lock()
    guard: contextlib.AbstractContextManager
    guard = engine_lock if _needs_serialisation(device) else contextlib.nullcontext()

    # async, like /ping below: FastAPI runs a sync dependency in the worker thread pool too.
    # Any, not SystemOneEngine | H2OEngine: FastAPI evaluates these annotations when the app is
    # built, and tests replace SystemOneEngine with a stub function.
    async def get_engine(request: Request) -> Any:
        return request.app.state.engine

    # SageMaker and AgentCore Runtime call /ping and /invocations; each is the same
    # handler as the path above it. /ping is async: a sync handler would wait for a free
    # thread in the pool that /invocations fills (40 threads), and SageMaker allows a
    # health check 2 s.
    @app.get("/health")
    @app.get("/ping")
    async def health(http: Request, eng: Any = Depends(get_engine)) -> dict:
        batcher: MicroBatcher | None = http.app.state.batcher
        fields = (
            eng.health_fields()
            if isinstance(
                eng,
                H2OEngine
                | ClefEngine
                | MapikaEngine
                | KevEngine
                | ElephantEngine
                | WaldEngine
                | InternEngine
                | PplxEngine,
            )
            else {
                "base_model": eng.model.config.base_model,
                "max_length": eng.model.config.max_length,
                "temperature": eng.model.config.temperature,
            }
        )
        return {
            "status": "ok",
            "model": eng.cfg.model_name,
            "checkpoint": checkpoint,
            **fields,
            "device": eng.cfg.device,
            "prefix_cache": eng.cfg.use_prefix_cache,
            "vision": vision,
            "batching": None
            if batcher is None
            else {
                "wait_ms": batch_wait_ms,
                "batch_tokens": eng.cfg.batch_tokens,
                "batch_rows": eng.cfg.batch_rows,
                "rows_by_width": eng.cfg.batch_rows_by_width,
                **batcher.stats,
            },
        }

    def evaluate(
        eng: SystemOneEngine
        | H2OEngine
        | ClefEngine
        | MapikaEngine
        | KevEngine
        | ElephantEngine
        | WaldEngine
        | InternEngine
        | PplxEngine,
        request: SystemOneRequest,
    ) -> SystemOneResponse:
        batcher: MicroBatcher | None = app.state.batcher
        if batcher is not None:
            return batcher.submit(request)
        with guard:
            return eng.evaluate(request)

    # The engine runs in a worker thread. With --max-concurrency N, at most N requests run at
    # once and the rest wait on the event loop, holding no thread and no GPU memory.
    @app.post("/v1/systemone", response_model=SystemOneResponse)
    @app.post("/invocations", response_model=SystemOneResponse)
    async def systemone(
        request: SystemOneRequest,
        http: Request,
        eng: Any = Depends(get_engine),
    ) -> JSONResponse:
        started = time.perf_counter()
        try:
            response = await anyio.to_thread.run_sync(
                evaluate, eng, request, limiter=http.app.state.limiter
            )
        except ValueError as exc:
            # Malformed permutation, etc. -- caller error.
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LlamaServerError as exc:
            # The llama-server behind this one failed: not the caller's error.
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000
        payload = response.model_dump()
        payload["latency_ms"] = round(elapsed_ms, 2)
        return JSONResponse(content=payload)

    return app


def _warm_up_decision(engine: DecisionEngine) -> None:
    """A request with a question of each kind, and one with an image if images are served, so
    that the first requests don't pay for lazy initialisation. A warm-up prompt longer than the
    served length is skipped."""
    state = "A warm-up request, answered before the server accepts requests."
    questions = {
        "noul": {"type": "noul", "instructions": "Is this a warm-up?"},
        "choice": {
            "type": "choice",
            "instructions": "Pick one.",
            "criteria": {"a": None, "b": None},
        },
        "score": {"type": "score", "instructions": "How warm is it?", "criteria": ["cold", "warm"]},
    }
    requests = [{"state": state, "questions": questions}]
    if engine.image_problem is None:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (128, 128, 128)).save(buf, "PNG")
        image = base64.b64encode(buf.getvalue()).decode("ascii")
        requests.append(
            {"state": state, "questions": {"noul": questions["noul"]}, "images": [image]}
        )
    started = time.perf_counter()
    for body in requests:
        try:
            engine.evaluate(DecisionRequest.model_validate(body))
        except RequestRefused as e:
            logger.warning("a warm-up request was skipped: %s", e)
    logger.debug("warmed up in %.1f s", time.perf_counter() - started)


def _decision_app(engine: DecisionEngine, checkpoint: str) -> FastAPI:
    """A model checkpoint on v1's paths, with v1's responses. The engine bounds its own
    concurrency, after its refusals and with a timeout (503), and its backend takes turns on MPS,
    so the app adds no limiter and no lock."""
    app = FastAPI(
        title="strands-decider System One",
        version=__version__,
        description="Typed, calibrated answers. Choice, Score and Noul over one state.",
    )
    app.state.engine = engine

    @app.get("/health")
    @app.get("/ping")
    async def health() -> dict:
        return {"status": "ok", "checkpoint": checkpoint, **engine.describe()}

    @app.post("/v1/systemone", response_model=SystemOneResponse)
    @app.post("/invocations", response_model=SystemOneResponse)
    async def systemone(http: Request) -> JSONResponse:
        try:
            # The core's request model, not v1's: v1's would drop `audio`, which the core
            # refuses, and require a `state`.
            request = DecisionRequest.model_validate_json(await http.body())
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        started = time.perf_counter()
        try:
            response = await anyio.to_thread.run_sync(engine.evaluate, request)
        except RequestRefused as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except EngineBusy as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        payload = response.model_dump()
        payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return JSONResponse(content=payload)

    return app
