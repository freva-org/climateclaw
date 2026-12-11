import asyncio
import os
from contextvars import ContextVar

from fastmcp import FastMCP

from climateclaw.core.logging_setup import configure_logging
from climateclaw.tools.active_requests import (
    ActiveRequest,
    RequestCancelled,
    current_ids,
    tracked_request,
)
from climateclaw.tools.header_gate import RequestIdMiddleware, make_header_gate
from climateclaw.tools.models import CodeInterpreterResult

from .code_execution import (
    EXEC_TIMEOUT,
    cancel_code_request,
    cleanup_mcp_session,
    execute_code,
)
from .helpers import sanitize_code, should_restart_after
from .kernels import KERNEL_REGISTRY, get_sid_lock, shutdown_kernel
from .safety_check import check_code_safety

logger = configure_logging(__name__)

mcp = FastMCP("code-interpreter-server")
mcp.add_middleware(RequestIdMiddleware())

# ── Config ───────────────────────────────────────────────────────────────────
REQUEST_TIMEOUT = int(os.getenv("CLIMATECLAW_MCP_REQUEST_TIMEOUT_SEC", "600"))

logger.info(
    "MCP Code-Server timeouts configured",
    extra={
        "request_timeout": REQUEST_TIMEOUT,
        "exec_timeout": EXEC_TIMEOUT,
    },
)

IOPUB_DRAIN_AFTER_REPLY: float = 0.25
IOPUB_POLL = 0.1
SHELL_POLL = 0.1

# Recovery tuning
MAX_RECOVERY_RETRIES = 1  # extra fresh-client attempt (no restart)

HOST = os.getenv("CLIMATECLAW_MCP_HOST", "0.0.0.0")
PORT = int(os.getenv("CLIMATECLAW_MCP_PORT", "8051"))
PATH = os.getenv("CLIMATECLAW_MCP_PATH", "/mcp")  # standard path

# ── App ───────────────────────────────────────────────────────────────────
# Per-request header context
CODE_INTERPRETER_CWD_HDR = "working-dir"
cwd_ctx: ContextVar[str | None] = ContextVar("cwd_ctx", default=None)

# Configure Streamable HTTP transport
logger.info("Starting code-interpreter MCP server on %s:%s%s", HOST, PORT, PATH)


# Start the MCP server using Streamable HTTP transport
app = make_header_gate(
    mcp.http_app(),
    ctx_list=[cwd_ctx],
    header_name_list=[CODE_INTERPRETER_CWD_HDR],
    logger=logger,
    mcp_path=PATH,
    on_session_close=cleanup_mcp_session,
    on_cancel_request=cancel_code_request,
)


def get_cwd():
    cwd = cwd_ctx.get()
    if not cwd:
        logger.warning(
            f"Missing required header '{CODE_INTERPRETER_CWD_HDR}'! "
            "Not setting CWD for code server, this MAY result in errors "
            "when the code interpreter saves data."
        )
        return
    else:
        return cwd


def _run_code_request(
    sid: str, code: str, working_dir: str, req: ActiveRequest
) -> CodeInterpreterResult:
    lock = get_sid_lock(sid)
    with lock:
        if req.cancelled_thread.is_set():
            raise RequestCancelled("Execution cancelled by client")

        sanitized_code = sanitize_code(code)
        out = execute_code(
            session_id=sid,
            code=sanitized_code,
            working_dir=working_dir,
            cancel_event=req.cancelled_thread,
            active_request=req,
        )

        if should_restart_after(sanitized_code):
            logger.warning("exit()/quit() detected; discarding kernel for sid=%s", sid)
            km = KERNEL_REGISTRY.get(sid)
            if km is not None:
                shutdown_kernel(km)
            KERNEL_REGISTRY.pop(sid, None)

        return out


@mcp.tool()
async def code_interpreter(code: str) -> CodeInterpreterResult:
    """
    Run a complete Python script in an IPython kernel and return its outputs
    (stdout, stderr, result_rep, display_data, error).

    Use this tool for all Python execution: data loading, freva-client
    queries, analysis, plotting, and saving files.

    Environment:
    - Variables persist between calls in the same conversation, but can be lost
      (kernel restart, timeout, exit()). Import every library a script uses
      inside that script.
    - Files are read and written relative to the working directory.
    - Installed libraries: freva-client (import freva_client), numpy,
      matplotlib, pandas, xarray, xesmf, scipy, netCDF4, cartopy, geopy,
      scikit-learn (import sklearn), joblib, geopandas, healpy, easygems,
      astropy, imageio, pypdf, fpdf2 (import fpdf), s3fs.

    Code is checked before it runs and rejected if it contains any of the
    following, even in comments or strings:
    - `import os` or `import sys`. Use `pathlib` for files and directories.
    - `subprocess`, `socket`, `shutil`, `ctypes`, or `pickle`
    - `exec(`, `eval(`, `compile(` (including `re.compile(`; pass the pattern
      to `re.search` etc. directly), `__import__(`, or
      `importlib.import_module(`. Methods such as `df.eval(` are allowed.
    - `get_ipython`, or lines starting with `!` or `%` (shell commands and
      Jupyter magics)
    """
    working_dir = get_cwd() or os.getcwd()
    os.makedirs(working_dir, exist_ok=True)

    session_id, request_id = current_ids()

    logger.debug(
        f"Session id:{session_id}\nRequest id:{request_id}\nKernel execution timeout:{EXEC_TIMEOUT}"
    )
    stripped_code = code.replace("\n", "; ")
    logger.debug(f"Input code: {stripped_code}")

    violation = check_code_safety(code)

    if violation:
        msg = (
            f"Code execution blocked by safety rule '{violation.rule_id}': "
            f"{violation.description} (matched: {violation.match!r})"
        )
        logger.warning(msg)
        return CodeInterpreterResult(error=msg)

    logger.info("Code block is safe to execute..")

    try:
        async with tracked_request(session_id, request_id) as req:
            req.raise_if_cancelled()
            return await asyncio.to_thread(
                _run_code_request, session_id, code, working_dir, req
            )
    # NOTE: a future refactor to make the whole pipeline async would be good (including the kernel management).
    # But this is a good start and allows the use of existing sync code execution logic with minimal changes.

    except RequestCancelled:
        logger.info(
            f"code_interpreter: execution cancelled for sid={session_id} request_id={request_id}"
        )
        return CodeInterpreterResult(error="Execution cancelled by client")

    except InterruptedError as e:
        logger.info(
            f"code_interpreter: execution interrupted unexpectedly for sid={session_id} request_id={request_id}"
        )
        return CodeInterpreterResult(error=f"Execution interrupted unexpectedly {e}")

    except TimeoutError as e:
        msg = f"Execution failed: {e}"
        logger.exception(f"code_interpreter: execution timeout {msg}")
        return CodeInterpreterResult(error=msg)

    except Exception as e:
        msg = f"Execution failed: {type(e).__name__}: {e}"
        logger.exception(f"code_interpreter: execution error {e}")
        return CodeInterpreterResult(error=msg)
