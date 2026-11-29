import inspect
import os
import subprocess
import sys
import time
from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as distribution_version
from importlib.util import find_spec
from typing import Any, TextIO


_MINIMUM_PYTHON = (3, 11)


def _require_supported_python(
    version: tuple[int, int] | None = None,
) -> None:
    """Exit before setup when Python cannot run Cozter's supported runtime."""
    actual = version or sys.version_info[:2]
    if actual < _MINIMUM_PYTHON:
        print(
            "Cozter requires Python "
            f"{_MINIMUM_PYTHON[0]}.{_MINIMUM_PYTHON[1]} or newer; "
            f"found {actual[0]}.{actual[1]}.",
            file=sys.stderr,
        )
        raise SystemExit(1)


_require_supported_python()


_CLI_MODE_FLAGS = frozenset({"--cli"})
_HELP_FLAGS = frozenset({"-h", "--help"})
_USAGE = """Usage: python -m Cozter [OPTION]

Start Cozter's daemon chat surface by default.

Options:
  --cli       run the local terminal chat surface
  -h, --help   show this help and exit
"""


def _validate_launch_args(args: list[str]) -> None:
    """Print help or reject unsupported launcher arguments before startup.

    This runs only for an actual module/script launch, never on a normal
    import. In particular, help and typoed flags must not create config state,
    bootstrap a virtual environment, or accidentally start a daemon.
    """
    if any(arg in _HELP_FLAGS for arg in args):
        print(_USAGE, end="")
        raise SystemExit(0)
    unknown = [arg for arg in args if arg not in _CLI_MODE_FLAGS]
    if unknown:
        print(
            "error: unrecognized argument(s): " + " ".join(unknown),
            file=sys.stderr,
        )
        print("Run `python -m Cozter --help` for usage.", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    if not __package__:
        print("Start Cozter as a module: python -m Cozter", file=sys.stderr)
        raise SystemExit(2)
    _validate_launch_args(sys.argv[1:])
    if os.name == "nt":
        # Task Scheduler terminates the entry process, not subprocess.call's
        # module/venv descendants. Tie that entire chain to this first owner.
        import_module(f"{__package__}.launch_job").ensure_launch_job()


_PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXISTING_PYTHONPATH = os.environ.get("PYTHONPATH", "")
if _PACKAGE_PARENT not in _EXISTING_PYTHONPATH.split(os.pathsep):
    os.environ["PYTHONPATH"] = (
        f"{_PACKAGE_PARENT}{os.pathsep}{_EXISTING_PYTHONPATH}"
        if _EXISTING_PYTHONPATH else _PACKAGE_PARENT
    )


_VENV_REEXEC_ENV = "COZTER_VENV_REEXEC"
_WINDOWS_CHILD_RESTART_DELAY_SEC = 1
_REQUIRED_RUNTIME_MODULES = (
    "aiohttp",
    "slack_bolt",
    "telegram",
)


def _requirement_parser() -> Any:
    """Return a PEP 508 parser without requiring a project dependency.

    A fresh venv has pip (and therefore its vendored packaging parser), but
    use a public ``packaging`` install when present. Keeping this lazy means a
    stripped system Python still reaches the normal bootstrap error rather
    than failing while importing the launcher itself.
    """
    try:
        from packaging.requirements import Requirement as PublicRequirement
        return PublicRequirement
    except ImportError:
        try:
            from pip._vendor.packaging.requirements import (
                Requirement as VendoredRequirement,
            )
            return VendoredRequirement
        except ImportError as exc:
            raise RuntimeError(
                "no PEP 508 requirements parser is available",
            ) from exc


def _iter_runtime_requirements(path: str):
    """Yield active PEP 508 requirements from the checked-in requirements file."""
    parser = _requirement_parser()
    with open(path, encoding="utf-8") as req_file:
        for raw_line in req_file:
            line = raw_line.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            requirement = parser(line)
            if requirement.marker is None or requirement.marker.evaluate():
                yield requirement


def _runtime_dependency_issues(req_file: str) -> list[str]:
    """Return missing imports or installed versions outside requirements.txt.

    This is local metadata work only, so normal startup does not contact a
    package index. It closes the manual-update gap where a pre-existing venv
    still imports an older dependency after requirements tightened its safe
    version range.
    """
    issues: list[str] = [
        f"missing module {module}"
        for module in _REQUIRED_RUNTIME_MODULES
        if find_spec(module) is None
    ]

    try:
        requirements = tuple(_iter_runtime_requirements(req_file))
    except (OSError, RuntimeError, ValueError) as exc:
        issues.append(f"could not parse requirements.txt ({exc})")
        return issues

    for requirement in requirements:
        try:
            installed = distribution_version(requirement.name)
        except PackageNotFoundError:
            issues.append(f"{requirement.name} is not installed")
            continue
        if requirement.specifier and installed not in requirement.specifier:
            issues.append(
                f"{requirement.name} {installed} does not satisfy "
                f"{requirement.specifier}"
            )
    return list(dict.fromkeys(issues))


def _running_in_venv() -> bool:
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def _venv_python() -> str:
    venv_dir = os.path.join(os.path.dirname(__file__), ".venv")
    bin_dir = "Scripts" if os.name == "nt" else "bin"
    exe = "python.exe" if os.name == "nt" else "python"
    return os.path.join(venv_dir, bin_dir, exe)


def _ensure_venv_and_reexec() -> None:
    """Run daemon mode through a project-local venv on managed Python."""
    if _running_in_venv():
        return

    python = _venv_python()
    # Shell tools keep the reexec marker: only spot a bad
    # interpreter, never skip venv repair or loop on links.
    if (
        os.environ.get(_VENV_REEXEC_ENV) == "1"
        and os.path.normcase(os.path.abspath(sys.executable))
        == os.path.normcase(os.path.abspath(python))
    ):
        raise RuntimeError(
            "Cozter's project interpreter did not enter its virtual "
            "environment; recreate the project .venv before starting Cozter."
        )
    if not os.path.exists(python):
        venv_dir = os.path.dirname(os.path.dirname(python))
        subprocess.check_call(
            [sys.executable, "-m", "venv", venv_dir], stdin=subprocess.DEVNULL,
        )

    env = {**os.environ, _VENV_REEXEC_ENV: "1"}
    args = [python, "-m", "Cozter", *sys.argv[1:]]
    if os.name == "nt":
        # 3.13 Windows execve can crash: keep one supervisor.
        from . import updater as _windows_updater  # pylint: disable=redefined-outer-name

        env[_windows_updater.WINDOWS_SUPERVISOR_ENV] = "1"
        while True:
            returncode = subprocess.call(args, env=env, cwd=_PACKAGE_PARENT)
            if returncode != _windows_updater.WINDOWS_SUPERVISOR_RESTART_EXIT_CODE:
                os._exit(returncode)
            time.sleep(_WINDOWS_CHILD_RESTART_DELAY_SEC)
    os.execve(python, args, env)


_ensure_venv_and_reexec()


def _install_deps() -> None:
    """Repair missing or version-incompatible declared runtime dependencies.

    ``pip install -r`` is deliberately not run on every daemon start: pip may
    contact an index even when every dependency is already installed, which
    blocks Socket Mode startup. Normal code updates still install their
    declared requirements through :func:`updater.install_requirements` before
    the restart.
    """
    req_file = os.path.join(os.path.dirname(__file__), "requirements.txt")
    if not os.path.exists(req_file):
        return

    issues = _runtime_dependency_issues(req_file)
    if not issues:
        return

    print(
        "Cozter: installing required runtime dependencies: "
        + "; ".join(issues),
        file=sys.stderr,
    )
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "-r", req_file],
        stdin=subprocess.DEVNULL,
    )


_install_deps()

import asyncio  # noqa: E402
import logging  # noqa: E402
import signal  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime  # noqa: E402
from logging.handlers import RotatingFileHandler  # noqa: E402

from . import config as cfg  # noqa: E402
from . import updater  # noqa: E402
from .backends_bot import BotPlatform, create_platforms  # noqa: E402
from .backends_bot.base import PlatformNotReadyError  # noqa: E402
from .agent_tools.owned_worker import run_owned_worker  # noqa: E402
from .utils import await_cancelled  # noqa: E402

MODULE_ROOT = os.path.dirname(__file__)
LOG_DIR = os.path.join(MODULE_ROOT, ".log")

_CRASH_RESTART_DELAY_SEC = 5
# Cap crash logs so a loop cannot fill the disk.
_MAX_CRASH_FILES = 50
_UPDATE_IDLE_POLL_SEC = 1
_UPDATE_IDLE_LOG_SEC = 30
_PLATFORM_START_RETRY_BASE_SEC = 1
_PLATFORM_START_RETRY_MAX_SEC = 30


def setup_logging() -> None:
    os.makedirs(LOG_DIR, exist_ok=True)

    log_file = os.path.join(LOG_DIR, "cozter.log")
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    file_handler = RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8",
    )
    file_handler.setLevel(logging.WARNING)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(console_handler)

    # Stage timings contain metadata only. Keep provider bodies, prompts and
    # tool arguments out of this separately rotated diagnostic file.
    performance = logging.getLogger("Cozter.performance")
    for old_handler in performance.handlers[:]:
        performance.removeHandler(old_handler)
        old_handler.close()
    timing_handler = RotatingFileHandler(
        os.path.join(LOG_DIR, "performance.log"),
        maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8",
    )
    timing_handler.setLevel(logging.INFO)
    timing_handler.setFormatter(formatter)
    performance.setLevel(logging.INFO)
    performance.propagate = False
    performance.addHandler(timing_handler)
    performance.info("stage=runtime outcome=started")


def _prune_old_crash_files() -> None:
    """Delete oldest crash_*.log files beyond _MAX_CRASH_FILES (best-effort)."""
    try:
        crash_files = sorted(
            name for name in os.listdir(LOG_DIR)
            if name.startswith("crash_") and name.endswith(".log")
        )
    except OSError:
        return
    for name in crash_files[: max(0, len(crash_files) - _MAX_CRASH_FILES)]:
        try:
            os.remove(os.path.join(LOG_DIR, name))
        except OSError:
            continue


def log_crash(exc: BaseException) -> str:
    """Write a timestamped crash report to .log/ and return the file path.

    Prunes older crash reports to the _MAX_CRASH_FILES retention cap so a
    crash loop cannot accumulate unbounded files before the fix lands.
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    now = datetime.now()
    crash_file = os.path.join(
        LOG_DIR, f"crash_{now.strftime('%Y%m%d_%H%M%S')}.log"
    )
    traceback_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    with open(crash_file, "w", encoding="utf-8") as file_handle:
        file_handle.write(f"Crash at {now.isoformat()}\n")
        file_handle.write(f"Exception: {type(exc).__name__}: {exc}\n\n")
        file_handle.writelines(traceback_lines)
    _prune_old_crash_files()
    return crash_file


logger = logging.getLogger(__name__)


_dump_file: TextIO | None = None


def _get_dump_file() -> TextIO:
    """Open (once) and return the diagnostics dump file handle.

    Writes diagnostics into ``.log/diagnostics.log`` so a SIGUSR1 dump
    or a faulthandler crash capture lands somewhere greppable alongside
    the main log, rather than only to the original stderr of the
    daemon (which systemd may rotate away).
    """
    global _dump_file
    if _dump_file is None:
        os.makedirs(LOG_DIR, exist_ok=True)
        # Kept open for the process lifetime.
        _dump_file = open(
            os.path.join(LOG_DIR, "diagnostics.log"), "a", encoding="utf-8",
        )
    return _dump_file


def dump_runtime_diagnostics(
    bots: list[BotPlatform] | None = None, *, reason: str = "",
) -> None:
    """Dump asyncio tasks, active threads, and turn state to the log.

    Triggered on-demand by SIGUSR1, and reusable from the stuck-wait
    critical path. Uses ``Task.print_stack`` (stable across Python
    versions, unlike ``asyncio.dump_traceback``) and renders into the
    diagnostics file plus the logger so it shows up regardless of how
    the daemon was launched.

    *bots* is optional so this can be called before platforms exist or
    from contexts that only want the task/thread dump.
    """
    label = f" ({reason})" if reason else ""
    dump_file = _get_dump_file()
    dump_file.write(f"\n===== diagnostics dump{label} @ {datetime.now().isoformat()} =====\n")
    dump_file.flush()

    try:
        tasks = [task for task in asyncio.all_tasks() if not task.done()]
        dump_file.write(
            f"-- asyncio tasks ({len(tasks)} pending) --\n"
        )
        for task in tasks:
            try:
                task.print_stack(file=dump_file)
            except Exception as exc:  # pragma: no cover - defensive
                dump_file.write(f"  (failed to print task {task}: {exc})\n")
    except Exception as exc:  # pragma: no cover - defensive
        dump_file.write(f"  (failed to enumerate tasks: {exc})\n")
    dump_file.flush()

    threads = threading.enumerate()
    frames = sys._current_frames()
    dump_file.write(f"-- active threads ({len(threads)}) --\n")
    for thread in threads:
        dump_file.write(
            f"\n--- thread {thread.name} "
            f"(ident={thread.ident}, daemon={thread.daemon}) ---\n"
        )
        if thread.ident is None:
            dump_file.write("  (thread has no ident)\n")
            continue
        frame = frames.get(thread.ident)
        if frame is None:
            dump_file.write("  (no Python frame available)\n")
            continue
        dump_file.writelines(traceback.format_stack(frame))
    dump_file.flush()

    if bots:
        dump_file.write("-- bot turn state --\n")
        for bot in bots:
            try:
                has_active_turns = bot.has_active_turns()
                turn_diagnostics = bot.stuck_turn_diagnostics() if has_active_turns else "<idle>"
            except Exception as exc:  # pragma: no cover - defensive
                has_active_turns, turn_diagnostics = None, f"<error: {exc}>"
            dump_file.write(
                f"  {_bot_label(bot)}: has_active_turns={has_active_turns} {turn_diagnostics}\n"
            )
        dump_file.flush()

    logger.info("Runtime diagnostics dumped to diagnostics.log%s", label)


def _enable_faulthandler() -> None:
    """Enable faulthandler so faults dump all threads to the log.

    Catches segfaults (SIGSEGV etc.) and, via dump_traceback_later, a
    wedged main thread that holds the GIL without making progress.
    Writes into the diagnostics file so output survives systemd log
    rotation. Kept best-effort: if faulthandler is unavailable or the
    file isn't writable yet, the daemon still runs.
    """
    try:
        import faulthandler
    except ImportError:  # pragma: no cover - stdlib on all supported Py
        return
    try:
        faulthandler.enable(file=_get_dump_file(), all_threads=True)
    except Exception:
        logger.exception("Failed to enable faulthandler")

    interval = cfg.get_dump_traceback_interval()
    if interval > 0:
        try:
            faulthandler.dump_traceback_later(
                interval, repeat=True, file=_get_dump_file(),
            )
        except Exception:
            logger.exception("Failed to enable periodic traceback dump")


def _bot_label(bot: BotPlatform) -> str:
    try:
        return bot.platform_id
    except Exception:
        return bot.__class__.__name__


async def _wait_for_update_idle(
    bots: list[BotPlatform], *, log_message: str,
) -> None:
    """Wait until no platform is actively producing an agent reply.

    Intake remains open while long-running turns finish. If the wait exceeds
    ``config.get_update_idle_timeout()``, emit diagnostics and continue
    waiting instead of restarting through active work.
    """
    last_log = 0.0
    last_diagnostic = loop_start = asyncio.get_running_loop().time()
    while True:
        active = [bot for bot in bots if bot.has_active_turns()]
        if not active:
            return
        now = asyncio.get_running_loop().time()
        if now - last_diagnostic >= cfg.get_update_idle_timeout():
            waited = int(now - loop_start)
            logger.warning(
                "Update deferred for at least %ds after ~%ds; "
                "queued work and schedules continue while active turn(s) finish. Diagnostics: %s",
                cfg.get_update_idle_timeout(), waited,
                {bot.platform_id: bot.stuck_turn_diagnostics() for bot in active},
            )
            dump_runtime_diagnostics(active, reason="update-idle-still-waiting")
            last_diagnostic = now
        if now - last_log >= _UPDATE_IDLE_LOG_SEC:
            logger.info(
                "%s: %s",
                log_message,
                ", ".join(_bot_label(bot) for bot in active),
            )
            last_log = now
        await asyncio.sleep(_UPDATE_IDLE_POLL_SEC)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _settle_update_tasks(
    coros: list[Any],
    error_message: str,
) -> None:
    """Await every update cleanup coroutine even under repeated cancellation."""
    if not coros:
        return
    tasks = [asyncio.create_task(coro) for coro in coros]
    pending = set(tasks)
    interrupted: asyncio.CancelledError | None = None
    while pending:
        try:
            _, pending = await asyncio.wait(pending)
        except asyncio.CancelledError as error:
            interrupted = error
    errors: list[BaseException] = []
    for task in tasks:
        try:
            task.result()
        except BaseException as error:
            errors.append(error)
    if interrupted is not None:
        errors.append(interrupted)
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup(error_message, errors)


async def _resume_update_intake(bots: list[BotPlatform]) -> None:
    """Own every gate release, even during repeated update cancellation."""
    await _settle_update_tasks(
        [bot.cancel_update_restart() for bot in bots],
        "Failed to resume platforms after deferred update",
    )


async def _release_update_handoffs(bots: list[BotPlatform]) -> None:
    """Clear handoff requests for platforms whose restart gate did not close."""
    coros = []
    for bot in bots:
        cancel_handoff = getattr(bot, "cancel_update_handoff", None)
        if callable(cancel_handoff):
            coros.append(_maybe_await(cancel_handoff()))
    await _settle_update_tasks(
        coros,
        "Failed to clear update handoff requests after deferred update",
    )


async def _restart_after_update(
    bots: list[BotPlatform], restart_code: int,
    *, startup_tasks: list[asyncio.Task[None]] | None = None,
) -> None:
    """Wait with intake open, then freeze only a confirmed idle handoff."""
    prepared: list[BotPlatform] = []
    handoff_bots: list[BotPlatform] = []
    checkout_changed = False

    def pull_update() -> bool:
        nonlocal checkout_changed
        # run_owned_worker settles this physical operation even when its
        # awaiter is cancelled. Preserve the outcome for shutdown policy.
        checkout_changed = updater.fetch_and_pull()
        return checkout_changed

    async def release_intake() -> None:
        nonlocal prepared, handoff_bots
        releasing, prepared = prepared, []
        await _resume_update_intake(releasing)
        remaining = [bot for bot in handoff_bots if bot not in releasing]
        handoff_bots = []
        await _release_update_handoffs(remaining)

    try:
        while True:
            for bot in bots:
                if bot not in handoff_bots:
                    handoff_bots.append(bot)
                request_handoff = getattr(bot, "request_update_handoff", None)
                if callable(request_handoff):
                    await _maybe_await(request_handoff())
            await _wait_for_update_idle(
                bots,
                log_message="Update deferred; work continues until an idle restart handoff",
            )
            for bot in bots:
                # begin may close its gate before an await fails/cancels.
                prepared.append(bot)
                await bot.begin_update_restart()
            if not any(bot.has_active_turns() for bot in bots):
                break
            # A turn started between the idle observation and gate closure.
            # Let it and every other room make progress before waiting again.
            await release_intake()
        changed = await run_owned_worker(pull_update)
        if not changed:
            logger.info("Update no longer requires a restart; resuming intake")
            await release_intake()
            return
        try:
            await run_owned_worker(updater.install_requirements)
        except Exception:
            # HEAD already changed. Resume through startup's dependency repair
            # rather than running old modules against a different checkout.
            logger.exception("Updated requirements could not be installed; restarting for startup dependency repair")
    except BaseException as error:
        if checkout_changed:
            # Cancellation now belongs to parent shutdown, which owns all
            # platform stops. Never reopen old workers against changed source.
            raise
        try:
            await release_intake()
        except BaseException as cleanup_error:
            if isinstance(error, asyncio.CancelledError) and isinstance(cleanup_error, asyncio.CancelledError):
                raise error
            raise BaseExceptionGroup(
                "Update handoff failed and gate release failed", [error, cleanup_error],
            ) from None
        raise

    logger.info("Active turns finished; restarting for update...")
    if startup_tasks is not None:
        await _cancel_platform_starts(startup_tasks)
    for bot in bots:
        try:
            await bot.notify_users("Cozter is restarting for an update...")
        except Exception:
            logger.exception("Failed to send update restart notification")
    await _stop_platforms(bots)
    updater.restart_script(restart_code)


async def update_loop(
    bots: list[BotPlatform], interval: int, restart_code: int = 0,
    *, startup_tasks: list[asyncio.Task[None]] | None = None,
) -> None:
    """Periodically fetch and restart only when an update is available.

    restart_code is the exit code used when an update is found. The
    daemon uses 0 for POSIX re-execution or the Windows supervisor;
    CLI mode uses ``CLI_RESTART_EXIT_CODE`` for its outer respawn loop.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            update_available = await asyncio.to_thread(updater.check_for_update)
            if update_available:
                logger.info(
                    "New version detected; restart pending after active turns",
                )
                await _restart_after_update(
                    bots, restart_code, startup_tasks=startup_tasks,
                )
        except Exception:
            logger.exception("Update check failed")


def _cli_mode_requested() -> bool:
    """Return True if the user passed --cli on the command line."""
    return any(arg in _CLI_MODE_FLAGS for arg in sys.argv[1:])


# Two-phase CLI lifecycle: launcher vs bot child.
_CLI_CHILD_ENV = "COZTER_CLI_CHILD"


def _cli_child_mode() -> bool:
    return os.environ.get(_CLI_CHILD_ENV) == "1"


def _cli_respawner_loop() -> int:
    """Spawn the bot subprocess in a loop; relaunch on exit-99.

    Runs in the user's current terminal. Inherits stdin/stdout/stderr
    so the bot has direct access to the terminal. Returns the bot's
    final non-restart exit code.
    """
    bot_env = {**os.environ, _CLI_CHILD_ENV: "1"}
    cmd = [sys.executable, "-m", "Cozter", *sys.argv[1:]]
    while True:
        returncode = subprocess.call(cmd, env=bot_env)
        if returncode != updater.CLI_RESTART_EXIT_CODE:
            return returncode


async def main_cli() -> None:
    """Run the local stdin/stdout chat surface in the current terminal.

    Always attaches the update_loop and exits with
    ``CLI_RESTART_EXIT_CODE`` when new code is pulled so the outer
    respawner relaunches the bot in place.
    """
    from .backends_bot.cli import CliBot

    cli_interval = cfg.DEFAULT_UPDATE_CHECK_INTERVAL

    updater.init_startup_commit()
    logger.info(
        "Cozter CLI mode (version %s, %s)",
        updater.get_current_version(),
        updater.get_last_commit_date(),
    )

    bot = CliBot()
    update_task: asyncio.Task[None] | None = None
    try:
        await bot.start()
        update_task = asyncio.create_task(update_loop(
            [bot], cli_interval,
            restart_code=updater.CLI_RESTART_EXIT_CODE,
        ))
        await bot.wait_until_exit()
    finally:
        if update_task is not None:
            update_task.cancel()
            await await_cancelled(update_task)
        await bot.stop()


async def _start_platform(
    bot: BotPlatform, stop_event: asyncio.Event,
) -> bool:
    """Retry a safely cleaned platform attempt while retaining task ownership.

    Adapters raise PlatformNotReadyError only after successful cleanup.
    Configuration, durable-state, and cleanup failures escape immediately.
    Both the attempt and stop waiter are joined before this helper returns.
    """
    delay = _PLATFORM_START_RETRY_BASE_SEC
    stop_task = asyncio.create_task(stop_event.wait())
    start_task: asyncio.Task[None] | None = None
    try:
        while not stop_event.is_set():
            start_task = asyncio.create_task(bot.start())
            await asyncio.wait(
                {start_task, stop_task}, return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_event.is_set():
                return False
            try:
                await start_task
            except PlatformNotReadyError as exc:
                logger.warning(
                    "%s is not ready: %s; retrying startup in %ds",
                    _bot_label(bot), exc, delay,
                )
                try:
                    await asyncio.wait_for(asyncio.shield(stop_task), delay)
                except TimeoutError:
                    delay = min(delay * 2, _PLATFORM_START_RETRY_MAX_SEC)
                else:
                    return False
            else:
                return True
        return False
    finally:
        owned_tasks: list[asyncio.Task[Any]] = [stop_task]
        if start_task is not None:
            owned_tasks.append(start_task)
        await _cancel_platform_starts(owned_tasks)


async def _cancel_platform_starts(tasks: list[asyncio.Task[Any]]) -> None:
    """Join startup attempts before a caller closes their platform resources."""
    for task in tasks:
        if not task.done():
            task.cancel()
    interrupted: asyncio.CancelledError | None = None
    pending = {task for task in tasks if not task.done()}
    while pending:
        try:
            # wait() retains child cleanup ownership if the caller receives
            # another cancellation while an adapter is releasing resources.
            _, pending = await asyncio.wait(pending)
        except asyncio.CancelledError as error:
            interrupted = error
    for task in tasks:
        if not task.cancelled():
            task.exception()
    if interrupted is not None:
        raise interrupted


async def _stop_platforms(bots: list[BotPlatform]) -> None:
    """Finish every platform's shutdown before replaying cancellation."""
    tasks = [asyncio.create_task(bot.stop()) for bot in reversed(bots)]
    pending = set(tasks)
    interruptions: list[BaseException] = []
    while pending:
        try:
            # Parent cancellation must not cancel a platform which is already
            # releasing its owned consumers, durable state, and transport.
            _, pending = await asyncio.wait(pending)
        except asyncio.CancelledError as error:
            interruptions.append(error)
    for task in tasks:
        try:
            task.result()
        except Exception:
            logger.exception("Failed to stop bot during shutdown")
        except BaseException as error:
            interruptions.append(error)
    if len(interruptions) == 1:
        raise interruptions[0]
    if interruptions:
        raise BaseExceptionGroup("Platform shutdown interrupted", interruptions)


async def main() -> None:
    if _cli_mode_requested():
        if _cli_child_mode():
            await main_cli()
            return
        sys.exit(_cli_respawner_loop())

    config = cfg.load_config()
    interval = config["update_check_interval"]

    updater.init_startup_commit()
    version = updater.get_current_version()
    commit_date = updater.get_last_commit_date()

    bots = create_platforms(config)

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _signal_handler():
        stop_event.set()

    def _threadsafe_signal_handler(*_args: object) -> None:
        try:
            loop.call_soon_threadsafe(stop_event.set)
        except RuntimeError:
            pass

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            signal.signal(sig, _threadsafe_signal_handler)

    if hasattr(signal, "SIGUSR1"):
        try:
            loop.add_signal_handler(
                signal.SIGUSR1,
                lambda: dump_runtime_diagnostics(bots, reason="SIGUSR1"),
            )
        except (NotImplementedError, ValueError):
            pass

    ready: list[BotPlatform] = []
    startup_tasks: list[asyncio.Task[None]] = []
    stop_task: asyncio.Task[bool] | None = None
    update_task: asyncio.Task[None] | None = None

    async def start_platform(bot: BotPlatform) -> None:
        if not await _start_platform(bot, stop_event):
            return
        ready.append(bot)
        try:
            await bot.send_startup_messages(version, commit_date)
        except Exception:
            logger.exception("Failed to send startup message via bot")

    try:
        for bot in bots:
            startup_tasks.append(asyncio.create_task(
                start_platform(bot), name=f"{_bot_label(bot)}:startup",
            ))

        logger.info(
            "Version: %s | Updated: %s | Bots: %d",
            version, commit_date, len(bots),
        )
        update_task = asyncio.create_task(update_loop(
            bots, interval, startup_tasks=startup_tasks,
        ))
        stop_task = asyncio.create_task(stop_event.wait())
        pending = set(startup_tasks)
        while pending:
            completed, _ = await asyncio.wait(
                {*pending, stop_task}, return_when=asyncio.FIRST_COMPLETED,
            )
            for task in tuple(pending):
                if task not in completed:
                    continue
                pending.remove(task)
                # The updater joins in-flight starts before closing bots for
                # a confirmed restart. Real startup failures still propagate.
                if not task.cancelled():
                    task.result()
            if stop_event.is_set():
                break
        if not stop_event.is_set():
            await stop_task

        logger.info("Shutting down...")
        await _cancel_platform_starts(startup_tasks)
        for bot in ready:
            try:
                await bot.notify_users("Cozter is shutting down.")
            except Exception:
                logger.exception("Failed to send shutdown message via bot")
    finally:
        try:
            if update_task is not None:
                update_task.cancel()
                await await_cancelled(update_task)
        finally:
            try:
                await _cancel_platform_starts(startup_tasks)
            finally:
                try:
                    if stop_task is not None:
                        stop_task.cancel()
                        await _cancel_platform_starts([stop_task])
                finally:
                    await _stop_platforms(bots)


def run() -> None:
    setup_logging()
    # Dump C backtraces first on hard stalls.
    _enable_faulthandler()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        crash_path = log_crash(exc)
        if _cli_mode_requested():
            # CLI mode is interactive; don't auto-restart.
            logger.critical(
                "Cozter crashed - crash log written to %s", crash_path,
            )
            raise SystemExit(1) from exc
        logger.critical(
            "Unhandled exception - crash log written to %s."
            " Restarting in %ds...",
            crash_path, _CRASH_RESTART_DELAY_SEC,
        )
        time.sleep(_CRASH_RESTART_DELAY_SEC)
        updater.restart_script()


if __name__ == "__main__":
    run()
