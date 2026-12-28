"""Configure telemetry at startup, before importing ingestion loaders."""

from functools import cache

import logfire


@cache
def install_auto_tracing() -> None:
    """Install the import hook once per process, including spawned workers."""
    logfire.install_auto_tracing(
        modules=[
            f"agentic_rag_e2e.ingestion.loaders.{name}"
            for name in ("html", "office", "pdf", "text")
        ],
        min_duration=0,
        check_imported_modules="ignore",
    )


def configure_observability() -> None:
    """Read Logfire credentials from the environment and enable loader tracing."""
    install_auto_tracing()
    logfire.configure(service_name="rag-ingestion")
