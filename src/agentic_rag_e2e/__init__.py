def main() -> None:
    from .observability import configure_observability

    configure_observability()
    from .ingestion.data_processing import main as ingest

    ingest()
