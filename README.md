# Document ingestion

See [How chunking works](src/agentic_rag_e2e/ingestion/chunking/README.md) for a
worked example covering grouping, overlap, table parts, citations, and limitations.

```powershell
uv run agentic-rag-e2e .\DATA\true_data --output-dir .\chunks --max-workers 2
```

The CLI processes supported files directly inside the input directory. Use
`--output-dir` to persist one `<filename>.chunks.json` file per document.
Without it, the CLI counts splits without building chunk IDs or metadata.
CLI workers return
counts instead of sending document contents to the parent process. The Python
`process_directory` API returns chunks in filename order by default. Pass
`collect_chunks=False` to save or validate files without collecting the results.
If a file fails, its worker logs the traceback and continues with the next file.
The batch summary counts failures without repeating their errors.

Chunk offsets refer to normalized page text, in characters. With a custom
`length_function`, chunk size, overlap and the small-chunk threshold use that
function's units, not character offsets. Office elements
are grouped by page number, HTML entities are decoded once, and source files
use code boundaries rather than Markdown headings. Source code preserves
indentation, blank lines and Unicode literals, normalizing only line endings.
The `ingestion.chunking` package exports `Chunk` and `RAGChunkingPipeline`.

Run tests with `uv run --group dev pytest`. For a runtime-only environment,
use `uv sync --no-dev`.