# How chunking works

The chunker keeps related text together **before** it tries to split anything.
It uses headings, paragraph breaks, lists, code fences, and table rows to find
boundaries. It does not use embeddings to decide whether two passages are related.

This guide follows one sales report from extracted text to four chunks. The
examples use a deliberately small size limit so you can see each decision.

```mermaid
flowchart TD
    A[Extracted document] --> B[Take one page at a time]
    B --> C[Normalize text]
    C --> D[Identify blocks and section paths]
    D --> E[Group compatible neighbors]
    E --> F{Does the group fit?}
    F -->|Yes| G[Keep it intact]
    F -->|No| H{What kind of content?}
    H -->|Prose or list| I[Split at text boundaries]
    H -->|Code| J[Prefer class and function boundaries]
    H -->|Table| K[Split by row and repeat the header]
    G --> L{Count only?}
    I --> L
    J --> L
    K --> L
    L -->|Yes| M[Count pieces]
    L -->|No| N[Attach IDs, positions, and metadata]
    N --> O[Return chunks or save JSON]
```

## 1. Start with extracted text

The [loaders](../loaders/) read files. The [chunker](chonk.py) receives text,
not PDF bytes or raw HTML. A document can contain several pages, but the
chunker processes each page independently. Blank pages produce no chunks.

Here is the complete input for `sales.md`, treated as a single page:

```markdown
# Sales
Orders rose.

Returns fell.

| Name | Sales |
|---|---|
| Ada | 80 |
| Ben | 95 |
| Cy | 70 |
```

| Setting | Default | Example | What it controls |
|---|---:|---:|---|
| `chunk_size` | 1,000 | 44 | Target size of a chunk |
| `chunk_overlap` | 200 | 6 | Target amount of shared text when splitting an oversized text or code group |
| `min_chunk_size` | 100 | 20 | Threshold below which a chunk is flagged as small |

The default unit is a **character**. A custom `length_function` can measure
words or tokens instead. Source positions always use characters. The size must
be positive, overlap must be nonnegative and smaller than the size, and the
minimum must be nonnegative.

**Limitation:** A page break resets section context. Paragraphs and tables
are not stitched across pages, and overlap never crosses a page boundary.

## 2. Normalize the page

The goal is to remove extraction noise without erasing useful structure.
For example, a PDF might yield:

```text
The   quar-
ter closed.


• Orders rose.
```

After prose normalization:

```text
The quarter closed.

- Orders rose.
```

| Input | Treatment |
|---|---|
| PDF, Office, plain text | Normalize Unicode, remove unwanted control characters, join likely line-wrapped words, standardize bullets and quotes, and collapse excess whitespace. |
| HTML | BeautifulSoup decodes entities during extraction. The chunker applies prose cleanup without decoding a second time. |
| Markdown | Retain most indentation and skip quote conversion and dehyphenation. Unicode, bullet, and blank-line cleanup still apply. |
| Source code | Normalize line endings only. Preserve indentation, Unicode literals, and blank lines. |

The sales report already has clean Markdown, so its text stays the same.
All positions below refer to this **normalized page**, not the original
file's bytes or a PDF's visual coordinates.

**Limitations:** A line break after a genuine hyphen can look like a wrapped
word. Bullet cleanup can flatten nested Markdown lists. Fenced code inside a
Markdown document receives Markdown cleanup before the fence is recognized.

## 3. Identify blocks and their section

A block is a structural unit, not yet a retrieval result. The parser walks
the page in order and keeps track of the current heading path.

| Block | Type | Text | Character range |
|---|---|---|---|
| 1 | Heading | `# Sales` | `[0, 7)` |
| 2 | Paragraph | `Orders rose.` | `[8, 20)` |
| 3 | Paragraph | `Returns fell.` | `[22, 35)` |
| 4 | Table | Header, separator, and three rows | `[37, 101)` |

`[8, 20)` means start at character 8 and stop **before** character 20.
The gaps between blocks are newlines. All four blocks inherit the section
path `["Sales"]`.

For a longer report, `# Sales` followed by `## Europe` gives the following
paragraphs the path `["Sales", "Europe"]`. A later `## Asia` replaces
`Europe` rather than nesting underneath it.

Consecutive list items form one block. A fenced code region forms one code
block. A standalone source file starts as a single code block, so a Python
comment such as `# Sales` is not mistaken for a heading.

**Limitation:** Classification uses text patterns, not a full Markdown or
layout parser. For example, `1. Install Python` can be read as a heading
instead of a numbered list item. Uppercase and numbered headings reset the
section path rather than building a hierarchy.

## 4. Combine compatible neighbors

Starting with the first block, the chunker adds the next block only if it is
compatible **and** the combined span fits. It counts the original whitespace
between the blocks rather than inserting new separators.

| Current block | May be followed in the same group by |
|---|---|
| Heading | A paragraph, list, table, or code block |
| Paragraph | Another paragraph in the same section |
| List | Another list in the same section |
| Table or code | Nothing further |

For the sales report:

1. The heading plus the first paragraph occupies 20 characters. It fits.
2. Adding the second paragraph brings the group to 35 characters. It still fits.
3. A paragraph cannot absorb a table. The table starts a separate group.

```text
Group A   [0, 35)     35 characters   Heading + two paragraphs
Group B   [37, 101)   64 characters   Table
```

Group A is ready to return. Group B exceeds the 44-character target.

**Limitation:** Grouping is greedy. It does not rearrange earlier groups to
avoid a short chunk. A heading can stand alone if its following block is too
large. `min_chunk_size` does not force a merge or discard content.

## 5. Split only the groups that are too large

### Prose and lists

The recursive splitter tries paragraph breaks, then line breaks, sentence
punctuation, semicolons, commas, spaces, and finally individual characters.
It prefers a natural boundary over filling every chunk exactly.

For a separate example using the same 44-character target and 6-character
overlap, a single long paragraph becomes:

```text
Input:   One two three four five six seven eight nine ten eleven twelve.
Chunk 1: One two three four five six seven eight nine
Chunk 2:                                         nine ten eleven twelve.
```

The ranges are `[0, 44)` and `[40, 63)`. The shared word `nine` contributes
**4 characters** of actual overlap, not 6. The chunker records the measured
overlap, not the requested value.

**Limitation:** Overlap applies within an oversized group, not between
independent groups. Two adjacent chunks can legitimately have zero overlap.

### Source code

For a large source file, the splitter prefers boundaries before `class`,
`def`, and indented `def` declarations. It then falls back to blank lines,
newlines, semicolons, spaces, and individual characters.

```python
class Report:
    def load(self):
        ...

    def summarize(self):
        ...
```

If the class is too long, the split can fall before `summarize` rather than
inside `load`. A method that is itself too long can still be split.

**Limitation:** These separators are Python-oriented, even though the
repository also supports JavaScript, TypeScript, Java, C, and C++. The
splitter does not parse language syntax or guarantee compilable fragments.

### Tables

Back to Group B. The first two lines are the column names and separator.
Together they occupy 26 characters. Adding the newline and Ada's row brings
the first part to 39 characters. Adding Ben's row would bring it to 52, so
the chunker starts another part and repeats the header.

```text
Part 1 of 3          Part 2 of 3          Part 3 of 3
| Name | Sales |     | Name | Sales |     | Name | Sales |
|---|---|            |---|---|            |---|---|
| Ada | 80 |         | Ben | 95 |         | Cy | 70 |
```

Each data row appears once. Repeating the header makes each part readable
in isolation and does not count as text overlap.

**Limitations:** The loaders use the first row as the header when converting
HTML tables, structured Office tables, and detected PDF grids. Headerless
tables can therefore repeat a data row as a header. Borderless or scanned
PDF tables may remain plain text. A row is never cut to fit the budget, so
a header plus one long row can exceed `chunk_size`.

## 6. Attach source positions and table identity

Most chunks map to one continuous slice of the normalized page. A repeated
table header is different: Ben's chunk needs the header and Ben's row, but
not Ada's row in between.

```text
[37, 63)   Header and separator   included
[64, 76)   Ada's row              skipped
[77, 89)   Ben's row              included
```

Here are selected fields from Ben's actual chunk:

```json
{
  "content": "| Name | Sales |\n|---|---|\n| Ben | 95 |",
  "start_index": 77,
  "end_index": 89,
  "metadata": {
    "source": "sales.md",
    "page_num": 1,
    "section_path": ["Sales"],
    "chunk_index": 2,
    "total_chunks": 4,
    "table_id": "6409b0c182a5e8b7857513c5",
    "table_part": 2,
    "table_total_parts": 3,
    "source_spans": [
      {"start": 37, "end": 63},
      {"start": 77, "end": 89}
    ]
  }
}
```

These fields answer two different questions:

- **Where did this text come from?** `source_spans` identifies the source
  ranges. Here, `page[37:63] + "\n" + page[77:89]` reconstructs the content.
  The first part needs only one span because its header and rows are adjacent.
- **Is this the whole table?** `table_part` and `table_total_parts` identify
  this as part 2 of 3. Only tables that split into multiple parts get these
  fields and a shared `table_id`, derived from source, page, and table start.

For "What were Ben's sales?", part 2 is enough. For "Who had the highest
sales?", retrieve all parts with the same `table_id`, check that every part
is present, and sort by `table_part` before comparing rows. The chunker
records the relationship; it does not retrieve missing parts.

**Limitation:** Table identity is page-local. A continuation on the next
page is not linked, even if it repeats the same column names.

## 7. Finalize and deliver the result

The sales report produces **four chunks**. Document indexes start at zero;
table part numbers start at one.

| Chunk index | Content | Size | Actual overlap | Table part |
|---:|---|---:|---:|---|
| 0 | Heading and both paragraphs | 35 | 0 | None |
| 1 | Header and Ada's row | 39 | 0 | 1 of 3 |
| 2 | Header and Ben's row | 39 | 0 | 2 of 3 |
| 3 | Header and Cy's row | 38 | 0 | 3 of 3 |

Each chunk gets a deterministic UUIDv5 based on source, page number, offsets,
and content. Use `chunk_id` directly as the Qdrant point ID; no separate hash
or ID mapping is needed. Previously exported chunks with hash IDs must be
regenerated before indexing into Qdrant. Metadata includes the section path, block types, size, word
count, preview, and document-wide chunk count. A chunk below 20 characters
in this example would still be returned with `is_small_chunk: true`.

The [directory processor](../data_processing.py) returns chunks in filename
order by default. The CLI writes one JSON file per document with
`--output-dir`. Without that option it follows the same splitting rules but
only counts pieces, skipping final IDs and metadata.

**Limitation:** Moving a file or changing normalized content or offsets can
change chunk IDs. Reindex affected documents rather than assuming old chunks
will be replaced automatically.

## Reproduce the example

Run this in the project's Python environment. The source name and exact
whitespace match the example above.

```python
from agentic_rag_e2e.ingestion.chunking import RAGChunkingPipeline

page = """# Sales
Orders rose.

Returns fell.

| Name | Sales |
|---|---|
| Ada | 80 |
| Ben | 95 |
| Cy | 70 |"""

pipeline = RAGChunkingPipeline(
    document_type="markdown",
    chunk_size=44,
    chunk_overlap=6,
    min_chunk_size=20,
)
chunks = pipeline.chunk(page, source_metadata={"source": "sales.md"})
for chunk in chunks:
    print(chunk.metadata["chunk_index"], chunk.content, sep="\n")

assert len(chunks) == 4
assert chunks[2].content == page[37:63] + "\n" + page[77:89]
```
