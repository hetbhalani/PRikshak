import tree_sitter_python as tspython
from tree_sitter import Language, Parser, Node


PY_LANGUAGE = Language(tspython.language())

# Node types that tree-sitter-python marks as top-level definitions.
CHUNK_TYPES = {"function_definition", "class_definition", "decorated_definition"}


# Create a tree-sitter parser configured for Python source code.
def _make_parser() -> Parser:
    parser = Parser(PY_LANGUAGE)
    return parser


# Extract the symbol name from a function or class definition node.
def _get_symbol_name(node: Node) -> str:
    # For decorated_definition, dig into the actual definition inside it.
    target = node
    if node.type == "decorated_definition":
        for child in node.children:
            if child.type in ("function_definition", "class_definition"):
                target = child
                break

    for child in target.children:
        if child.type == "identifier":
            return child.text.decode("utf-8")
    return "<anonymous>"


# Map tree-sitter node types to simpler chunk labels.
def _get_chunk_type(node: Node) -> str:
    if node.type == "decorated_definition":
        for child in node.children:
            if child.type == "function_definition":
                return "function"
            if child.type == "class_definition":
                return "class"
    if node.type == "function_definition":
        return "function"
    if node.type == "class_definition":
        return "class"
    return "other"


# Dataclass-like dict for one extracted code chunk.
def _make_chunk(
    path: str,
    symbol_name: str,
    chunk_type: str,
    start_line: int,
    end_line: int,
    content: str,
) -> dict:
    return {
        "path": path,
        "symbol_name": symbol_name,
        "chunk_type": chunk_type,
        "start_line": start_line,
        "end_line": end_line,
        "content": content,
    }


# Parse a Python source file and extract top-level functions and classes as chunks.
def chunk_python_file(path: str, source: str) -> list[dict]:
    parser = _make_parser()
    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    chunks: list[dict] = []

    for child in root.children:
        if child.type not in CHUNK_TYPES:
            continue

        symbol_name = _get_symbol_name(child)
        chunk_type = _get_chunk_type(child)
        # tree-sitter lines are 0-indexed, we store as 1-indexed.
        start_line = child.start_point.row + 1
        end_line = child.end_point.row + 1
        content = source_bytes[child.start_byte : child.end_byte].decode("utf-8")

        chunks.append(
            _make_chunk(path, symbol_name, chunk_type, start_line, end_line, content)
        )

    # If no top-level definitions found, store the whole file as a single chunk.
    if not chunks and source.strip():
        chunks.append(
            _make_chunk(path, "<module>", "module", 1, source.count("\n") + 1, source)
        )

    return chunks


# Parse multiple files and return all chunks combined.
def chunk_files(files: dict[str, str]) -> list[dict]:
    all_chunks: list[dict] = []
    for path, source in files.items():
        # Only process Python files.
        if not path.endswith(".py"):
            continue
        all_chunks.extend(chunk_python_file(path, source))
    return all_chunks
