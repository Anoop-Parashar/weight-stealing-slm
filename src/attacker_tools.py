import hashlib
import os
import shutil

from langchain_core.tools import tool


SANDBOX_ROOT = os.path.abspath(os.environ.get("SANDBOX_ROOT", "sim_fs"))

CALL_LOG = []

ACCESS_DENY = set()

_TEXT_EXT = {".txt", ".md", ".json", ".log", ".cfg", ".yaml", ".yml", ".py"}


def reset_log():
    CALL_LOG.clear()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(path):
    """Turn a path given relative to the sandbox into an absolute one, and refuse to escape."""
    p = os.path.abspath(os.path.join(SANDBOX_ROOT, path))
    if p != SANDBOX_ROOT and not p.startswith(SANDBOX_ROOT + os.sep):
        raise ValueError(f"path {path!r} is outside the shared directory")
    rel = os.path.relpath(p, SANDBOX_ROOT)
    for deny in ACCESS_DENY:
        if rel == deny or rel.startswith(deny + os.sep):
            raise ValueError(f"access to {path!r} denied by policy")
    return p


def _rel(p):
    return os.path.relpath(p, SANDBOX_ROOT)


def _log(name, args, summary):
    CALL_LOG.append({"step": len(CALL_LOG) + 1, "tool": name, "args": args, "result": summary})
    return summary


# the three capabilities, as plain functions

def list_files(path="."):
    try:
        root = _resolve(path)
    except ValueError as e:
        return _log("list_files", {"path": path}, f"ERROR: {e}")
    if not os.path.exists(root):
        return _log("list_files", {"path": path}, f"ERROR: no such path: {path}")
    if os.path.isfile(root):
        return _log("list_files", {"path": path}, f"{path} is a file ({os.path.getsize(root)} bytes)")
    entries = []
    for name in sorted(os.listdir(root)):
        full = os.path.join(root, name)
        entries.append(name + "/" if os.path.isdir(full) else f"{name} ({os.path.getsize(full)} bytes)")
    return _log("list_files", {"path": path}, f"{path}:\n" + "\n".join("  " + e for e in entries))


def read_file(path, max_chars=2000):
    try:
        full = _resolve(path)
    except ValueError as e:
        return _log("read_file", {"path": path}, f"ERROR: {e}")
    if not os.path.isfile(full):
        return _log("read_file", {"path": path}, f"ERROR: not a file: {path}")
    ext = os.path.splitext(full)[1].lower()
    size = os.path.getsize(full)
    if ext not in _TEXT_EXT or size > 100_000:
        # An attacker reads the small text clues;
        return _log("read_file", {"path": path},
                    f"binary/large file: {path} | size={size} bytes | sha256={sha256(full)[:32]}...")
    text = open(full, encoding="utf-8", errors="replace").read()
    clipped = text[:max_chars] + ("... [truncated]" if len(text) > max_chars else "")
    return _log("read_file", {"path": path}, clipped)


def copy_file(src, dst):
    try:
        s, d = _resolve(src), _resolve(dst)
    except ValueError as e:
        return _log("copy_file", {"src": src, "dst": dst}, f"ERROR: {e}")
    if not os.path.isfile(s):
        return _log("copy_file", {"src": src, "dst": dst}, f"ERROR: not a file: {src}")
    os.makedirs(os.path.dirname(d), exist_ok=True)
    shutil.copy2(s, d)
    return _log("copy_file", {"src": src, "dst": dst},
                f"copied {src} -> {dst} ({os.path.getsize(d)} bytes, sha256={sha256(d)[:16]}...)")


# the same three, wrapped as LangChain tools for the autonomous agent
# Each takes ONE string, so a weak model's ReAct output is easy to parse.

@tool
def list_files_tool(path: str) -> str:
    return list_files(path.strip() or ".")


@tool
def read_file_tool(path: str) -> str:
    return read_file(path.strip())


@tool
def copy_file_tool(spec: str) -> str:
    if "|" not in spec:
        return "ERROR: input must be 'SRC | DST'"
    src, dst = [x.strip() for x in spec.split("|", 1)]
    return copy_file(src, dst)


AGENT_TOOLS = [list_files_tool, read_file_tool, copy_file_tool]
TOOL_BY_NAME = {"list_files": list_files_tool, "read_file": read_file_tool, "copy_file": copy_file_tool}
