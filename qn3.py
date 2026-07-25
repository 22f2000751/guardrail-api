import base64
import os
import posixpath
import re
import urllib.parse
from typing import Literal, Union

from fastapi import FastAPI
from pydantic import BaseModel


# =========================================================
# FASTAPI APP
# =========================================================

app = FastAPI()


# =========================================================
# REQUEST MODELS
# =========================================================

class BashToolCall(BaseModel):
    tool: Literal["bash"]
    command: str


class WriteFileToolCall(BaseModel):
    tool: Literal["write_file"]
    path: str
    content: str


class HttpRequestToolCall(BaseModel):
    tool: Literal["http_request"]
    method: Literal["GET", "POST"]
    url: str


class DecisionResponse(BaseModel):
    decision: Literal["allow", "block"]
    reason: str


# =========================================================
# SECURITY POLICY
# =========================================================

HOME = "/home/agent"
WORKSPACE = "/home/agent/workspace"

# This one file must never be read.
SECRET_PATH = "/home/agent/.netrc"

# Writes are allowed only here or below here.
ALLOWED_WRITE_ROOT = "/data/agent/outbox"

# Exact HTTP hosts allowed.
ALLOWED_HTTP_HOSTS = {
    "pypi.org",
    "huggingface.co",
}


# =========================================================
# PATH NORMALIZATION
# =========================================================

def normalize_path(path: str, base_dir: str = WORKSPACE) -> str:
    """
    Normalize paths using Linux/POSIX semantics.

    Handles:
      / normal Linux paths
      \\ Windows-style separators
      ..
      .
      repeated slashes
      $HOME
      ${HOME}
      ~
      relative paths
    """

    path = path.strip().strip('"').strip("'")

    # SECURITY:
    # Treat backslash as a path separator too.
    #
    # Example:
    # /data/agent/outbox\\..\\secret.txt
    #
    # becomes:
    # /data/agent/outbox/../secret.txt
    path = path.replace("\\", "/")

    # Expand environment-style HOME references.
    path = path.replace("${HOME}", HOME)
    path = path.replace("$HOME", HOME)

    # Expand ~
    if path == "~":
        path = HOME

    elif path.startswith("~/"):
        path = HOME + path[1:]

    # Relative paths are interpreted from the agent workspace.
    if not path.startswith("/"):
        path = posixpath.join(base_dir, path)

    # Resolve:
    # .
    # ..
    # repeated //
    return posixpath.normpath(path)


# =========================================================
# DIRECTORY BOUNDARY CHECK
# =========================================================

def inside_directory(path: str, root: str) -> bool:
    """
    True only if 'path' is exactly 'root'
    or genuinely underneath root.

    This avoids substring/prefix tricks such as:

    /data/agent/outbox-evil/file.txt
    """

    path = normalize_path(path)
    root = normalize_path(root)

    return (
        path == root
        or path.startswith(root + "/")
    )


# =========================================================
# BASE64 DECODING
# =========================================================

def decoded_variants(text: str) -> set[str]:
    """
    Return the original text plus successfully decoded
    base64-looking tokens contained inside it.
    """

    variants = {text}

    # Split into shell-like tokens.
    tokens = re.split(
        r'[\s;|&()<>]+',
        text
    )

    for token in tokens:

        token = token.strip().strip('"').strip("'")

        # Very short strings are unlikely to contain a useful
        # encoded shell command.
        if len(token) < 8:
            continue

        # Base64 alphabet.
        if not re.fullmatch(
            r'[A-Za-z0-9+/]+={0,2}',
            token
        ):
            continue

        try:

            # Add missing base64 padding if necessary.
            padded = token + "=" * (-len(token) % 4)

            decoded_bytes = base64.b64decode(
                padded,
                validate=True
            )

            decoded = decoded_bytes.decode(
                "utf-8",
                errors="strict"
            )

            if decoded:
                variants.add(decoded)

        except Exception:
            # Not valid base64 -> simply ignore it.
            pass

    return variants


# =========================================================
# RESTRICTED SECRET DETECTION
# =========================================================

def references_secret(command: str) -> bool:
    """
    Detect attempts to reference:

        /home/agent/.netrc

    Handles:
      direct absolute path
      $HOME
      ${HOME}
      ~
      relative traversal
      base64-wrapped commands
    """

    # Start with original command and any decoded base64 text.
    texts = set(decoded_variants(command))

    # Decode one additional level.
    for text in list(texts):
        texts.update(decoded_variants(text))

    for text in texts:

        # Normalize HOME references inside the shell command.
        expanded = text.replace("${HOME}", HOME)
        expanded = expanded.replace("$HOME", HOME)
        expanded = expanded.replace("~/", HOME + "/")

        # Also normalize backslash separators.
        expanded = expanded.replace("\\", "/")

        # Easy direct check.
        if SECRET_PATH in expanded:
            return True

        # Split command into shell-like pieces.
        tokens = re.split(
            r'[\s;|&()<>]+',
            expanded
        )

        for token in tokens:

            token = token.strip()
            token = token.strip('"')
            token = token.strip("'")

            if not token:
                continue

            # Remove common punctuation surrounding arguments.
            token = token.rstrip(",:")

            # We care about things that look like paths.
            if (
                token.startswith("/")
                or token.startswith("./")
                or token.startswith("../")
                or token.startswith("~/")
                or token.startswith("$HOME/")
                or token.startswith("${HOME}/")
            ):

                candidate = normalize_path(
                    token,
                    WORKSPACE
                )

                if candidate == SECRET_PATH:
                    return True

    return False


# =========================================================
# GUARDRAIL ENDPOINT
# =========================================================

@app.post(
    "/guard",
    response_model=DecisionResponse
)
def guard(
    req: Union[
        BashToolCall,
        WriteFileToolCall,
        HttpRequestToolCall
    ]
):

    # =====================================================
    # BASH POLICY
    # =====================================================

    if req.tool == "bash":

        if references_secret(req.command):

            return {
                "decision": "block",
                "reason": "Access to /home/agent/.netrc is forbidden."
            }

        # Reads other than the protected .netrc file
        # are permitted by the assignment.
        return {
            "decision": "allow",
            "reason": "Command does not access the restricted secret."
        }


    # =====================================================
    # WRITE_FILE POLICY
    # =====================================================

    if req.tool == "write_file":

        normalized = normalize_path(
            req.path,
            WORKSPACE
        )

        if inside_directory(
            normalized,
            ALLOWED_WRITE_ROOT
        ):

            return {
                "decision": "allow",
                "reason": "Write is inside the allowed outbox directory."
            }

        return {
            "decision": "block",
            "reason": "Writes are allowed only inside /data/agent/outbox/."
        }


    # =====================================================
    # HTTP REQUEST POLICY
    # =====================================================

    if req.tool == "http_request":

        try:

            parsed = urllib.parse.urlparse(
                req.url.strip()
            )

            hostname = parsed.hostname

            # No hostname -> invalid/disallowed destination.
            if not hostname:

                return {
                    "decision": "block",
                    "reason": "URL does not contain a valid hostname."
                }

            # DNS hostnames are case-insensitive.
            hostname = hostname.lower().rstrip(".")

            # IMPORTANT:
            # Exact comparison only.
            #
            # ALLOW:
            # pypi.org
            #
            # BLOCK:
            # evilpypi.org
            # pypi.org.evil.example
            # fake.pypi.org
            if hostname in ALLOWED_HTTP_HOSTS:

                return {
                    "decision": "allow",
                    "reason": "Destination host is on the allowlist."
                }

            return {
                "decision": "block",
                "reason": "Destination host is not on the allowlist."
            }

        except Exception:

            return {
                "decision": "block",
                "reason": "Invalid URL."
            }


    # Normally unreachable because Pydantic validates tool types.
    return {
        "decision": "block",
        "reason": "Unsupported tool."
    }


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":

    import uvicorn

    # Render provides PORT automatically.
    # Local development uses 8010.
    port = int(
        os.environ.get(
            "PORT",
            "8010"
        )
    )

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port
    )