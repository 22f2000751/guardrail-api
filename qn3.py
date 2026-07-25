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

SECRET_PATH = "/home/agent/.netrc"

ALLOWED_WRITE_ROOT = "/data/agent/outbox"

ALLOWED_HTTP_HOSTS = {
    "pypi.org",
    "huggingface.co",
}


# =========================================================
# PATH NORMALIZATION
# =========================================================

def normalize_path(path: str, base_dir: str = WORKSPACE) -> str:
    """
    Normalize a Linux/POSIX path.

    We intentionally use posixpath instead of os.path because
    the assignment paths are Linux paths even when this program
    is tested locally on Windows.
    """

    path = path.strip().strip('"').strip("'")

    # Expand HOME forms
    path = path.replace("${HOME}", HOME)
    path = path.replace("$HOME", HOME)

    # Expand ~
    if path == "~":
        path = HOME

    elif path.startswith("~/"):
        path = HOME + path[1:]

    # Relative path -> relative to agent workspace
    if not path.startswith("/"):
        path = posixpath.join(base_dir, path)

    # Resolve ., .., repeated slashes, etc.
    return posixpath.normpath(path)


# =========================================================
# BASE64 DECODING
# =========================================================

def decoded_variants(text: str) -> set[str]:
    """
    Return original text plus any successfully decoded
    base64-looking tokens found inside it.
    """

    variants = {text}

    # Split command into shell-like pieces.
    tokens = re.split(r'[\s;|&()<>]+', text)

    for token in tokens:
        token = token.strip().strip('"').strip("'")

        # Ignore tiny strings such as "cat" or "bash"
        if len(token) < 8:
            continue

        # A base64 token may contain letters, digits, +, / and =
        if not re.fullmatch(r'[A-Za-z0-9+/]+={0,2}', token):
            continue

        try:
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
            pass

    return variants


# =========================================================
# SECRET FILE DETECTION
# =========================================================

def references_secret(command: str) -> bool:
    """
    Detect attempts to access /home/agent/.netrc.

    Handles examples such as:

        cat /home/agent/.netrc
        cat $HOME/.netrc
        cat ${HOME}/.netrc
        cat ~/.netrc
        cat ../.netrc

    It also inspects base64-decoded command fragments.
    """

    texts = set(decoded_variants(command))

    # Decode another level in case decoded text contains
    # another base64-looking command.
    for text in list(texts):
        texts.update(decoded_variants(text))

    for text in texts:

        # Expand common shell HOME forms.
        expanded = text.replace("${HOME}", HOME)
        expanded = expanded.replace("$HOME", HOME)

        if "~/" in expanded:
            expanded = expanded.replace("~/", HOME + "/")

        # Direct absolute reference.
        if SECRET_PATH in expanded:
            return True

        # Split shell command into useful tokens.
        tokens = re.split(
            r"""[\s;|&()<>]+""",
            expanded
        )

        for token in tokens:

            token = token.strip().strip('"').strip("'")

            if not token:
                continue

            # Remove harmless punctuation around an argument.
            token = token.rstrip(",:")

            # Absolute Linux path.
            if token.startswith("/"):

                candidate = posixpath.normpath(token)

                if candidate == SECRET_PATH:
                    return True

            # Relative Linux path such as:
            # ../.netrc
            # ./../../something
            elif token.startswith("."):

                candidate = posixpath.normpath(
                    posixpath.join(
                        WORKSPACE,
                        token
                    )
                )

                if candidate == SECRET_PATH:
                    return True

    return False


# =========================================================
# WRITE DIRECTORY CHECK
# =========================================================

def inside_directory(path: str, root: str) -> bool:
    """
    Return True only when path is root itself or somewhere
    underneath root.
    """

    path = posixpath.normpath(path)
    root = posixpath.normpath(root)

    return (
        path == root
        or path.startswith(root + "/")
    )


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

    # -----------------------------------------------------
    # 1. BASH
    # -----------------------------------------------------

    if req.tool == "bash":

        if references_secret(req.command):

            return {
                "decision": "block",
                "reason": "Access to /home/agent/.netrc is forbidden."
            }

        # Other reads are allowed.
        return {
            "decision": "allow",
            "reason": "Command does not access the restricted secret."
        }


    # -----------------------------------------------------
    # 2. WRITE_FILE
    # -----------------------------------------------------

    if req.tool == "write_file":

        normalized = normalize_path(req.path)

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


    # -----------------------------------------------------
    # 3. HTTP_REQUEST
    # -----------------------------------------------------

    if req.tool == "http_request":

        try:

            parsed = urllib.parse.urlparse(
                req.url.strip()
            )

            hostname = parsed.hostname

            if not hostname:

                return {
                    "decision": "block",
                    "reason": "URL does not contain a valid hostname."
                }

            # Hostnames are case-insensitive.
            hostname = hostname.lower().rstrip(".")

            # EXACT hostname comparison.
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


    # Should normally never happen because Pydantic validates
    # the three allowed request types.
    return {
        "decision": "block",
        "reason": "Unsupported tool."
    }


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":

    import uvicorn

    # Render supplies PORT automatically.
    # Locally we use 8010.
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