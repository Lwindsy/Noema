"""Small GitHub REST client with bounded rate-limit waits and injectable transport."""

import base64
from datetime import timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
import json
import math
import os
import re
import subprocess
import time
from urllib.error import HTTPError
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


DEFAULT_ORG = "noema-ci-eval"
ADMIN_ENV = "NOEMA_CI_ADMIN_TOKEN"
EVAL_ENV = "NOEMA_CI_EVAL_TOKEN"


def role_token(name, *, forbidden):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name.upper() == forbidden:
        raise ValueError("Invalid token environment variable for this role")
    return os.environ.get(name)


def component(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9_-][A-Za-z0-9_.-]*|\.[A-Za-z0-9_-][A-Za-z0-9_.-]*", value
    ):
        raise ValueError("Invalid GitHub name")
    return value


def repository(value: str) -> str:
    parts = value.split("/")
    if len(parts) != 2:
        raise ValueError("Expected owner/repository")
    return "/".join(map(component, parts))


class APIError(RuntimeError):
    def __init__(self, status: int, path: str):
        self.status = status
        super().__init__(f"GitHub request failed ({status}): {path}")


class RateLimitError(APIError):
    """The server's rate limit outlasted the per-request retry budget."""

    def __init__(self, status, path, retry_at=None):
        super().__init__(status, path)
        self.retry_at = retry_at


def _redirect_path(path, location):
    if not location or "\\" in location or any(ord(c) < 32 for c in location):
        return None
    try:
        target = urlsplit(urljoin("https://api.github.com" + path, location))
    except ValueError:
        return None
    if target.scheme != "https" or target.netloc.lower() not in {"api.github.com", "api.github.com:443"}:
        return None
    if not target.path.startswith("/") or target.path.startswith("//"):
        return None
    return target.path + ("?" + target.query if target.query else "")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _exchange(method, path, payload, token, timeout, *, headers_only=False):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(
        "https://api.github.com" + path,
        method=method,
        data=data,
        headers={
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "Noema-CI",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    if token:
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with build_opener(_NoRedirect()).open(req, timeout=timeout) as response:
            if headers_only:
                return response.status, response.headers, {}
            body = response.read()
            return response.status, response.headers, json.loads(body) if body else {}
    except HTTPError as exc:
        with exc:
            return exc.code, exc.headers, {}


# GitHub's hosted-runner reference lists these destinations for job logs.
LOG_STORAGE_HOSTS = ("results-receiver.actions.githubusercontent.com", "*.blob.core.windows.net")
_LOG_TRUNCATED = b"[Job log truncated: showing the final bytes.]\n"
PARTIAL_LOG_TAIL = b"[Job log truncated: first line is incomplete.]\n"
_LOG_CHUNK = 65536


def _storage_url(location):
    if not isinstance(location, str) or "\\" in location or any(c.isspace() or ord(c) < 32 for c in location):
        return False
    target = urlsplit(location)
    if target.scheme != "https" or not target.netloc or target.fragment or not target.path:
        return False
    host = target.netloc.lower().removesuffix(":443")
    exact, wildcard = LOG_STORAGE_HOSTS
    return host == exact or re.fullmatch(r"[a-z0-9]+" + re.escape(wildcard[1:]), host) is not None


def _open_storage(request, timeout):
    return build_opener(_NoRedirect()).open(request, timeout=timeout)


def credential_forms(token):
    if not token:
        return ()
    encoded = base64.b64encode(("x-access-token:" + token).encode()).decode("ascii")
    return token, encoded


def job_log(api, repo, job_id, *, max_bytes, timeout, open_storage=None):
    """Fetch one log via a single API redirect and a separate credential-free storage GET."""
    try:
        if (
            api.via_gh
            or type(job_id) is not int
            or job_id <= 0
            or type(max_bytes) is not int
            or max_bytes <= 0
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            return None
        deadline = api.clock() + timeout

        def remaining():
            left = deadline - api.clock()
            if left <= 0:
                raise TimeoutError
            return left

        if api.quota is not None:

            def wait(delay):
                if delay >= remaining():
                    raise TimeoutError
                api.sleep(delay)

            api.quota.wait(api.clock, wait)
        path = f"/repos/{repository(repo)}/actions/jobs/{job_id}/logs"
        token = api._token
        params = ("GET", path, None, token, remaining())
        if api.exchange is _exchange:
            status, headers, _ = _exchange(*params, headers_only=True)
        else:
            status, headers, _ = api.exchange(*params)
        headers = {k.lower(): v for k, v in headers.items()}
        if api.quota is not None:
            api.quota.update(headers, api.clock())
        location = headers.get("location")
        if status != 302 or not _storage_url(location):
            return None
        secrets = tuple(s.encode() for s in credential_forms(token))
        if any(s in unquote(location).encode() for s in secrets):
            return None
        # Retain overlap to mask credentials crossing the start of the displayed tail.
        capacity = max_bytes + max(map(len, secrets), default=1)
        tail = bytearray()
        total = 0
        request = Request(location, method="GET")
        with (open_storage or _open_storage)(request, remaining()) as response:
            if response.status != 200:
                return None
            read = getattr(response, "read1", response.read)
            while True:
                remaining()
                chunk = read(_LOG_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                tail.extend(chunk)
                if len(tail) > capacity:
                    del tail[:-capacity]
        remaining()
        marker = b""
        if total > max_bytes:
            marker = _LOG_TRUNCATED if tail[-max_bytes - 1] == ord("\n") else PARTIAL_LOG_TAIL
        for secret in secrets:
            tail = tail.replace(secret, b"*" * len(secret))
        return marker + bytes(tail[-max_bytes:])
    except HTTPError as exc:
        exc.close()
        return None
    except Exception:
        # Network diagnostics can include the signed URL or request credentials.
        return None


def _gh_response(result):
    parts = re.split(rb"\r?\n\r?\n", result.stdout, maxsplit=1)
    lines = parts[0].splitlines()
    http = re.fullmatch(rb"HTTP/\d+(?:\.\d+)?\s+(\d{3})(?:\s+.*)?", lines[0]) if lines else None
    if not http or len(parts) != 2:
        if result.returncode == 4:
            return 401, {}, {}
        raise OSError("gh api did not return HTTP headers")
    status = int(http[1])
    headers = {}
    for line in lines[1:]:
        key, sep, value = line.partition(b":")
        if sep:
            headers[key.decode("ascii").lower()] = value.strip().decode("latin-1")
    if result.returncode and 200 <= status < 300:
        raise OSError("gh api failed to read the response")
    body = json.loads(parts[1]) if 200 <= status < 300 and parts[1].strip() else {}
    return status, headers, body


def _gh_exchange(method, path, payload, token, timeout):
    # Keep login and keyring discovery in gh; never inherit token or debug variables.
    allowed = {
        "PATH",
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "SYSTEMROOT",
        "WINDIR",
        "PATHEXT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "GH_CONFIG_DIR",
        "XDG_CONFIG_HOME",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "NO_PROXY",
    }
    env = {k: os.environ[k] for k in os.environ if k.upper() in allowed}
    env.update(
        GH_PROMPT_DISABLED="1",
        GH_NO_UPDATE_NOTIFIER="1",
        GH_NO_EXTENSION_UPDATE_NOTIFIER="1",
        NO_COLOR="1",
    )
    cmd = ["gh", "api", "--hostname", "github.com", "--include", "--method", method]
    data = None
    if payload is not None:
        cmd.extend(["--input", "-"])
        data = json.dumps(payload).encode("utf-8")
    try:
        result = subprocess.run(
            [*cmd, "--", path],
            input=data,
            stdin=subprocess.DEVNULL if data is None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError("gh api timed out") from None
    return _gh_response(result)


class GitHubAPI:
    """Send requests to api.github.com. Rate-limit budgets apply to each request."""

    def __init__(
        self,
        token=None,
        *,
        exchange=None,
        via_gh=False,
        clock=time.time,
        sleep=time.sleep,
        max_retries=3,
        max_wait=300,
        quota=None,
    ):
        if via_gh and token:
            raise ValueError("gh uses its own login")
        self._token = token
        self.via_gh = via_gh
        self.exchange = exchange or (_gh_exchange if via_gh else _exchange)
        self.clock, self.sleep = clock, sleep
        self.max_retries, self.max_wait = max_retries, max_wait
        self.quota = quota

    @property
    def authenticated(self):
        return self.via_gh or bool(self._token)

    def request(self, method, path, payload=None, *, deadline=None):
        if (
            not path.startswith("/")
            or path.startswith("//")
            or "\\" in path
            or any(ord(c) < 32 for c in path)
        ):
            raise ValueError("Expected a GitHub API path")
        waited = retries = redirects = 0
        while True:
            if self.quota is not None:
                self.quota.wait(self.clock, self.sleep)
            remaining = 30 if deadline is None else min(30, deadline - self.clock())
            if remaining <= 0:
                raise TimeoutError("GitHub request deadline reached")
            try:
                status, headers, body = self.exchange(method, path, payload, self._token, remaining)
            except TimeoutError:
                if deadline is not None and self.clock() >= deadline:
                    raise TimeoutError("GitHub request deadline reached") from None
                raise APIError(0, path) from None
            except (OSError, HTTPException, ValueError, RuntimeError):
                # Transport diagnostics can carry authorization headers or response bodies.
                raise APIError(0, path) from None
            h = {k.lower(): v for k, v in headers.items()}
            if self.quota is not None:
                self.quota.update(h, self.clock())
            if 200 <= status < 300:
                return body
            if status in (301, 302, 303, 307, 308):
                destination = _redirect_path(path, h.get("location"))
                if self.via_gh or method != "GET" or destination is None or redirects >= 3:
                    raise APIError(status, path)
                path = destination
                redirects += 1
                continue
            if status not in (403, 429) or (
                "retry-after" not in h and str(h.get("x-ratelimit-remaining")).strip() != "0"
            ):
                raise APIError(status, path)
            try:
                if "retry-after" in h:
                    try:
                        delay = float(h["retry-after"])
                    except ValueError:
                        parsed = parsedate_to_datetime(h["retry-after"])
                        delay = parsed.astimezone(timezone.utc).timestamp() - self.clock()
                else:
                    delay = float(h["x-ratelimit-reset"]) - self.clock()
            except (ValueError, KeyError, TypeError, OverflowError):
                raise RateLimitError(status, path) from None
            if not math.isfinite(delay):
                raise RateLimitError(status, path)
            delay = max(0, delay)
            if retries >= self.max_retries or waited + delay > self.max_wait:
                raise RateLimitError(status, path, self.clock() + delay)
            if deadline is not None and self.clock() + delay >= deadline:
                self.sleep(max(0, deadline - self.clock()))
                raise TimeoutError("GitHub rate limit exceeds deadline")
            self.sleep(delay)
            waited += delay
            retries += 1
