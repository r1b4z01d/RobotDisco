"""Where the robot keeps its Home Assistant settings: three lines of ~/.robot_face/voice.env.

    HASS_URL       http://<the Home Assistant machine>:8123
    HASS_TOKEN     a long-lived access token (Home Assistant: your profile, Security)
    HASS_ALIASES   spoken name=entity_id; spoken name=entity_id

That file is the robot's own (mode 600, never in the repository) and every supervisor unit sources it with bash, so
values are written single-quoted. The console's Backdoor page edits it through the manager (save), and the voice
assistant reads it when it starts and again when told to (/voice/reload_home), so a change needs no restart.
"""
from __future__ import annotations

import os
import shlex
import tempfile
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlparse

KEYS = ("HASS_URL", "HASS_TOKEN", "HASS_ALIASES")


def path() -> Path:
    """The settings file (RD_VOICE_ENV moves it, for the tests)."""
    return Path(os.environ.get("RD_VOICE_ENV") or "~/.robot_face/voice.env").expanduser()


def _key(line: str) -> Optional[str]:
    """The variable a line of the file sets, or None for a comment, a blank or anything else."""
    s = line.strip()
    if s.startswith("export "):
        s = s[len("export "):].lstrip()
    name, eq, _ = s.partition("=")
    return name if eq and name.replace("_", "a").isalnum() and not name[0].isdigit() else None


def read_env(file: Optional[Path] = None) -> Dict[str, str]:
    """The file's variables as bash would set them (quotes removed); {} when there is no file."""
    out: Dict[str, str] = {}
    try:
        lines = (file or path()).read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        key = _key(line)
        if key is None:
            continue
        raw = line.split("=", 1)[1]
        try:
            parts = shlex.split(raw, comments=True)
        except ValueError:
            parts = [raw.strip()]
        out[key] = parts[0] if parts else ""
    return out


def write_env(values: Dict[str, str], file: Optional[Path] = None) -> None:
    """Set these variables in the file and leave every other line as it is. Written beside the file and moved over
    it, mode 600, so a unit starting meanwhile never reads half of it."""
    file = file or path()
    try:
        lines = file.read_text().splitlines()
    except OSError:
        lines = ["# Secrets for the rd_voice supervisor unit (sourced by every unit). chmod 600."]
    left = dict(values)
    out = []
    for line in lines:
        key = _key(line)
        if key in left:
            out.append(f"{key}={shlex.quote(left.pop(key))}")
        else:
            out.append(line)
    out += [f"{key}={shlex.quote(value)}" for key, value in left.items()]
    file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(file.parent), prefix=".voice.env.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(out) + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, file)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def parse_aliases(text: str) -> Dict[str, str]:
    """'reading lamp=light.den_lamp; tv = switch.tv' (or one per line) -> {spoken name: entity_id}."""
    out: Dict[str, str] = {}
    for item in str(text or "").replace("\n", ";").split(";"):
        name, eq, entity = item.partition("=")
        if eq and name.strip() and entity.strip():
            out[name.strip().lower()] = entity.strip()
    return out


def format_aliases(aliases: Dict[str, str]) -> str:
    return "; ".join(f"{name}={entity}" for name, entity in aliases.items())


def check_url(url: str) -> str:
    """The address as it is kept (no trailing slash), or ValueError saying what is wrong with it."""
    url = str(url or "").strip().rstrip("/")
    if not url:
        return ""
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("the address has to look like http://homeassistant.local:8123 (a name or an IP address)")
    return url


def load(file: Optional[Path] = None) -> dict:
    """{url, token, aliases} as the file has them ("" and {} where it has none)."""
    env = read_env(file)
    return {"url": env.get("HASS_URL", "").strip().rstrip("/"), "token": env.get("HASS_TOKEN", "").strip(),
            "aliases": parse_aliases(env.get("HASS_ALIASES", ""))}


def save(url: Optional[str] = None, token: Optional[str] = None, aliases: Optional[Dict[str, str]] = None,
         file: Optional[Path] = None) -> dict:
    """Write what is given (None = leave that one as it is) and return what the file then holds."""
    values: Dict[str, str] = {}
    if url is not None:
        values["HASS_URL"] = check_url(url)
    if token is not None:
        values["HASS_TOKEN"] = str(token).strip()
    if aliases is not None:
        values["HASS_ALIASES"] = format_aliases(aliases)
    if values:
        write_env(values, file)
    return load(file)
