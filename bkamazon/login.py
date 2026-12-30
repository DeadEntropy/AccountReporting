"""`bkamazon login <account>`: a person signs in to Amazon in a real browser, and only the session is saved.

The browser runs in the container (image target `login`) and is seen through noVNC, protected by a password made for
this run. The port must be published on 127.0.0.1 only and reached through an SSH tunnel: what is typed there includes
the Amazon password. The password is typed on Amazon's own page; it is never seen or stored here.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

DISPLAY = ":99"
PORT = 6080
TIMEOUT_S = 1800
TOOLS = ("Xvfb", "x11vnc", "websockify")


class LoginError(RuntimeError):
    pass


def login(session_folder: Path, say=print) -> None:
    missing = [tool for tool in TOOLS if shutil.which(tool) is None]
    if missing:
        raise LoginError(f"{', '.join(missing)} not found: run it in the `login` image (Dockerfile.amazon)")
    from amazonauth.contrib.browser.playwright import PlaywrightBrowserLogin

    from bkamazon.client import library_session

    session_folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ["DISPLAY"] = DISPLAY
    password = secrets.token_hex(4)
    started = []
    with tempfile.TemporaryDirectory() as tmp:
        password_file = Path(tmp) / "vnc"
        password_file.touch(mode=0o600)
        password_file.write_text(password + "\n")
        try:
            started.append(_start("Xvfb", DISPLAY, "-screen", "0", "1280x900x24", "-nolisten", "tcp"))
            time.sleep(2)
            started.append(_start("x11vnc", "-display", DISPLAY, "-rfbport", "5900", "-localhost", "-forever", "-passwdfile",
                                  str(password_file)))
            started.append(_start("websockify", "--web", "/usr/share/novnc", str(PORT), "127.0.0.1:5900"))
            time.sleep(1)
            if any(process.poll() is not None for process in started):
                raise LoginError("the browser window couldn't be started")
            say(f"Open http://localhost:{PORT}/vnc.html through an SSH tunnel (ssh -L {PORT}:127.0.0.1:{PORT} <server>)")
            say(f"Viewer password: {password}. Then sign in to Amazon there, within {TIMEOUT_S // 60} minutes.")
            PlaywrightBrowserLogin(library_session(session_folder)).login(timeout=TIMEOUT_S)
        finally:
            for process in reversed(started):
                process.terminate()
            for process in started:
                process.wait(timeout=10)


def _start(*command: str) -> subprocess.Popen:
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
