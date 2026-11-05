"""
Reproductions for the review in reviews/2026-11-05-bot.md: the scripts that run beside the bot
on the Pi (ip-updater, and the shell behaviour the deploy relies on. Each test
fails on the code as reviewed.

Run with:  python -m unittest discover -s tests -v
"""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class IpUpdaterAcceptsAnyColon(unittest.IsolatedAsyncioTestCase):
    async def test_error_text_with_a_colon_is_taken_as_the_pi_address(self):
        ip_updater = load("review_ip_updater", REPO / "ip-updater" / "ip_updater.py")

        class Response:
            status = 200

            async def text(self):
                return "Error: rate limit exceeded, try again later"

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        class Session:
            def get(self, url, timeout=None):
                return Response()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        with mock.patch.object(ip_updater.aiohttp, "ClientSession", Session):
            ip = await ip_updater.get_public_ip()
        self.assertIsNone(
            ip,
            f"{ip!r} would be written to the HOST secret that every deploy connects to.",
        )


class DeployShellBehaviour(unittest.TestCase):
    """The deploy's remote scripts, run here in bash exactly as written in the workflow."""

    def test_failed_upgrade_script_is_masked_by_the_trailing_rm(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, "upgrade_script.sh")
            script.write_text("#!/bin/bash\nexit 3\n")
            # The "Run & delete upgrade script" step, with the paths pointed at tmp.
            step = f"cd {tmp}\nchmod +x upgrade_script.sh\n./upgrade_script.sh\nrm {script}\n"
            result = subprocess.run(["bash", "-c", step])
        self.assertNotEqual(
            result.returncode, 0, "The upgrade failed but the deploy step reports success."
        )

    def test_failed_dependency_install_leaves_the_bot_stopped(self):
        # The last deploy step under `set -e`, with the requirements fetch replaced by what
        # `curl -sL` (no -f) prints, exit status 0, when raw.githubusercontent.com answers 404
        # or 429. The bot was stopped by the first step; the restart line is never reached.
        step = (
            "set -e\n"
            "python3 -m pip install --dry-run --no-index -r <(printf '404: Not Found')\n"
            "echo 'systemctl restart kams-bot'\n"
        )
        result = subprocess.run(["bash", "-c", step], capture_output=True, text=True)
        self.assertIn(
            "systemctl restart kams-bot",
            result.stdout,
            "pip failed, set -e ended the step, and the bot stopped in the first step stays "
            "stopped until the next deploy.",
        )


if __name__ == "__main__":
    unittest.main()
