"""
ip-updater: which reply it takes for the Pi's public address, the one every deploy connects to.

Run from the repository root with:  python -m unittest discover -s tests
"""

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PublicIp(unittest.IsolatedAsyncioTestCase):
    async def public_ip(self, reply):
        ip_updater = load("ip_updater", REPO / "ip-updater" / "ip_updater.py")

        class Response:
            status = 200

            async def text(self):
                return reply

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        class Session:
            def __init__(self, connector=None):
                self.connector = connector

            def get(self, url, timeout=None):
                return Response()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                if self.connector is not None:
                    await self.connector.close()
                return False

        with mock.patch.object(ip_updater.aiohttp, "ClientSession", Session):
            return await ip_updater.get_public_ip()

    async def test_an_error_message_is_not_taken_for_the_address(self):
        ip = await self.public_ip("Error: rate limit exceeded, try again later")
        self.assertIsNone(
            ip,
            f"{ip!r} would be written to the HOST secret that every deploy connects to.",
        )

    async def test_an_ipv6_address_is_not_taken(self):
        ip = await self.public_ip("2001:db8::1")
        self.assertIsNone(ip, "GitHub's hosted runners cannot reach an IPv6 address.")

    async def test_a_private_address_is_not_taken(self):
        self.assertIsNone(await self.public_ip("192.168.68.94"))

    async def test_a_public_ipv4_address_is_taken(self):
        self.assertEqual(await self.public_ip("8.8.8.8\n"), "8.8.8.8")


class AddressChange(unittest.IsolatedAsyncioTestCase):
    async def test_a_new_address_updates_the_secret_and_nothing_else(self):
        # A deploy would restart the bot, which the address does not concern.
        ip_updater = load("ip_updater", REPO / "ip-updater" / "ip_updater.py")
        update, save = mock.AsyncMock(return_value=True), mock.Mock()
        with (
            mock.patch.multiple(
                ip_updater,
                get_public_ip=mock.AsyncMock(return_value="8.8.8.8"),
                load_cached_ip=mock.Mock(return_value="8.8.4.4"),
                update_github_secret=update,
                save_cached_ip=save,
            ),
            mock.patch.object(
                ip_updater.aiohttp, "ClientSession", side_effect=AssertionError
            ),
        ):
            await ip_updater.main()
        update.assert_awaited_once_with("HOST", "8.8.8.8")
        save.assert_called_once_with("8.8.8.8")


if __name__ == "__main__":
    unittest.main()
