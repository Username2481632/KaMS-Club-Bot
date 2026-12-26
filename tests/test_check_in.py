"""
The down alert: the bot checks in while it is connected to Discord, and only then.

Run from the repository root with:  python -m unittest discover -s tests
"""

import unittest
from unittest import mock

import aiohttp
from aiohttp import web
from discord.gateway import DiscordWebSocket

import harness as h

casy = h.load_bot()


class CheckIn(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.check_ins = 0

        async def ping(request):
            self.check_ins += 1
            return web.Response(text="OK")

        app = web.Application()
        app.router.add_get("/check", ping)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = self.runner.addresses[0][1]
        self.patches = [
            mock.patch.object(
                casy, "HEALTHCHECK_URL", f"http://127.0.0.1:{port}/check"
            ),
            mock.patch.object(casy.bot, "ws", None),
            mock.patch.object(casy, "waiting_messages", None),
        ]
        for patcher in self.patches:
            patcher.start()

    async def asyncTearDown(self):
        for patcher in self.patches:
            patcher.stop()
        await self.runner.cleanup()

    def connect(self) -> DiscordWebSocket:
        """discord.py's own websocket, its heartbeat answered."""
        ws = DiscordWebSocket(mock.AsyncMock(), loop=mock.Mock())
        ws._keep_alive = mock.Mock(latency=0.05)
        casy.bot.ws = ws
        return ws

    async def test_a_connected_bot_checks_in(self):
        self.connect()
        await casy.check_in()
        self.assertEqual(self.check_ins, 1)

    async def test_a_connected_bot_that_has_not_caught_up_does_not(self):
        # A startup or a catch-up that hangs, say.
        self.connect()
        with mock.patch.object(casy, "waiting_messages", []):
            await casy.check_in()
        self.assertEqual(self.check_ins, 0)

    async def test_a_bot_yet_to_connect_does_not(self):
        await casy.check_in()
        self.assertEqual(self.check_ins, 0)

    async def test_a_bot_whose_connection_is_lost_does_not(self):
        # discord.py closes the websocket and then waits, up to 17 minutes, to open another.
        await self.connect().close(4000)
        await casy.check_in()
        self.assertEqual(self.check_ins, 0)

    async def test_an_alert_out_of_reach_does_not_end_the_loop(self):
        self.connect()
        for error in (aiohttp.ClientConnectionError(), TimeoutError()):
            with mock.patch.object(aiohttp.ClientSession, "get", side_effect=error):
                await casy.check_in()


if __name__ == "__main__":
    unittest.main()
