"""
The connection to Discord: the bot checks in with the down alert while it is up, and only then, and
connects again as soon as Discord is back in reach.

Run from the repository root with:  python -m unittest discover -s tests
"""

import asyncio
import unittest
from unittest import mock

import aiohttp
from aiohttp import web
from discord.backoff import ExponentialBackoff
from discord.gateway import DiscordWebSocket

import harness as h

casy = h.load_bot()
ANSWERS = casy.answers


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
            # What it asks when it is not connected.
            mock.patch.object(casy, "answers", self.answers),
        ]
        for patcher in self.patches:
            patcher.start()

    async def asyncTearDown(self):
        for patcher in self.patches:
            patcher.stop()
        await self.runner.cleanup()

    async def answers(self, url: str) -> bool:
        return await ANSWERS(url) if url == casy.HEALTHCHECK_URL else True

    def connect(self) -> DiscordWebSocket:
        """discord.py's own websocket, its heartbeat answered."""
        ws = DiscordWebSocket(mock.AsyncMock(), loop=mock.Mock())
        ws._keep_alive = mock.Mock(latency=0.05)
        casy.bot.ws = ws
        return ws

    async def test_a_connected_bot_checks_in(self):
        self.connect()
        await casy.watch_connection()
        self.assertEqual(self.check_ins, 1)

    async def test_a_connected_bot_that_has_not_caught_up_does_not(self):
        # A startup or a catch-up that hangs, say.
        self.connect()
        with mock.patch.object(casy, "waiting_messages", []):
            await casy.watch_connection()
        self.assertEqual(self.check_ins, 0)

    async def test_a_bot_yet_to_connect_does_not(self):
        await casy.watch_connection()
        self.assertEqual(self.check_ins, 0)

    async def test_a_bot_whose_connection_is_lost_does_not(self):
        # discord.py closes the websocket and then waits, up to 17 minutes, to open another.
        await self.connect().close(4000)
        await casy.watch_connection()
        self.assertEqual(self.check_ins, 0)

    async def test_an_alert_out_of_reach_does_not_end_the_loop(self):
        self.connect()
        for error in (aiohttp.ClientConnectionError(), TimeoutError()):
            with mock.patch.object(aiohttp.ClientSession, "get", side_effect=error):
                await casy.watch_connection()


class Outage(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.attempts = 0
        self.attempted = asyncio.Event()

        async def from_client(*args, **kwargs):
            self.attempts += 1
            self.attempted.set()
            raise aiohttp.ClientConnectionError("no route")

        for target, name, value in (
            (DiscordWebSocket, "from_client", from_client),
            # What discord.py reaches after ten attempts.
            (ExponentialBackoff, "delay", lambda _: 1000),
            (casy, "discord_reachable", True),
            (casy.bot, "ws", None),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.connecting = asyncio.create_task(casy.bot.connect())
        await asyncio.wait_for(self.attempted.wait(), 5)
        self.attempted.clear()

    async def asyncTearDown(self):
        self.connecting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(self.connecting, 5)

    async def look(self, reachable: bool) -> None:
        with mock.patch.object(casy, "answers", mock.AsyncMock(return_value=reachable)):
            await casy.watch_connection()
        await asyncio.sleep(0.05)

    async def test_the_bot_connects_once_discord_is_back_in_reach(self):
        await self.look(False)
        self.assertEqual(self.attempts, 1)
        await self.look(True)
        self.assertEqual(
            self.attempts, 2, "The bot sat out the wait, up to 17 minutes."
        )
        await self.look(True)
        self.assertEqual(self.attempts, 2)

    async def test_a_discord_in_reach_that_takes_no_connection_is_not_hurried(self):
        await self.look(True)
        await self.look(True)
        self.assertEqual(self.attempts, 1)


if __name__ == "__main__":
    unittest.main()
