"""
Stopping the bot: how soon a SIGTERM ends it, and what it waits for first.

Run from the repository root with:  python -m unittest discover -s tests
"""

import asyncio
import os
import signal
import threading
import time
import unittest
from unittest import mock

import harness as h

casy = h.load_bot()


class Sigterm(unittest.TestCase):
    def setUp(self):
        h.fresh_async_state(casy)

    def tearDown(self):
        casy.bot.clear()

    def run_until_sigterm(self, connect) -> float:
        """
        Run the bot with `connect` for its connection to Discord, and send it a SIGTERM half a
        second in.
        :return: How long the bot then took to end, in seconds.
        """

        async def login(token):
            await casy.bot.setup_hook()

        sent = []

        def stop():
            sent.append(time.monotonic())
            os.kill(os.getpid(), signal.SIGTERM)

        # The signal goes to the main thread, as systemd's does.
        timer = threading.Timer(0.5, stop)
        with (
            mock.patch.object(casy.bot, "login", login),
            mock.patch.object(casy.bot, "connect", connect),
            mock.patch.object(casy.watch_connection, "start", mock.Mock()),
        ):
            timer.start()
            try:
                casy.bot.run("token", log_handler=None)
            except asyncio.CancelledError:
                pass
        return time.monotonic() - sent[0]

    def test_an_idle_bot_stops_at_once(self):
        # Nothing arrives and no timer runs out for ten seconds, as between two heartbeats or
        # two attempts to reconnect.
        async def connect(reconnect=True):
            await asyncio.sleep(10)

        self.assertLess(
            self.run_until_sigterm(connect),
            2,
            "The bot sat out its wait before stopping; systemd kills it after 90 s.",
        )

    def test_a_stop_waits_for_the_data_in_use(self):
        released = []

        async def use_data():
            async with casy.data_lock:
                await asyncio.sleep(1)
                released.append(True)

        async def connect(reconnect=True):
            task = asyncio.create_task(use_data())
            await asyncio.sleep(10)
            await task

        self.assertLess(self.run_until_sigterm(connect), 3)
        self.assertTrue(released, "The stop cut off a change to the data halfway.")


if __name__ == "__main__":
    unittest.main()
