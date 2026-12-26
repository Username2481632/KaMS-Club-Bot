"""
The files the bot keeps: a save cut short, a change made by something else, and requests made at
the same time.

Run from the repository root with:  python -m unittest discover -s tests
"""

import asyncio
import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import harness as h

casy = h.load_bot()


class Saves(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        h.fresh_async_state(casy)
        self.tmp = tempfile.TemporaryDirectory()
        h.use_store(casy, self.tmp.name, {1: {}})
        self.saved = casy.read_store(casy.DATA_FILE)
        self.new = json.dumps({"1": {}, "2": {}}, indent=2)

    def tearDown(self):
        self.tmp.cleanup()

    def read_at_the_next_start(self) -> str:
        casy.fingerprints.clear()
        return casy.read_store(casy.DATA_FILE)

    def test_a_save_cut_short_anywhere_leaves_a_file_the_bot_starts_on(self):
        steps = []  # every fsync and rename of a save, in order
        fsync, replace = os.fsync, os.replace

        def run(cut: int | None, after: bool):
            """Save, with the process gone before or after the step numbered `cut`."""
            steps.clear()

            def step(call, *args):
                steps.append(call.__name__)
                if len(steps) - 1 == cut and not after:
                    raise KeyboardInterrupt
                call(*args)
                if len(steps) - 1 == cut:
                    raise KeyboardInterrupt

            with (
                mock.patch.object(os, "fsync", lambda *args: step(fsync, *args)),
                mock.patch.object(os, "replace", lambda *args: step(replace, *args)),
            ):
                casy.write_store(casy.DATA_FILE, self.new)

        run(None, False)
        for cut in range(len(steps)):
            for after in (False, True):
                with self.subTest(cut=cut, after=after):
                    casy.write_store(casy.DATA_FILE, self.saved)
                    with self.assertRaises(KeyboardInterrupt):
                        run(cut, after)
                    left = self.read_at_the_next_start()
                    self.assertIn(left, (self.saved, self.new))
                    casy.write_store(casy.DATA_FILE, self.new)  # and saves on
                    self.assertEqual(self.read_at_the_next_start(), self.new)

    def test_a_copy_with_its_fingerprints_is_taken(self):
        # To another machine or card, say.
        copy = os.path.join(self.tmp.name, "copy.json")
        for suffix in ("", ".sha256"):
            shutil.copyfile(casy.DATA_FILE + suffix, copy + suffix)
        self.assertEqual(casy.read_store(copy), self.saved)

    def test_an_older_save_is_refused(self):
        with open(casy.DATA_FILE) as file:
            older = file.read()
        casy.write_store(casy.DATA_FILE, self.new)
        casy.write_store(casy.DATA_FILE, self.new + "\n")
        with open(casy.DATA_FILE, "w") as file:
            file.write(older)
        with self.assertRaises(casy.DataIntegrityError):
            self.read_at_the_next_start()

    def test_a_file_changed_while_the_bot_is_stopped_is_refused(self):
        with open(casy.DATA_FILE, "w") as file:
            file.write(self.new)
        with self.assertRaises(casy.DataIntegrityError):
            self.read_at_the_next_start()

    async def test_init_accepts_a_changed_file(self):
        with open(casy.CONFIG_FILE, "w") as file:
            json.dump({"1": h.default_config()}, file)
        with open(casy.DATA_FILE, "w") as file:
            file.write(self.new)
        self.assertTrue(await casy.set_up())
        self.assertEqual(self.read_at_the_next_start(), self.new)


class BanRequests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        h.fresh_async_state(casy)
        self.tmp = tempfile.TemporaryDirectory()
        self.guild = h.FakeGuild()
        h.use_store(casy, self.tmp.name, {self.guild.id: {}})
        self.target = h.FakeUser("target")
        self.patches = [
            mock.patch.object(
                casy.bot, "fetch_user", mock.AsyncMock(return_value=self.target)
            ),
            mock.patch.object(casy, "shutdown", mock.AsyncMock()),
            mock.patch.object(casy, "get_justice_ids", mock.AsyncMock(return_value=[])),
        ]
        for patcher in self.patches:
            patcher.start()

    def tearDown(self):
        for patcher in self.patches:
            patcher.stop()
        self.tmp.cleanup()

    def interaction(self, name: str) -> h.FakeInteraction:
        return h.FakeInteraction(
            h.FakeMember(self.guild, name), self.guild, h.FakeChannel(self.guild)
        )

    def submit(self, interaction) -> asyncio.Task:
        modal = casy.RequestBanModal(ban_bool=True)
        h.set_text(modal.target, str(self.target.id))
        h.set_text(modal.reason, "x" * 60)
        return asyncio.create_task(modal.on_submit(interaction))

    async def test_two_justices_requesting_at_once_are_both_counted(self):
        first, second = self.interaction("A"), self.interaction("B")
        await asyncio.wait_for(
            asyncio.gather(self.submit(first), self.submit(second)), 10
        )
        casy.fingerprints.clear()
        self.assertEqual(
            set(casy.read_ban_requests()[self.guild.id][self.target.id]),
            {first.user.id, second.user.id},
            "Both justices were told their ban request was submitted; one was lost.",
        )

    async def test_opening_the_requests_during_a_save_waits_for_it(self):
        write_file = casy.write_file
        replaced, release = threading.Event(), threading.Event()

        def slow_write_file(*args):
            write_file(*args)
            # The worker thread has replaced the file and not yet taken note of it.
            replaced.set()
            release.wait(5)

        select = casy.BanUnbanSelect()
        select._values = ["cancel"]
        opened = self.interaction("B")
        with mock.patch.object(casy, "write_file", slow_write_file):
            save = self.submit(self.interaction("A"))
            await asyncio.to_thread(replaced.wait, 5)
            opening = asyncio.create_task(select.callback(opened))
            await asyncio.sleep(0.1)
            release.set()
            await asyncio.wait_for(asyncio.gather(save, opening), 10)
        self.assertFalse(
            casy.shutdown_event.is_set(),
            "A justice opening the toolbox during a save shut the bot down.",
        )
        self.assertEqual(len(opened.response.messages), 1)


if __name__ == "__main__":
    unittest.main()
