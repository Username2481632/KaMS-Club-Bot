"""
Reproductions for the review in reviews/2026-11-05-bot.md. Each test states what the bot should
do and fails on the code as reviewed; the test name matches the finding it reproduces.

Run with:  python -m unittest discover -s tests -v
"""

import asyncio
import datetime
import fractions
import json
import os
import tempfile
import threading
import unittest
from unittest import mock

import discord

import review_harness as h

casy = h.load_bot()
F = fractions.Fraction


# ---------------------------------------------------------------------------------------------
# Files the bot keeps
# ---------------------------------------------------------------------------------------------


class CrashBetweenRenames(unittest.TestCase):
    """Finding: a crash between the two renames of a save stops the bot from starting."""

    def test_crash_between_data_and_fingerprint_rename_leaves_bot_unstartable(self):
        with tempfile.TemporaryDirectory() as tmp:
            h.use_store(casy, tmp, {1: {}})
            real_replace = os.replace
            calls = []

            def replace_then_lose_power(src, dst):
                calls.append(dst)
                if len(calls) == 2:
                    # The Pi loses power (or the process is killed) after data.json was
                    # replaced and before data.json.sha256 was.
                    raise OSError("power cut")
                real_replace(src, dst)

            with mock.patch("os.replace", replace_then_lose_power):
                with self.assertRaises(OSError):
                    casy.write_store(
                        casy.DATA_FILE, json.dumps({"1": {}, "2": {}}, indent=2)
                    )
            self.assertEqual(calls[0], casy.DATA_FILE)

            casy.fingerprints.clear()  # the bot starts again
            try:
                casy.read_store(casy.DATA_FILE)
            except casy.DataIntegrityError as e:
                self.fail(
                    "After a crash mid-save the bot refuses its own data and will not "
                    f"start until someone runs --init: {e}"
                )


class BanRequestsUnlocked(unittest.IsolatedAsyncioTestCase):
    """Finding: ban requests are read, changed and written without any lock."""

    def setUp(self):
        h.fresh_async_state(casy)
        self.tmp = tempfile.TemporaryDirectory()
        self.guild = h.FakeGuild()
        h.use_store(casy, self.tmp.name, {self.guild.id: {}})
        self.target = h.FakeUser("target")
        self.patches = [
            mock.patch.object(casy.bot, "fetch_user", mock.AsyncMock(return_value=self.target)),
            mock.patch.object(casy, "shutdown", mock.AsyncMock()),
            mock.patch.object(casy, "get_justice_ids", mock.AsyncMock(return_value=[])),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def modal(self):
        modal = casy.RequestBanModal(ban_bool=True)
        h.set_text(modal.target, str(self.target.id))
        h.set_text(modal.reason, "x" * 60)
        return modal

    async def test_two_concurrent_ban_requests_lose_one(self):
        justice_a = h.FakeMember(self.guild, "A")
        justice_b = h.FakeMember(self.guild, "B")
        channel = h.FakeChannel(self.guild)
        real_to_thread = asyncio.to_thread
        a_writing = asyncio.Event()
        release_a = asyncio.Event()
        first = []

        async def to_thread(func, *args):
            # A's write is slow (an fsync on the SD card); B's is not.
            if not first:
                first.append(True)
                a_writing.set()
                await release_a.wait()
            return await real_to_thread(func, *args)

        with mock.patch("asyncio.to_thread", to_thread):
            task_a = asyncio.create_task(
                self.modal().on_submit(h.FakeInteraction(justice_a, self.guild, channel))
            )
            await a_writing.wait()
            await self.modal().on_submit(h.FakeInteraction(justice_b, self.guild, channel))
            release_a.set()
            await task_a

        casy.fingerprints.clear()
        saved = casy.read_ban_requests()[self.guild.id][self.target.id]
        self.assertEqual(
            {justice_a.id, justice_b.id},
            set(saved),
            "Both justices were told their ban request was submitted; one was lost.",
        )

    async def test_read_during_a_save_stops_the_bot(self):
        real_write_files = casy.write_files
        replaced = threading.Event()
        release = threading.Event()

        def slow_write_files(contents):
            real_write_files(contents)
            # The worker thread is between replacing the files and recording the new
            # fingerprint when the event loop next reads.
            replaced.set()
            release.wait(5)

        with mock.patch.object(casy, "write_files", slow_write_files):
            save = asyncio.create_task(casy.save_ban_requests({self.guild.id: {1: {2: {}}}}))
            await asyncio.to_thread(replaced.wait, 5)
            try:
                casy.read_ban_requests()
            except casy.DataIntegrityError as e:
                self.fail(f"A justice opening the toolbox during a save shut the bot down: {e}")
            finally:
                release.set()
                await save


# ---------------------------------------------------------------------------------------------
# Startup, catch-up and restart
# ---------------------------------------------------------------------------------------------


class OnReadyFailure(unittest.IsolatedAsyncioTestCase):
    """Finding: one exception in on_ready leaves the bot running but deaf, for good."""

    async def asyncSetUp(self):
        self.world = h.BotWorld(casy)
        self.alice = self.world.member("alice")

    async def asyncTearDown(self):
        self.world.stop()

    async def test_failed_command_sync_leaves_messages_ignored(self):
        error = discord.HTTPException(
            h.types.SimpleNamespace(status=503, reason="Service Unavailable"), "busy"
        )
        with self.assertRaises(discord.HTTPException):
            await self.world.start(sync_error=error)
        now = discord.utils.utcnow()
        await casy.on_message(h.FakeMessage(self.alice, self.world.channel, now))
        self.assertFalse(casy.shutdown_event.is_set())
        self.assertAlmostEqual(
            self.world.entry(self.alice)["latest_message_time"],
            now.timestamp(),
            msg="The bot is still running (systemd sees nothing wrong) but ignores every "
            "message until someone restarts it.",
        )

    async def test_second_on_ready_after_failure_cannot_recover(self):
        error = discord.HTTPException(
            h.types.SimpleNamespace(status=503, reason="Service Unavailable"), "busy"
        )
        with self.assertRaises(discord.HTTPException):
            await self.world.start(sync_error=error)
        # discord.py fires on_ready again after a fresh IDENTIFY (a reconnect that could not
        # RESUME). The sync now works, but the commands are already registered.
        with mock.patch.object(
            casy.bot.tree,
            "sync",
            mock.AsyncMock(side_effect=lambda guild=None: casy.bot.tree.get_commands(guild=guild)),
        ):
            try:
                await casy.on_ready()
            except discord.app_commands.CommandAlreadyRegistered as e:
                self.fail(f"The bot cannot finish starting on a later on_ready: {e!r}")
        self.assertTrue(casy.is_initialized)


class CatchUpUsesEditTime(unittest.IsolatedAsyncioTestCase):
    """Finding: catch-up orders by creation time but records the edit time."""

    async def asyncSetUp(self):
        self.world = h.BotWorld(casy)
        self.alice = self.world.member("alice")
        await self.world.start()

    async def asyncTearDown(self):
        self.world.stop()

    async def test_edited_message_makes_credibility_negative(self):
        t0 = discord.utils.utcnow() - datetime.timedelta(days=1)
        ch = self.world.channel
        # Read back in the order of creation, as process_messages_in_order does.
        for message in (
            h.FakeMessage(self.alice, ch, t0, edited_at=t0 + datetime.timedelta(hours=3)),
            h.FakeMessage(self.alice, ch, t0 + datetime.timedelta(seconds=10)),
            h.FakeMessage(self.alice, ch, t0 + datetime.timedelta(minutes=7)),
        ):
            await casy.on_message(message, True)
        credibility = F(self.world.entry(self.alice)["credibility"])
        self.assertGreaterEqual(credibility, 0, "Credibility went negative.")

    async def test_edited_message_moves_restart_point_past_unread_messages(self):
        t0 = discord.utils.utcnow() - datetime.timedelta(days=1)
        edited = h.FakeMessage(
            self.alice, self.world.channel, t0, edited_at=t0 + datetime.timedelta(hours=3)
        )
        await casy.on_message(edited, True)
        # The bot restarts here (the boot deploy restarts it shortly after every boot). The
        # next catch-up starts after the latest latest_message_time, as on_ready computes it.
        after_time = max(
            e["latest_message_time"] for e in self.world.data()[str(self.world.guild.id)].values()
        )
        unread = t0 + datetime.timedelta(minutes=30)
        self.assertLessEqual(
            after_time,
            unread.timestamp(),
            "Messages sent in the 3 hours after the edited one would never be read.",
        )


# ---------------------------------------------------------------------------------------------
# Votes and timeouts
# ---------------------------------------------------------------------------------------------


class VoteWorld(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.world = h.BotWorld(casy)
        self.voter = self.world.member("voter", credibility=F(1))

    async def asyncTearDown(self):
        self.world.stop()

    async def vote(self, target, severity, reason="because", hidden=True):
        interaction = h.FakeInteraction(self.voter, self.world.guild, self.world.channel)
        await self.world.command("vote")(interaction, target, severity, reason, hidden)
        return interaction


class DownvoteShortensTimeout(VoteWorld):
    async def test_downvote_cuts_a_multi_day_timeout_to_minutes(self):
        # A well-respected member (deep score 3) was voted down to a shallow score of -3:
        # the bot timed them out for about 3.6 days (score -3 + min(3, 1/2) = -2.5). That
        # night the day change folded the shallow score into the deep one (3 - 3 = 0) and
        # divided it by four (-3/4). This is the state the next day.
        target = self.world.member("target", shallow_score=F(-3, 4), deep_score=F(0))
        await self.world.start()
        target.timed_out_until = discord.utils.utcnow() + datetime.timedelta(days=2, hours=14)
        self.world.guild.audit_entries.append(
            h.FakeAuditEntry(target, self.world.guild.me, target.timed_out_until)
        )
        await self.vote(target, -0.01)
        for duration in target.timeouts:
            self.assertGreaterEqual(
                duration,
                datetime.timedelta(days=2),
                f"A downvote shortened the target's timeout to {duration}.",
            )


class SelfVote(VoteWorld):
    async def test_member_can_upvote_themselves(self):
        await self.world.start()
        await self.vote(self.voter, 1.0)
        self.assertEqual(
            F(self.world.entry(self.voter)["shallow_score"]),
            0,
            "A member raised their own respect score (the road to Justice).",
        )


class RepeatedVotes(VoteWorld):
    async def test_one_member_can_time_anyone_out_for_a_week(self):
        target = self.world.member("target")
        await self.world.start()
        for _ in range(7):
            await self.vote(target, -1.0)
        shallow = F(self.world.entry(target)["shallow_score"])
        opinion = F(self.world.entry(self.voter)["opinions"][str(target.id)])
        self.assertEqual(opinion, -1, "the voter's opinion stays capped at -1")
        self.assertGreaterEqual(
            shallow,
            -1,
            f"One member with an opinion of -1 moved the target's score to {float(shallow)}; "
            f"the bot timed them out for {target.timeouts[-1]}.",
        )


class VoteMentions(VoteWorld):
    async def test_vote_reason_can_ping_everyone(self):
        target = self.world.member("target")
        await self.world.start()
        await self.vote(target, 0.5, reason="@everyone <@&123> look", hidden=False)
        content, kwargs = self.world.channel.sent[-1]
        self.assertIn("@everyone", content)
        allowed = kwargs.get("allowed_mentions") or casy.bot.allowed_mentions
        self.assertIsNotNone(
            allowed,
            "The announcement is sent with no allowed_mentions: Discord pings whatever the "
            "reason mentions that the bot is allowed to ping, including @everyone.",
        )
        self.assertFalse(allowed.everyone)
        self.assertFalse(allowed.roles)


# ---------------------------------------------------------------------------------------------
# Justice toolbox
# ---------------------------------------------------------------------------------------------


class Toolbox(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        h.fresh_async_state(casy)
        self.tmp = tempfile.TemporaryDirectory()
        self.bot_user = h.FakeUser("Casy", bot=True)
        self.guild = h.make_guild(casy, self.bot_user)
        self.channel = h.FakeChannel(self.guild)
        h.use_store(casy, self.tmp.name, {self.guild.id: {}})
        self.banned = h.FakeUser("banned")
        self.guild.banned.append(h.FakeBan(self.banned))
        self.patches = [
            mock.patch.object(casy.bot, "fetch_user", mock.AsyncMock(return_value=self.banned)),
            mock.patch.object(casy.bot._connection, "user", self.bot_user),
        ]
        for p in self.patches:
            p.start()

    async def asyncTearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    async def test_one_justice_unbans_alone_when_justice_list_is_unreadable(self):
        justice = h.FakeMember(self.guild, "justice")
        justice.roles.append(self.guild.role("Justice"))
        # #justices exists, but its latest message is not the bot's (an admin posted a note
        # under the list), so get_justice_ids returns [].
        category = h.types.SimpleNamespace(name="Information", text_channels=[])
        justices = h.FakeChannel(self.guild, "justices")
        justices.messages = [
            h.types.SimpleNamespace(author=self.bot_user, raw_mentions=[1, 2, 3, 4, 5]),
            h.types.SimpleNamespace(author=h.FakeUser("admin"), raw_mentions=[]),
        ]
        category.text_channels.append(justices)
        self.guild.categories.append(category)
        self.assertEqual(await casy.get_justice_ids(self.guild), [])

        modal = casy.RequestBanModal(ban_bool=False)
        h.set_text(modal.target, str(self.banned.id))
        h.set_text(modal.reason, "y" * 60)
        await modal.on_submit(h.FakeInteraction(justice, self.guild, self.channel))
        self.assertEqual(
            self.guild.unbanned,
            [],
            "A single justice's request unbanned the user; 2/3 of the justices are required.",
        )

    async def test_former_justice_keeps_slowmode_powers(self):
        former = h.FakeMember(self.guild, "former justice")  # Justice role taken away
        modal = casy.SetSlowmodeModal()
        h.set_text(modal.length, "21600")
        await modal.on_submit(h.FakeInteraction(former, self.guild, self.channel))
        self.assertEqual(
            self.channel.edits,
            [],
            "Someone without the Justice role set a 6-hour slowmode through a toolbox "
            "opened while they were a justice.",
        )


if __name__ == "__main__":
    unittest.main()
