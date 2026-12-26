"""
Starting the bot, a new gateway session, and the day change: when it runs and what it records.

Run from the repository root with:  python -m unittest discover -s tests
"""

import asyncio
import datetime
import fractions
import os
import unittest
from unittest import mock

import discord

import harness as h

casy = h.load_bot()
F = fractions.Fraction
MESSAGE_GENERATOR = casy.message_generator


def http_error(status, text="error"):
    return discord.HTTPException(
        h.types.SimpleNamespace(status=status, reason=text), text
    )


class Startup(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.world = h.BotWorld(casy)
        self.alice = self.world.member("alice")

    async def asyncTearDown(self):
        self.world.stop()

    async def test_a_failed_startup_stops_the_bot_as_failed(self):
        error = discord.HTTPException(
            h.types.SimpleNamespace(status=503, reason="Service Unavailable"), "busy"
        )
        await self.world.start(sync_error=error)
        self.assertTrue(
            casy.startup_failed and casy.shutdown_event.is_set(),
            "The bot is still running (systemd sees nothing wrong) but ignores every "
            "message until someone restarts it.",
        )
        casy.shutdown.assert_awaited()

    async def test_a_stop_during_startup_is_not_a_failed_startup(self):
        # The deploy's systemctl stop lands while startup syncs the commands: the shutdown
        # closes the connection, and what startup sends next fails.
        await self.world.start(
            sync_error=RuntimeError("Session is closed"),
            on_sync=lambda: casy.shutdown_event.set(),
        )
        self.assertFalse(
            casy.startup_failed, "A stop during startup exits 1 as a failed startup."
        )

    async def test_a_second_session_during_startup_waits_for_it_to_finish(self):
        # discord.py fires on_ready again after a fresh IDENTIFY (a reconnect that could not
        # RESUME), here while the first startup is still catching up.
        catching_up = asyncio.Event()
        caught_up = asyncio.Event()

        async def catch_up(generators):
            catching_up.set()
            await caught_up.wait()

        with mock.patch.object(casy, "process_messages_in_order", catch_up):
            first = asyncio.create_task(self.world.start())
            await catching_up.wait()
            await casy.on_connect()
            second = asyncio.create_task(casy.on_ready())
            await asyncio.sleep(0)
            self.assertFalse(second.done())
            caught_up.set()
            await first
            await (
                second
            )  # starting the bot over would register its commands twice, and fail
        self.assertIsNone(casy.waiting_messages)
        self.assertFalse(casy.startup_failed)


class World(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.world = h.BotWorld(casy)

    async def asyncTearDown(self):
        self.world.stop()


class DayChangeRecords(World):
    async def test_a_role_timeout_is_recorded_when_a_later_one_fails(self):
        role = h.FakeRole("Grade")
        self.world.guild.roles.append(role)
        self.world.config["required_roles"] = [[role.id]]
        first = self.world.member("first")
        second = self.world.member("second")
        await self.world.start()

        async def timeout_fails(until, *, reason=None):
            raise http_error(500, "Internal Server Error")

        second.timeout = timeout_fails
        with self.assertRaises(discord.HTTPException):
            await casy._day_change_for_guild(
                self.world.guild
            )  # day_change logs and moves on

        self.assertEqual(len(first.timeouts), 1, "first was timed out and DMed")
        self.assertIsNotNone(
            self.world.entry(first)["suspended_timeout"],
            "first is timed out for 2 days for missing roles, but the record that lets "
            "on_member_update lift it when they pick their roles was thrown away.",
        )


class NewSession(World):
    async def test_the_day_change_uses_the_guilds_of_the_current_session(self):
        await self.world.start()
        # A reconnect that cannot RESUME logs in afresh: discord.py's parse_ready clears its
        # cache and builds new Guild objects.
        rebuilt = h.FakeGuild()
        rebuilt.id = self.world.guild.id
        # The next midnight.
        for snapshot in os.listdir(casy.DATA_BACKUP_DIRECTORY):
            os.remove(os.path.join(casy.DATA_BACKUP_DIRECTORY, snapshot))
        updated = mock.AsyncMock()
        with (
            mock.patch.object(casy.bot, "get_guild", lambda gid: rebuilt),
            mock.patch.object(casy, "_day_change_for_guild", updated),
        ):
            await casy.on_ready()
            await casy.day_change()
        updated.assert_awaited_once_with(rebuilt)


class MissedMessages(World):
    """
    What members send while the bot is away counts once it is back, each message once and in the
    order sent, wherever the connection or the bot stops on the way.
    """

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.alice = self.world.member("alice")
        self.bob = self.world.member("bob")
        self.sent = discord.utils.utcnow().replace(microsecond=0)
        self.first = self.channel()
        self.second = self.channel()
        self.counted = []
        count = casy.on_message

        async def on_message(message, override=False):
            before = self.latest(message.author)
            await count(message, override)
            if self.latest(message.author) != before:
                self.counted.append(message)

        for name, value in (
            ("on_message", on_message),
            ("collect_generators", self.collect),
            ("message_generator", self.read),
        ):
            patcher = mock.patch.object(casy, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # discord.py waits between attempts.
        patcher = mock.patch.object(casy.ExponentialBackoff, "delay", lambda _: 0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def channel(self) -> h.FakeChannel:
        channel = h.FakeChannel(self.world.guild)
        channel.while_read = {}  # what happens once a message has been read from it
        self.world.guild.channels.append(channel)
        return channel

    def collect(self, channel, after, before, processed):
        return [casy.message_generator(channel, after, before)]

    async def read(self, channel, after, before):
        """As Discord answers: what the channel holds when it is read, within the bounds."""
        await channel.while_read.pop(None, h.nothing)()
        for message in sorted(channel.messages, key=lambda m: m.created_at):
            if (
                message.created_at.replace(tzinfo=None) > after
                and message.id < before.id
            ):
                yield message
                await channel.while_read.pop(message, h.nothing)()

    def message(self, minutes: float, channel=None, author=None) -> h.FakeMessage:
        """A message sent, whether or not the bot is there to receive it."""
        channel = channel or self.first
        message = h.FakeMessage(
            author or self.alice,
            channel,
            self.sent + datetime.timedelta(minutes=minutes),
        )
        message.id = discord.utils.time_snowflake(message.created_at)
        channel.messages.append(message)
        channel.last_message_id = message.id
        return message

    def latest(self, author) -> float:
        return self.world.entry(author)["latest_message_time"]

    async def start_again(self) -> None:
        with mock.patch.object(self.world, "write_files", lambda: None):
            await self.world.start()

    async def test_a_message_sent_during_the_catch_up_counts(self):
        read = self.message(0)
        live = []

        async def arrive():
            # discord.py dispatches live events while on_ready is still catching up.
            live.append(self.message(1))
            await casy.on_message(live[0])

        self.first.while_read[read] = arrive
        await self.world.start()
        self.assertEqual(
            self.counted,
            [read, *live],
            "A message posted during catch-up is dropped, and the next catch-up starts after it.",
        )
        self.assertIsNone(casy.waiting_messages)

    async def test_a_message_read_and_received_counts_once(self):
        both = self.message(10)

        async def arrive():
            await casy.on_message(both)

        self.first.while_read[None] = arrive
        await self.world.start()
        self.assertEqual(self.counted, [both])
        entry = self.world.entry(self.alice)
        self.assertEqual(entry["conversation_start_time"], both.created_at.timestamp())

    async def test_an_older_message_moves_nothing_back(self):
        await self.world.start()
        await casy.on_message(self.message(10))
        entry = self.world.entry(self.alice)
        await casy.on_message(self.message(0))
        self.assertEqual(self.world.entry(self.alice), entry)

    async def test_a_new_session_catches_up_on_what_the_last_one_missed(self):
        await self.world.start()
        before = self.message(0)
        await casy.on_message(before)
        newcomer = h.FakeMember(self.world.guild, "newcomer")
        missed = self.message(20)
        await casy.on_connect()
        live = self.message(40)
        await casy.on_message(live)  # sent once connected, before the session is ready
        await casy.on_ready()
        self.assertEqual(self.counted, [before, missed, live])
        self.assertIn(str(newcomer.id), self.world.data()[str(self.world.guild.id)])
        self.assertIsNone(casy.waiting_messages)

    async def test_messages_count_in_order_when_a_session_begins_during_a_catch_up(
        self,
    ):
        await self.world.start()
        read = self.message(0, self.second)
        during = []

        async def drop():
            # The first channel has been read by now.
            during.append(self.message(20, author=self.bob))
            during.append(self.message(21, self.second))
            await casy.on_connect()
            during.append(self.message(22))
            await casy.on_message(during[2])

        self.second.while_read[read] = drop
        await casy.on_connect()
        await casy.on_ready()
        self.assertEqual(self.counted, [read])
        self.assertIsNotNone(casy.waiting_messages)
        await casy.on_ready()
        self.assertEqual(self.counted, [read, *during])
        self.assertIsNone(casy.waiting_messages)

    async def test_a_session_replaced_before_its_turn_leaves_the_catch_up_to_the_next(
        self,
    ):
        await self.world.start()
        missed = self.message(0)
        await casy.on_connect()
        async with casy.catch_up_lock:
            replaced = asyncio.create_task(casy.on_ready())
            await asyncio.sleep(0)
            await casy.on_connect()  # its guilds are yet to load
        await replaced
        self.assertEqual(self.counted, [])
        self.assertIsNotNone(casy.waiting_messages)
        await casy.on_ready()
        self.assertEqual(self.counted, [missed])

    async def test_the_catch_up_waits_for_a_guild_that_is_unavailable(self):
        # Discord calls a session ready without the guilds an outage of its own has taken down.
        await self.world.start()
        missed = self.message(0)
        guild = self.world.guild
        with (
            mock.patch.dict(casy.bot._connection._guilds, {guild.id: guild}),
            mock.patch.object(casy.bot, "loop", asyncio.get_running_loop()),
        ):
            guild.unavailable = True
            self.world.guild.channels.remove(self.first)
            await casy.on_connect()
            ready = asyncio.create_task(casy.on_ready())
            await asyncio.sleep(0.05)
            self.assertIsNotNone(casy.waiting_messages)
            guild.unavailable = False
            self.world.guild.channels.append(self.first)
            casy.bot.dispatch("guild_available", guild)
            await asyncio.wait_for(ready, 5)
        self.assertEqual(self.counted, [missed])
        self.assertIsNone(casy.waiting_messages)

    async def test_a_stop_during_a_catch_up_hides_nothing_from_the_next(self):
        read = self.message(0, self.second)
        during = []

        async def stop():
            during.append(self.message(1, author=self.bob))
            await casy.on_message(during[0])
            during.append(self.message(2, self.second))
            casy.shutdown_event.set()

        self.second.while_read[read] = stop
        await self.world.start()
        await self.start_again()
        self.assertEqual(self.counted, [read, *during])

    async def test_a_catch_up_goes_on_once_discord_answers_again(self):
        read, unread = self.message(0), self.message(1, author=self.bob)
        later = self.message(2, self.second)

        async def cut_off():
            raise ConnectionResetError(104, "Connection reset by peer")

        self.first.while_read[read] = cut_off
        await self.world.start()
        self.assertEqual(
            self.counted,
            [read, unread, later],
            "Counting on past the failure hides what it kept from being read.",
        )
        self.assertFalse(casy.startup_failed)

    async def test_a_channel_discord_refuses_does_not_hold_up_the_rest(self):
        read = self.message(0)
        refused = self.channel()

        async def history(**kwargs):
            raise discord.NotFound(
                h.types.SimpleNamespace(status=404, reason="Not Found"), "gone"
            )
            yield

        refused.history = history

        def generate(channel, after, before):
            read = MESSAGE_GENERATOR if channel is refused else self.read
            return read(channel, after, before)

        with mock.patch.object(casy, "message_generator", generate):
            await self.world.start()
        self.assertEqual(self.counted, [read])
        self.assertFalse(casy.startup_failed)


class MissedDayChange(World):
    async def test_a_day_change_missed_while_down_runs_at_startup(self):
        self.world.last_day_change = datetime.date.today() - datetime.timedelta(days=1)
        updated = mock.AsyncMock()
        with mock.patch.object(casy, "_day_change_for_guild", updated):
            await self.world.start()
        updated.assert_awaited_once_with(self.world.guild)

    async def test_a_file_that_is_not_a_snapshot_is_not_taken_for_one(self):
        self.world.last_day_change = datetime.date.today() - datetime.timedelta(days=1)
        self.world.write_files()
        with open(f"{casy.DATA_BACKUP_DIRECTORY}/notes.txt", "w"):
            pass
        updated = mock.AsyncMock()
        with (
            mock.patch.object(self.world, "write_files", lambda: None),
            mock.patch.object(casy, "_day_change_for_guild", updated),
        ):
            await self.world.start()
        updated.assert_awaited_once_with(self.world.guild)

    async def test_the_day_change_runs_once_a_day(self):
        self.world.last_day_change = datetime.date.today() - datetime.timedelta(days=1)
        updated = mock.AsyncMock()
        with mock.patch.object(casy, "_day_change_for_guild", updated):
            await self.world.start()
            await casy.day_change()  # midnight's, if startup ran just before it
        updated.assert_awaited_once_with(self.world.guild)

    async def test_a_clock_behind_the_last_day_change_runs_none(self):
        # A Pi without power keeps no time, and comes back on the time it last saved, behind
        # the day change it ran before the cut until network time catches up.
        self.world.last_day_change = datetime.date.today() + datetime.timedelta(days=1)
        updated = mock.AsyncMock()
        with mock.patch.object(casy, "_day_change_for_guild", updated):
            await self.world.start()
        updated.assert_not_awaited()

    async def test_a_guild_still_loading_its_members_is_loaded_first(self):
        self.world.last_day_change = datetime.date.today() - datetime.timedelta(days=1)
        self.world.guild.chunked = False  # a new session, its members still arriving
        updated = mock.AsyncMock()
        with mock.patch.object(casy, "_day_change_for_guild", updated):
            await self.world.start()
        self.assertEqual(self.world.guild.chunk_calls, 1)
        updated.assert_awaited_once_with(self.world.guild)

    async def test_a_session_begun_during_the_day_change_does_not_wait_for_it(self):
        self.world.last_day_change = datetime.date.today() - datetime.timedelta(days=1)
        changing, changed = asyncio.Event(), asyncio.Event()

        async def day_change(guild):
            changing.set()
            await changed.wait()

        with mock.patch.object(casy, "_day_change_for_guild", day_change):
            start = asyncio.create_task(self.world.start())
            await asyncio.wait_for(changing.wait(), 5)
            await casy.on_connect()
            session = asyncio.create_task(casy.on_ready())
            while casy.waiting_messages is not None:
                await asyncio.wait_for(asyncio.sleep(0), 5)
            self.assertIsNone(casy.waiting_messages)
            changed.set()
            await start
            await session

    async def test_a_day_change_already_run_today_does_not_run_again(self):
        updated = mock.AsyncMock()
        with mock.patch.object(casy, "_day_change_for_guild", updated):
            await self.world.start()
        updated.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
