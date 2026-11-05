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

    async def test_a_second_session_during_startup_leaves_it_to_finish(self):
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
            try:
                await casy.on_ready()
            except discord.app_commands.CommandAlreadyRegistered as e:
                self.fail(f"A second on_ready started the bot over: {e!r}")
            caught_up.set()
            await first
        self.assertTrue(casy.is_initialized)
        self.assertFalse(casy.startup_failed)
        await casy.on_ready()  # and once it has started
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
        # cache and builds new Guild objects; the bot's on_ready returns at once.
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

    async def test_a_day_change_already_run_today_does_not_run_again(self):
        updated = mock.AsyncMock()
        with mock.patch.object(casy, "_day_change_for_guild", updated):
            await self.world.start()
        updated.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
