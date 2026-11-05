"""
Reproductions for the review in reviews/2026-11-05-bot.md: restarts, reconnects, the nightly
update, and handlers that fail for good. Each test fails on the code as reviewed.

Run with:  python -m unittest discover -s tests -v
"""

import datetime
import fractions
import types
import unittest
from unittest import mock

import discord

import review_harness as h

casy = h.load_bot()
F = fractions.Fraction


def http_error(status, text="error"):
    return discord.HTTPException(types.SimpleNamespace(status=status, reason=text), text)


class World(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.world = h.BotWorld(casy)

    async def asyncTearDown(self):
        self.world.stop()


class DayChangeLosesRecordsOnFailure(World):
    async def test_timeout_applied_but_suspended_timeout_never_saved(self):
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
            await casy._day_change_for_guild(self.world.guild)  # day_change logs and moves on

        self.assertEqual(len(first.timeouts), 1, "first was timed out and DMed")
        self.assertIsNotNone(
            self.world.entry(first)["suspended_timeout"],
            "first is timed out for 2 days for missing roles, but the record that lets "
            "on_member_update lift it when they pick their roles was thrown away.",
        )


class RolesPickedWhileDown(World):
    async def test_role_timeout_not_lifted_after_restart(self):
        role = h.FakeRole("Grade")
        self.world.guild.roles.append(role)
        self.world.config["required_roles"] = [[role.id]]
        member = self.world.member("member", suspended_timeout=0.0)
        # The bot gave the member a 2-day role timeout; while the bot was down (a reboot) the
        # member picked their role, so no on_member_update reaches the bot.
        member.roles.append(role)
        member.timed_out_until = discord.utils.utcnow() + datetime.timedelta(days=1)
        self.world.guild.audit_entries.append(
            h.FakeAuditEntry(member, self.world.guild.me, member.timed_out_until)
        )
        await self.world.start()
        self.assertIn(
            None,
            member.timeouts,
            "The member has every required role but stays timed out for another day.",
        )
        self.assertIsNone(self.world.entry(member)["suspended_timeout"])


class StaleGuildsAfterReconnect(World):
    async def test_nightly_update_uses_guild_objects_from_first_login(self):
        await self.world.start()
        # A reconnect that cannot RESUME logs in afresh: discord.py's parse_ready clears its
        # cache and builds new Guild objects; the bot's on_ready returns at once.
        rebuilt = h.FakeGuild()
        rebuilt.id = self.world.guild.id
        with mock.patch.object(casy.bot, "get_guild", lambda gid: rebuilt):
            await casy.on_ready()
            self.assertIs(
                casy.guild_objects[0],
                casy.bot.get_guild(self.world.guild.id),
                "day_change keeps working from the Guild object of the first login, which "
                "discord.py no longer updates.",
            )


class LiveMessagesDuringCatchUp(World):
    async def test_message_sent_during_catch_up_is_never_counted(self):
        alice = self.world.member("alice")
        live = h.FakeMessage(alice, self.world.channel, discord.utils.utcnow())

        async def catch_up(generators):
            # discord.py dispatches live events while on_ready is still catching up.
            await casy.on_message(live)

        with mock.patch.object(casy, "process_messages_in_order", catch_up):
            await self.world.start()
        self.assertAlmostEqual(
            self.world.entry(alice)["latest_message_time"],
            live.created_at.timestamp(),
            msg="A message posted during catch-up is dropped, and the next catch-up starts "
            "after it.",
        )


class SlowmodeAboveLimit(unittest.IsolatedAsyncioTestCase):
    async def test_slowmode_above_discord_limit_fails_without_reply(self):
        guild = h.FakeGuild()
        channel = h.FakeChannel(guild)

        async def refuse(**kwargs):
            raise http_error(400, "Bad Request")

        channel.edit = refuse
        modal = casy.SetSlowmodeModal()
        h.set_text(modal.length, "30000")
        interaction = h.FakeInteraction(h.FakeMember(guild, "justice"), guild, channel)
        try:
            await modal.on_submit(interaction)
        except discord.HTTPException:
            pass
        self.assertTrue(
            interaction.response.edits,
            "A length above 21600 s gets 'interaction failed' instead of an explanation.",
        )


if __name__ == "__main__":
    unittest.main()
