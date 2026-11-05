"""
The Justice Toolbox: who may use it, the ban and unban quorums, and slowmodes and their resets.

Run from the repository root with:  python -m unittest discover -s tests
"""

import asyncio
import datetime
import fractions
import tempfile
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


class JusticeToolbox(unittest.IsolatedAsyncioTestCase):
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
            mock.patch.object(
                casy.bot, "fetch_user", mock.AsyncMock(return_value=self.banned)
            ),
            mock.patch.object(casy.bot._connection, "user", self.bot_user),
        ]
        for p in self.patches:
            p.start()

    async def asyncTearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def justices_channel(self, *messages):
        category = h.types.SimpleNamespace(name="Information", text_channels=[])
        justices = h.FakeChannel(self.guild, "justices")
        justices.messages = list(messages)
        category.text_channels.append(justices)
        self.guild.categories.append(category)

    async def request_unban(self, justice):
        modal = casy.RequestBanModal(ban_bool=False)
        h.set_text(modal.target, str(self.banned.id))
        h.set_text(modal.reason, "y" * 60)
        interaction = h.FakeInteraction(justice, self.guild, self.channel)
        # As discord.py runs a submitted modal: its interaction_check, then on_submit.
        await modal._scheduled_task(interaction, [], {})
        return interaction

    def justice(self, name="justice"):
        member = h.FakeMember(self.guild, name)
        member.roles.append(self.guild.role("Justice"))
        return member

    async def test_an_unban_needs_two_thirds_of_the_justices_listed(self):
        justice = self.justice()
        # An admin posted a note under the list of five justices.
        self.justices_channel(
            h.types.SimpleNamespace(
                author=self.bot_user, raw_mentions=[justice.id, 2, 3, 4, 5]
            ),
            h.types.SimpleNamespace(author=h.FakeUser("admin"), raw_mentions=[]),
        )
        self.assertEqual(
            await casy.get_justice_ids(self.guild),
            [justice.id, 2, 3, 4, 5],
            "A note posted under the list hides the justices.",
        )
        await self.request_unban(justice)
        self.assertEqual(
            self.guild.unbanned,
            [],
            "A single justice's request unbanned the user; 2/3 of the justices are required.",
        )

    async def test_no_unban_without_justices(self):
        # Nobody qualified as a justice, yet someone holds the role (given by hand, or kept
        # in a toolbox opened before they lost it).
        self.justices_channel(
            h.types.SimpleNamespace(author=self.bot_user, raw_mentions=[])
        )
        await self.request_unban(self.justice())
        self.assertEqual(
            self.guild.unbanned, [], "With no justices, one request unbanned the user."
        )

    async def test_a_former_justice_cannot_set_a_slowmode(self):
        former = h.FakeMember(self.guild, "former justice")  # Justice role taken away
        modal = casy.SetSlowmodeModal()
        h.set_text(modal.length, "21600")
        interaction = h.FakeInteraction(former, self.guild, self.channel)
        await modal._scheduled_task(interaction, [], {})
        self.assertEqual(
            self.channel.edits,
            [],
            "Someone without the Justice role set a 6-hour slowmode through a toolbox "
            "opened while they were a justice.",
        )
        self.assertIn("must be a Justice", interaction.response.messages[0][0])

    async def test_former_justice_cannot_use_the_toolbox_buttons(self):
        former = h.FakeMember(self.guild, "former justice")
        for view in (casy.JusticeToolboxView(), casy.BanUnbanView()):
            for item in view.children:
                interaction = h.FakeInteraction(former, self.guild, self.channel)
                interaction.data = {"values": ["ban"]}
                await view._scheduled_task(item, interaction)
                self.assertEqual(
                    interaction.response.modals, [], f"{item} opened a form."
                )
                self.assertEqual(len(interaction.response.messages), 1)
                self.assertIn("must be a Justice", interaction.response.messages[0][0])


class SlowmodeResets(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        h.fresh_async_state(casy)
        self.bot_user = h.FakeUser("Casy", bot=True)
        self.guild = h.make_guild(casy, self.bot_user)
        self.channel = h.FakeChannel(self.guild)
        self.guild.text_channels.append(self.channel)
        self.justice = h.FakeMember(self.guild, "justice")
        self.justice.roles.append(self.guild.role("Justice"))
        self.patch = mock.patch.object(casy.bot._connection, "user", self.bot_user)
        self.patch.start()

    async def asyncTearDown(self):
        self.patch.stop()

    async def set_slowmode(self, length, reset_minutes):
        modal = casy.SetSlowmodeModal()
        h.set_text(modal.length, str(length))
        h.set_text(modal.reset_time, str(reset_minutes))
        await modal._scheduled_task(
            h.FakeInteraction(self.justice, self.guild, self.channel), [], {}
        )

    async def test_reset_runs(self):
        await self.set_slowmode(60, 0.001)
        self.assertEqual([e["slowmode_delay"] for e in self.channel.edits], [60, 0])

    async def test_reset_leaves_a_slowmode_set_since_alone(self):
        due = asyncio.Event()

        async def sleep_until(when):
            await due.wait()

        with mock.patch.object(casy.discord.utils, "sleep_until", sleep_until):
            task = asyncio.create_task(self.set_slowmode(60, 10))
            await asyncio.sleep(0)
            await self.channel.edit(slowmode_delay=120, reason="a moderator's")
            self.guild.audit_entries[-1].user = h.FakeUser("moderator")
            due.set()
            await task
        self.assertEqual(
            [e["slowmode_delay"] for e in self.channel.edits],
            [60, 120],
            "The reset cleared a slowmode a moderator set after it.",
        )

    async def test_setting_the_slowmode_a_channel_has_records_no_reset(self):
        self.channel.slowmode_delay = 60  # a moderator's
        await self.set_slowmode(60, 0.001)
        self.assertEqual(
            self.channel.edits, [], "Nothing keeps the reset, which never runs."
        )

    async def test_reset_runs_without_the_audit_log(self):
        async def refused(**kwargs):
            raise discord.Forbidden(
                h.types.SimpleNamespace(status=403, reason="Forbidden"),
                "Missing Access",
            )
            yield

        self.guild.audit_logs = refused
        await self.set_slowmode(60, 0.001)
        self.assertEqual([e["slowmode_delay"] for e in self.channel.edits], [60, 0])

    async def test_reset_outlasts_a_restart(self):
        # Set before a restart, due while the bot was down.
        due = discord.utils.utcnow().replace(microsecond=0) - datetime.timedelta(
            minutes=1
        )
        self.guild.audit_entries.append(
            h.FakeSlowmodeEntry(
                self.channel,
                self.guild.me,
                60,
                f'{casy.SLOWMODE_RESET_NOTE}{due.isoformat()}; set by user 1 ("x") via Justice Toolbox',
            )
        )
        await casy.resume_slowmode_resets(self.guild)
        await asyncio.gather(*casy.slowmode_resets)
        self.assertEqual(
            [e["slowmode_delay"] for e in self.channel.edits],
            [0],
            "A reset due while the bot was down never ran.",
        )

    async def test_resumed_reset_leaves_a_slowmode_set_since_alone(self):
        due = discord.utils.utcnow().replace(microsecond=0) - datetime.timedelta(
            minutes=1
        )
        self.guild.audit_entries.append(
            h.FakeSlowmodeEntry(
                self.channel,
                self.guild.me,
                60,
                f'{casy.SLOWMODE_RESET_NOTE}{due.isoformat()}; set by user 1 ("x") via Justice Toolbox',
            )
        )
        self.guild.audit_entries.append(
            h.FakeSlowmodeEntry(self.channel, h.FakeUser("moderator"), 120)
        )
        await casy.resume_slowmode_resets(self.guild)
        await asyncio.gather(*casy.slowmode_resets)
        self.assertEqual(self.channel.edits, [])


class SlowmodeAboveLimit(unittest.IsolatedAsyncioTestCase):
    async def test_a_slowmode_over_discords_limit_is_refused_with_a_reply(self):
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
