"""
Credibility: what a message earns its author, live and in the catch-up after a start.

Run from the repository root with:  python -m unittest discover -s tests
"""

import datetime
import fractions
import unittest

import discord

import harness as h

casy = h.load_bot()
F = fractions.Fraction


class Credibility(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.world = h.BotWorld(casy)
        self.alice = self.world.member("alice")
        await self.world.start()

    async def asyncTearDown(self):
        self.world.stop()

    async def test_an_edited_message_counts_when_it_was_sent(self):
        t0 = discord.utils.utcnow() - datetime.timedelta(days=1)
        ch = self.world.channel
        # Read back in the order of creation, as process_messages_in_order does.
        for message in (
            h.FakeMessage(
                self.alice, ch, t0, edited_at=t0 + datetime.timedelta(hours=3)
            ),
            h.FakeMessage(self.alice, ch, t0 + datetime.timedelta(seconds=10)),
            h.FakeMessage(self.alice, ch, t0 + datetime.timedelta(minutes=7)),
        ):
            await casy.on_message(message, True)
        credibility = F(self.world.entry(self.alice)["credibility"])
        self.assertGreaterEqual(credibility, 0, "Credibility went negative.")

    async def test_justices_list_earns_no_justice_credibility(self):
        first = h.FakeMember(self.world.guild, "first justice")
        listing = h.FakeMessage(
            self.world.bot_user, self.world.channel, discord.utils.utcnow()
        )
        listing.content = f"1. {first.mention}\n"
        listing.raw_mentions = [first.id]
        listing.mentions = [first]
        await casy.on_message(listing)
        self.assertNotIn(
            str(first.id),
            self.world.data()[str(self.world.guild.id)],
            "The justices list was credited to the first justice as if they had voted.",
        )

    async def test_the_catch_up_resumes_after_the_last_message_sent(self):
        t0 = discord.utils.utcnow() - datetime.timedelta(days=1)
        edited = h.FakeMessage(
            self.alice,
            self.world.channel,
            t0,
            edited_at=t0 + datetime.timedelta(hours=3),
        )
        await casy.on_message(edited, True)
        # The bot restarts here (the boot deploy restarts it shortly after every boot). The
        # next catch-up starts after the latest latest_message_time, as on_ready computes it.
        after_time = max(
            e["latest_message_time"]
            for e in self.world.data()[str(self.world.guild.id)].values()
        )
        unread = t0 + datetime.timedelta(minutes=30)
        self.assertLessEqual(
            after_time,
            unread.timestamp(),
            "Messages sent in the 3 hours after the edited one would never be read.",
        )


if __name__ == "__main__":
    unittest.main()
