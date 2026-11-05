"""
/vote: what one member's votes do to another's score and timeout, and whom the announcement pings.

Run from the repository root with:  python -m unittest discover -s tests
"""

import datetime
import fractions
import unittest

import discord

import harness as h

casy = h.load_bot()
F = fractions.Fraction


class VoteWorld(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.world = h.BotWorld(casy)
        self.voter = self.world.member("voter", credibility=F(1))

    async def asyncTearDown(self):
        self.world.stop()

    async def vote(self, target, severity, reason="because", hidden=True):
        interaction = h.FakeInteraction(
            self.voter, self.world.guild, self.world.channel
        )
        await self.world.command("vote")(interaction, target, severity, reason, hidden)
        return interaction


class VoteTimeouts(VoteWorld):
    async def test_a_downvote_never_shortens_a_timeout(self):
        # A well-respected member (deep score 3) was voted down to a shallow score of -3:
        # the bot timed them out for about 3.6 days (score -3 + min(3, 1/2) = -2.5). That
        # night the day change folded the shallow score into the deep one (3 - 3 = 0) and
        # divided it by four (-3/4). This is the state the next day.
        target = self.world.member("target", shallow_score=F(-3, 4), deep_score=F(0))
        await self.world.start()
        target.timed_out_until = discord.utils.utcnow() + datetime.timedelta(
            days=2, hours=14
        )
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

    async def test_downvote_cannot_shorten_a_timeout_on_hold(self):
        # The same member, missing a required role: the bot holds their 2.6-day timeout in
        # suspended_timeout while a 2-day role timeout runs.
        target = self.world.member(
            "target",
            shallow_score=F(-3, 4),
            deep_score=F(0),
            suspended_timeout=datetime.timedelta(days=2, hours=14).total_seconds(),
        )
        await self.world.start()
        target.timed_out_until = discord.utils.utcnow() + datetime.timedelta(days=2)
        await self.vote(target, -0.01)
        self.assertEqual(
            self.world.entry(target)["suspended_timeout"],
            datetime.timedelta(days=2, hours=14).total_seconds(),
            "A downvote shortened the timeout on hold.",
        )
        self.assertEqual(target.timeouts, [])

    async def test_upvote_lifts_a_timeout_however_high_it_takes_the_score(self):
        # Timed out for a week at a shallow score of -3, the target gets an upvote from a voter
        # credible enough to take the score straight to +2.
        target = self.world.member("target", shallow_score=F(-3))
        self.world.data_overrides[self.voter.id]["credibility"] = F(5)
        await self.world.start()
        target.timed_out_until = discord.utils.utcnow() + datetime.timedelta(days=7)
        self.world.guild.audit_entries.append(
            h.FakeAuditEntry(target, self.world.guild.me, target.timed_out_until)
        )
        await self.vote(target, 1.0)
        self.assertEqual(F(self.world.entry(target)["shallow_score"]), 2)
        self.assertEqual(target.timeouts, [datetime.timedelta()], "The timeout stayed.")


class SelfVote(VoteWorld):
    async def test_a_member_cannot_vote_for_themselves(self):
        await self.world.start()
        interaction = await self.vote(self.voter, 1.0)
        self.assertEqual(
            F(self.world.entry(self.voter)["shallow_score"]),
            0,
            "A member raised their own respect score (the road to Justice).",
        )
        self.assertEqual(self.world.entry(self.voter)["opinions"], {})
        self.assertEqual(
            interaction.response.messages,
            [("You cannot vote for yourself.", {"ephemeral": True})],
        )


class RepeatedVotes(VoteWorld):
    async def test_repeated_votes_count_only_up_to_the_opinion(self):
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
            f"the bot timed them out for {target.timeouts}.",
        )

    async def test_repeated_partial_votes_count_up_to_the_opinion(self):
        target = self.world.member("target")
        await self.world.start()
        for _ in range(5):
            await self.vote(target, -0.4)
        self.assertEqual(
            F(self.world.entry(self.voter)["opinions"][str(target.id)]), -1
        )
        self.assertEqual(
            F(self.world.entry(target)["shallow_score"]),
            -1,
            "Five votes of -0.4 moved the score past the voter's opinion of -1.",
        )

    async def test_a_vote_at_the_maximum_severity_is_refused(self):
        target = self.world.member("target")
        await self.world.start()
        await self.vote(target, -1.0)
        interaction = await self.vote(target, -1.0, hidden=False)
        self.assertEqual(F(self.world.entry(target)["shallow_score"]), -1)
        self.assertEqual(
            self.world.channel.sent, [], "A vote that changed nothing was announced."
        )
        self.assertIn("already -1", interaction.response.messages[0][0])


class VoteMentions(VoteWorld):
    async def test_an_announcement_pings_only_the_voter_and_the_target(self):
        target = self.world.member("target")
        await self.world.start()
        await self.vote(target, 0.5, reason="@everyone <@&123> look", hidden=False)
        content, kwargs = self.world.channel.sent[-1]
        self.assertIn("@everyone", content)
        self.assertIsNotNone(
            casy.bot.allowed_mentions,
            "The bot sends with no allowed_mentions: Discord pings whatever a message "
            "mentions that the bot is allowed to ping, including @everyone.",
        )
        # What discord.py sends: the bot's allowed_mentions overridden by the message's.
        allowed = casy.bot.allowed_mentions.merge(
            kwargs.get("allowed_mentions", discord.AllowedMentions())
        )
        self.assertFalse(allowed.everyone)
        self.assertFalse(allowed.roles)
        self.assertEqual(
            {user.id for user in allowed.users},
            {self.voter.id, target.id},
            "The announcement pings someone other than the voter and the target.",
        )


if __name__ == "__main__":
    unittest.main()
