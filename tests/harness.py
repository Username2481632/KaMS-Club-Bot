"""
A harness for the tests: it imports src/bot.py without connecting to Discord, points the files the
bot keeps at a temporary directory, and fakes the Discord objects the tests use, as far as they
use them.
"""

import asyncio
import datetime
import importlib.util
import itertools
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

import discord
from discord.ext import commands

REPO = Path(__file__).resolve().parent.parent
_ids = itertools.count(1_000_000_000_000_000)


def new_id() -> int:
    return next(_ids)


async def nothing() -> None:
    pass


_module = None


def load_bot():
    """
    Import src/bot.py once per process. Importing it runs bot.run(TOKEN), so Bot.run is
    replaced by a no-op for the import. The import also changes the working directory to src/,
    which is put back.
    """
    global _module
    if _module is not None:
        return _module
    cwd = os.getcwd()
    spec = importlib.util.spec_from_file_location("casy_bot", REPO / "src" / "bot.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["casy_bot"] = module
    with mock.patch.object(commands.Bot, "run", lambda *a, **k: None):
        spec.loader.exec_module(module)
    os.chdir(cwd)
    _module = module
    return module


def use_store(
    casy, directory: str, data: dict, ban_requests: dict | None = None
) -> None:
    """
    Point the bot's files at `directory` and write them as --init would leave them.
    `data` is {guild_id: {member_id: MemberEntry}}.
    """
    casy.DATA_FILE = os.path.join(directory, "data.json")
    casy.BAN_REQUESTS_FILE = os.path.join(directory, "ban_requests.json")
    casy.CONFIG_FILE = os.path.join(directory, "config.json")
    casy.CONFIG_DRAFT_FILE = os.path.join(directory, "config.draft.json")
    casy.DATA_BACKUP_DIRECTORY = os.path.join(directory, "data_backup")
    casy.fingerprints.clear()
    casy.write_store(
        casy.DATA_FILE,
        json.dumps(
            {
                str(g): {str(m): e.to_dict() for m, e in members.items()}
                for g, members in data.items()
            },
            indent=2,
        ),
    )
    casy.write_store(casy.BAN_REQUESTS_FILE, json.dumps(ban_requests or {}))
    casy.fingerprints.clear()


def fresh_async_state(casy) -> None:
    """Give each test its own locks and event: asyncio primitives bind to one event loop."""
    casy.data_lock = asyncio.Lock()
    casy.catch_up_lock = asyncio.Lock()
    casy.ban_requests_lock = asyncio.Lock()
    casy.shutdown_event = asyncio.Event()


class FakeRole:
    def __init__(self, name: str, role_id: int | None = None):
        self.id = role_id or new_id()
        self.name = name
        self.mention = f"<@&{self.id}>"

    def __repr__(self):
        return f"FakeRole({self.name!r})"


class FakeUser:
    """A Discord user who is not (or not seen as) a member of a guild."""

    def __init__(
        self, name: str = "user", user_id: int | None = None, bot: bool = False
    ):
        self.id = user_id or new_id()
        self.name = name
        self.display_name = name
        self.bot = bot
        self.mention = f"<@{self.id}>"
        self.sent: list[str] = []

    async def send(self, content=None, **kwargs):
        self.sent.append(content)


class FakeMember(FakeUser):
    def __init__(self, guild: "FakeGuild", name: str = "member", **kwargs):
        super().__init__(name, **kwargs)
        self.guild = guild
        self.roles: list[FakeRole] = [guild.default_role]
        self.timed_out_until: datetime.datetime | None = None
        self.joined_at = discord.utils.utcnow() - datetime.timedelta(days=30)
        self.nick = None
        self.timeouts: list = []
        guild.members.append(self)

    async def add_roles(self, *roles, reason=None):
        self.roles.extend(r for r in roles if r not in self.roles)

    async def remove_roles(self, *roles, reason=None):
        self.roles = [r for r in self.roles if r not in roles]

    async def timeout(self, until, *, reason=None):
        self.timeouts.append(until)
        self.timed_out_until = None if until is None else discord.utils.utcnow() + until

    async def edit(self, **kwargs):
        pass


class FakeAuditEntry:
    def __init__(self, target, user, after_until):
        self.target = target
        self.user = user
        self.before = types.SimpleNamespace(timed_out_until=None)
        self.after = types.SimpleNamespace(timed_out_until=after_until)


class FakeSlowmodeEntry:
    """The audit log entry of a change to a channel's slowmode."""

    def __init__(self, target, user, delay, reason=None):
        self.target = target
        self.user = user
        self.reason = reason
        self.before = types.SimpleNamespace()
        self.after = types.SimpleNamespace(slowmode_delay=delay)


class FakeBan:
    def __init__(self, user):
        self.user = user


class FakeChannel:
    def __init__(self, guild: "FakeGuild", name: str = "general"):
        self.id = new_id()
        self.name = name
        self.guild = guild
        self.category_id = None
        self.mention = f"<#{self.id}>"
        self.slowmode_delay = 0
        self.last_message_id = None
        self.sent: list[tuple[str, dict]] = []
        self.edits: list[dict] = []
        self.messages: list = []

    async def send(self, content=None, **kwargs):
        self.sent.append((content, kwargs))

    async def edit(self, **kwargs):
        self.edits.append(kwargs)
        if (
            "slowmode_delay" in kwargs
            and kwargs["slowmode_delay"] != self.slowmode_delay
        ):
            # Discord records a change, and nothing for a slowmode set to what it was.
            self.slowmode_delay = kwargs["slowmode_delay"]
            self.guild.audit_entries.append(
                FakeSlowmodeEntry(
                    self, self.guild.me, kwargs["slowmode_delay"], kwargs.get("reason")
                )
            )

    def permissions_for(self, _who):
        return types.SimpleNamespace(send_messages=True)

    async def history(self, limit=100, **kwargs):
        for message in list(reversed(self.messages))[:limit]:
            yield message


class FakeGuild:
    def __init__(self, name: str = "KaMS Club"):
        self.id = new_id()
        self.name = name
        self.default_role = FakeRole("@everyone", self.id)
        self.roles: list[FakeRole] = [
            self.default_role,
            FakeRole("Justice"),
            FakeRole("Respectful :)"),
            FakeRole("Disrespectful :("),
        ]
        self.members: list[FakeMember] = []
        self.categories: list = []
        self.text_channels: list = []
        self.channels: list = []
        self.threads: list = []
        self.audit_entries: list[FakeAuditEntry] = []
        self.banned: list[FakeBan] = []
        self.unavailable = False
        self.chunked = True
        self.chunk_calls = 0
        self.unbanned: list = []
        self.ban_calls: list = []
        self.me = None  # set by make_guild

    def get_member(self, member_id):
        return next((m for m in self.members if m.id == member_id), None)

    async def chunk(self):
        self.chunk_calls += 1
        self.chunked = True
        return self.members

    def get_channel_or_thread(self, channel_id):
        return next((c for c in self.text_channels if c.id == channel_id), None)

    def get_role(self, role_id):
        return next((r for r in self.roles if r.id == role_id), None)

    def role(self, name):
        return next(r for r in self.roles if r.name == name)

    async def audit_logs(self, **kwargs):
        for entry in reversed(self.audit_entries):
            yield entry

    async def bans(self, **kwargs):
        for ban in self.banned:
            yield ban

    async def unban(self, user, *, reason=None):
        self.unbanned.append(user.id)

    async def ban(self, user, *, reason=None):
        self.ban_calls.append(user.id)

    async def create_role(self, name, **kwargs):
        role = FakeRole(name)
        self.roles.append(role)
        return role


class FakeResponse:
    def __init__(self):
        self.messages: list[tuple[str, dict]] = []
        self.edits: list[dict] = []
        self.modals: list = []

    async def send_message(self, content=None, **kwargs):
        self.messages.append((content, kwargs))

    async def edit_message(self, **kwargs):
        self.edits.append(kwargs)

    async def send_modal(self, modal):
        self.modals.append(modal)


class FakeInteraction:
    def __init__(self, user, guild, channel):
        self.user = user
        self.guild = guild
        self.channel = channel
        self.response = FakeResponse()


def make_guild(casy, bot_user: FakeUser) -> FakeGuild:
    guild = FakeGuild()
    guild.me = FakeMember(guild, "Casy", user_id=bot_user.id, bot=True)
    return guild


def set_text(text_input: discord.ui.TextInput, value: str) -> None:
    """What Discord fills in when the member submits a modal."""
    text_input._value = value


def default_config() -> dict:
    return {
        "welcome_dm": "",
        "purge_polls": False,
        "logger": {"enabled": False, "channel_name": "logger"},
        "required_roles": [],
    }


class BotWorld:
    """
    The bot with its files in a temporary directory and one fake guild, started by running
    its real on_ready, so that the slash commands it defines there can be called.
    """

    def __init__(self, casy, data_overrides: dict | None = None):
        self.casy = casy
        self.tmp = tempfile.TemporaryDirectory()
        self.bot_user = FakeUser("Casy", bot=True)
        self.guild = make_guild(casy, self.bot_user)
        self.channel = FakeChannel(self.guild)
        self.guild.text_channels.append(self.channel)
        self.data_overrides = data_overrides or {}
        self.config = default_config()
        self.last_day_change = datetime.date.today()
        self._patches: list = []

    def member(self, name: str, **entry) -> FakeMember:
        member = FakeMember(self.guild, name)
        self.data_overrides[member.id] = entry
        return member

    def write_files(self) -> None:
        casy = self.casy
        entries = {}
        for member in self.guild.members:
            entries[member.id] = casy.MemberEntry(
                **self.data_overrides.get(member.id, {})
            )
        use_store(casy, self.tmp.name, {self.guild.id: entries})
        with open(casy.CONFIG_FILE, "w") as file:
            json.dump({str(self.guild.id): self.config}, file)
        # Today's day change has run, unless a test says otherwise.
        os.makedirs(casy.DATA_BACKUP_DIRECTORY, exist_ok=True)
        snapshot = f"{self.last_day_change.isoformat()}_00-00-00.json"
        open(os.path.join(casy.DATA_BACKUP_DIRECTORY, snapshot), "w").close()

    async def start(self, sync_error: Exception | None = None, on_sync=None) -> None:
        """Run the bot's on_ready against the fake guild; on_sync runs as the sync goes out."""
        casy = self.casy
        self.write_files()
        fresh_async_state(casy)
        casy.started = False
        casy.startup_failed = False
        casy.waiting_messages = []
        casy.GUILDS.clear()
        casy.bot.tree.clear_commands(guild=self.guild)
        casy.bot._connection.user = self.bot_user

        async def sync(guild=None):
            if on_sync is not None:
                on_sync()
            if sync_error is not None:
                raise sync_error
            return casy.bot.tree.get_commands(guild=guild)

        for target, name, value in (
            (
                casy.bot,
                "get_guild",
                lambda gid: self.guild if gid == self.guild.id else None,
            ),
            (casy.bot.tree, "sync", sync),
            (casy, "update_bot_nickname", mock.AsyncMock()),
            (casy, "shutdown", mock.AsyncMock()),
            (casy.day_change, "start", mock.Mock()),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self._patches.append(patcher)
        await casy.on_ready()

    def command(self, name: str):
        return self.casy.bot.tree.get_command(name, guild=self.guild).callback

    def data(self) -> dict:
        self.casy.fingerprints.clear()
        return self.casy.json.loads(open(self.casy.DATA_FILE).read())

    def entry(self, member) -> dict:
        return self.data()[str(self.guild.id)][str(member.id)]

    def stop(self) -> None:
        for patcher in reversed(self._patches):
            patcher.stop()
        self._patches.clear()
        self.casy.bot.tree.clear_commands(guild=self.guild)
        self.casy.waiting_messages = []
        self.tmp.cleanup()


class FakeMessage:
    def __init__(self, author, channel, created_at, edited_at=None):
        self.id = new_id()
        self.author = author
        self.channel = channel
        self.guild = channel.guild
        self.created_at = created_at
        self.edited_at = edited_at
        self.raw_mentions: list[int] = []
        self.mentions: list = []
        self.content = "hi"
