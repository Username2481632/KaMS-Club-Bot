"""
This bot is designed to manage the KaMS Club Discord server. It assigns roles to members based on their behavior and the roles they have. It also allows members to vote on other members with a severity ranging from -1 to 1. The bot will
automatically time out members with low respect scores and notify them if they have been timed out for more than a certain amount of time. The bot also assigns the Justice role to the top five members with the highest respect scores.

Due to a Discord limitation, you must restrict the /justice_toolbox command visibility to the Justice role manually. To do this, go to server settings -> integrations -> click on "KaMS Club" (manage).

Generating Discord OAuth2 Link:
- Scopes: applications.commands, bot
- Bot Permissions:
  - General: View Audit Log, Manage Roles, Manage Channels, Ban Members, Change Nickname, Moderate Members
  - Text: Send Messages, Send Messages in Threads, Manage Messages, Read Message History
  - Voice: None required.

View Channels is left out on purpose. The bot sees what @everyone sees, so a server grants it access to a restricted channel the same way it grants a member, and the bot permits itself explicitly on the channels it creates for itself.

Setting the bot up:
- Put its token in a .env file next to src/: DISCORD_BOT_TOKEN=<token>
- To be told when it is off Discord, create a check on healthchecks.io that expects a ping every minute and add its address to the same file: HEALTHCHECK_URL=<address>. The bot pings it while it is connected and has caught up on what it missed.
- Once the bot is in its servers, run `python src/bot.py --init`. It writes config.draft.json, listing every server the bot is in with each setting left null. Set them all (an empty welcome_dm sends no welcome), remove any server the bot should not serve, and run --init again, as often as it takes. When every setting is set, it creates data.json and ban_requests.json, each with its fingerprint in a .sha256 file beside it, and turns the draft into config.json.
- The settings, for each server:
  - welcome_dm: the message the bot DMs each member who joins; "" sends none.
  - purge_polls: whether the nightly update deletes everything in #polls that is not a poll, a pinned message or a message starting with "[POLL]".
  - logger: enabled and channel_name. When enabled, the nightly update deletes from that channel Elara's logs of the bot renewing its missing-roles timeouts.
  - required_roles: groups of role IDs. A member without a role from every group is timed out until they pick their roles; [] requires none.
- Then run the bot without arguments. It runs only with all of these files in place and as it left them: a file that goes missing or changes stops it, rather than being started over or used unseen. To change one by hand, stop the bot, make the change, and run --init to accept it.
"""

import asyncio
import datetime
import fractions
import hashlib
import heapq
import json
import logging
import math
import os
import shutil
import signal
import socket
import sys
import time
import typing
from typing import AsyncGenerator, Callable

import aiohttp
import discord
import numpy
from discord.backoff import ExponentialBackoff
from discord.ext import commands, tasks
from dotenv import load_dotenv
from scipy.interpolate import interp1d

# -----------------------------------------------------------------------------
# Initialization
# -----------------------------------------------------------------------------
# Set the timezone to UTC
os.environ["TZ"] = "UTC"
time.tzset()
# Ensure working directory is the same as the script's directory. This is crucial for relative paths to work correctly.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------------
CONFIG_FILE: str = "../config.json"
CONFIG_DRAFT_FILE: str = "../config.draft.json"
DATA_FILE: str = "../data.json"
DATA_BACKUP_DIRECTORY: str = "../data_backup"
# A snapshot of the data is named for the time the day change took it.
SNAPSHOT_NAME_FORMAT: str = "%Y-%m-%d_%H-%M-%S.json"
BAN_REQUESTS_FILE: str = "../ban_requests.json"
JUSTICE_COUNT: int = 5
JUSTICE_CHANNEL_NAME: str = "justices"
JUSTICE_CHANNEL_CATEGORY: str = "Information"
RESPECTFUL_ROLE_NAME: str = "Respectful :)"
DISRESPECTFUL_ROLE_NAME: str = "Disrespectful :("
TIMEOUT_THRESHOLD: float = (
    -0.3
)  # If a member's shallow score falls below this value, member gets timed out
TIMEOUT_NOTIFICATION_THRESHOLD: datetime.timedelta = datetime.timedelta(
    minutes=0.5
)  # If a member gets timed out for more than this, member gets notified
TIMEOUT_DURATION_OUTLINE: dict[float, float] = {
    1.0: 0.0,
    0.0: 0.0,
    TIMEOUT_THRESHOLD: TIMEOUT_NOTIFICATION_THRESHOLD.total_seconds() / 60.0,
    -1.0: 20.0,
    -2.0: 300.0,
    -3.0: 10080.0,
    -4.0: 10080.0,
}  # Score: Timeout duration (minutes)
MISSING_ROLE_MESSAGE: Callable[[bool, str], str] = lambda timed_out, server_name: (
    f"Hi there. It seems like you're missing some roles in **{server_name}**, which is why {"you've been temporarily timed out" if not timed_out else 'your disrespect timeout has been put on hold and will stop decreasing'}. No worries, "
    f"though! To {'regain access to the server' if not timed_out else "keep serving your existing timeout until it's done"}, just visit the <id:customize> tab to assign yourself the necessary roles. If you have any "
    f"questions or need assistance, feel free to reach out to a moderator. We're here to help!"
)


def ROLE_RESTORATION_MESSAGE(server_name: str) -> str:
    return f"Thanks for acquiring the necessary roles in **{server_name}**. Your timeout has been removed; welcome back!"


def TIMEOUT_RESUME_MESSAGE(
    server_name: str, remaining_timeout: datetime.timedelta
) -> str:
    hours: float = math.ceil(remaining_timeout.seconds / 360.0) / 10.0
    return f"Your role timeout in **{server_name}** has been removed, but you still have an earlier timeout of {f'{remaining_timeout.days} day{"" if remaining_timeout.days == 1 else "s"} and ' if remaining_timeout.days > 0 else ''}{hours} hour{'' if hours == 1 else 's'} to serve."


LOGGING_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
MISSING_ROLE_TIMEOUT_DURATION: datetime.timedelta = datetime.timedelta(days=2)
JUSTICE_DEEP_SCORE_REQUIREMENT: fractions.Fraction = fractions.Fraction(3, 2)
DAY_CHANGE_TIME: datetime.time = datetime.time(hour=0, minute=0, second=0)
JUSTICE_ROLE_NAME = "Justice"
ERROR_SYMBOL = ":x:"
SUCCESS_SYMBOL = ":white_check_mark:"
ELARA_LOGGER_ID: int = 1274076825009655863
ROLE_TIMEOUT_REASON: str = "Missing required roles."
CREDIBILITY_RATIO: fractions.Fraction = fractions.Fraction(
    1, 2**15
)  # Credibility earned per second of conversation
CREDIBILITY_DECAY: int = 10  # Seconds-worth of credibility lost per day
CREDIBILITY_EARNING_EXCLUSION_CHANNELS: list[int] = [
    1201374063810064484,
    1217615412146077806,
    1263269073538515005,
    1217278514298884176,
]
SEVERITY_DISPLAY_PRECISION: int = 4  # Number of decimal places to display for severity
MAX_SLOWMODE_DELAY: int = 21600  # Discord's longest slowmode, in seconds
AUDIT_LOG_RETENTION: datetime.timedelta = datetime.timedelta(
    days=45
)  # How long Discord keeps an audit log entry, where a slowmode's reset is recorded
# How a request to Discord fails when Discord cannot be reached or cannot answer
CONNECTION_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    aiohttp.ClientError,
    discord.DiscordServerError,
)
# Opens the audit log reason of a slowmode the bot is to reset
SLOWMODE_RESET_NOTE: str = "Reset due at "

# Record start time
start_time: float = time.time()

# Started with --init, the bot writes or completes the files it keeps instead of running.
SETTING_UP: bool = "--init" in sys.argv
setup_complete: bool = False
# discord.py fires on_ready at every new gateway session: the bot starts at the first, and
# catches up at the others.
started: bool = False
startup_failed: bool = False

# Load environment variables from .env file
load_dotenv()

# Load the token from an environment variable
TOKEN = os.getenv("DISCORD_BOT_TOKEN")
# The address of the down alert, if there is one
HEALTHCHECK_URL: str | None = os.getenv("HEALTHCHECK_URL")


# -----------------------------------------------------------------------------
# Types
# -----------------------------------------------------------------------------
class LoggerConfig:
    """
    Class to represent the configuration of a logger.
    """

    def __init__(self, enabled: bool = False, channel_name: str = "logger") -> None:
        self.enabled = enabled
        self.channel_name = channel_name

    def to_dict(self) -> dict:
        """
        Convert the logger config to a dictionary.
        :return:
        """
        return {"enabled": self.enabled, "channel_name": self.channel_name}

    @classmethod
    def from_dict(cls, param):
        """
        Create a LoggerConfig from a dictionary.
        :param param:
        :return:
        """
        return cls(
            enabled=param["enabled"],
            channel_name=param["channel_name"],
        )


class GuildConfigDictType(typing.TypedDict):
    """
    TypedDict for the guild configuration.
    """

    welcome_dm: str
    purge_polls: bool
    logger: dict
    required_roles: list[list[int]]


class GuildConfig:
    """
    Class to represent the configuration of a guild.
    """

    def __init__(
        self,
        wd: str = "",
        pp: bool = False,
        lc: LoggerConfig = LoggerConfig(),
        rr: list[list[int]] | None = None,
    ) -> None:
        self.welcome_dm = wd
        self.purge_polls = pp
        self.logger = lc
        self.required_roles = [set(roles) for roles in rr] if rr is not None else []

    def to_dict(self) -> GuildConfigDictType:
        """
        Convert the guild config to a dictionary.
        :return:
        """
        return {
            "welcome_dm": self.welcome_dm,
            "purge_polls": self.purge_polls,
            "logger": self.logger.to_dict(),
            "required_roles": [list(roles) for roles in self.required_roles],
        }

    @classmethod
    def from_dict(cls, param) -> "GuildConfig":
        """
        Create a GuildConfig from a dictionary.
        :param param:
        :return:
        """
        return cls(
            wd=param["welcome_dm"],
            pp=param["purge_polls"],
            lc=LoggerConfig.from_dict(param["logger"]),
            rr=param["required_roles"],
        )


class MemberEntry:
    """
    Class to represent a member entry in the data file.
    """

    def __init__(
        self,
        shallow_score: fractions.Fraction = fractions.Fraction(0),
        deep_score: fractions.Fraction = fractions.Fraction(0),
        credibility: fractions.Fraction = fractions.Fraction(0),
        opinions: dict[int, fractions.Fraction] | None = None,
        latest_message_time: float = discord.utils.DISCORD_EPOCH / 1000,
        conversation_start_time: float = discord.utils.DISCORD_EPOCH / 1000,
        suspended_timeout: float | None = None,
    ) -> None:
        """
        Initialize the member entry.

        :param shallow_score:
        :param deep_score:
        :param credibility:
        :param opinions:
        :param latest_message_time:
        :param conversation_start_time:
        :param suspended_timeout:
        """
        self.shallow_score = shallow_score
        self.deep_score = deep_score
        self.credibility = credibility
        self.opinions = opinions if opinions is not None else {}
        self.latest_message_time = latest_message_time
        self.conversation_start_time = conversation_start_time
        self.suspended_timeout = suspended_timeout

    @classmethod
    def from_dict(cls, data: dict) -> "MemberEntry":
        """
        Create a MemberEntry from a dictionary.

        :param data:
        :return:
        """
        return cls(
            shallow_score=fractions.Fraction(data["shallow_score"]),
            deep_score=fractions.Fraction(data["deep_score"]),
            credibility=fractions.Fraction(data["credibility"]),
            opinions={
                int(k): fractions.Fraction(v) for k, v in data["opinions"].items()
            },
            latest_message_time=data["latest_message_time"],
            conversation_start_time=data["conversation_start_time"],
            suspended_timeout=data["suspended_timeout"],
        )

    def to_dict(self) -> dict:
        """
        Convert the member entry to a dictionary.

        :return:
        """
        return {
            "shallow_score": str(self.shallow_score),
            "deep_score": str(self.deep_score),
            "credibility": str(self.credibility),
            "opinions": {str(k): str(v) for k, v in self.opinions.items()},
            "latest_message_time": self.latest_message_time,
            "conversation_start_time": self.conversation_start_time,
            "suspended_timeout": self.suspended_timeout,
        }


# Define the type for the data structure
ServerDataType = dict[int, MemberEntry]
FullDataType = dict[int, ServerDataType]

GuildsType = dict[int, GuildConfig]

# -----------------------------------------------------------------------------
# Global variables
# -----------------------------------------------------------------------------
intents = discord.Intents.default()
intents.members = True
intents.message_content = True
intents.guilds = True


class ReconnectingBot(commands.Bot):
    """
    A bot that can be told to connect again at once. discord.py waits longer and longer between
    its attempts, up to 17 minutes, and takes no notice of Discord being back in reach.
    """

    connection: asyncio.Timeout | None = None

    async def connect(self, *, reconnect: bool = True) -> None:
        """
        Connect to Discord and stay connected, starting over whenever connect_now asks for it.
        :param reconnect:
        """
        while True:
            try:
                async with asyncio.timeout(None) as self.connection:
                    await super().connect(reconnect=reconnect)
                    return
            except TimeoutError:
                if not self.connection.expired():
                    raise

    def connect_now(self) -> None:
        """
        End the wait for the next attempt to connect.
        """
        self.connection.reschedule(asyncio.get_running_loop().time())


# A message pings only those it names in its allowed_mentions, since some carry what members wrote.
bot = ReconnectingBot(
    command_prefix="",
    intents=intents,
    allowed_mentions=discord.AllowedMentions.none(),
)
# Configure logging, excluding discord logs
logger = logging.getLogger("casy")
logger.setLevel(logging.INFO)
# Create handlers
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
# Create formatters and add it to handlers
formatter = logging.Formatter(LOGGING_FORMAT)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


class GuildLoggerAdapter(logging.LoggerAdapter):
    def log(self, level, msg, *args, **kwargs):
        if not self.isEnabledFor(level):
            return

        # Pop guild_id from kwargs to prevent it from being passed to the final log call
        guild_id = kwargs.pop("guild_id", None)

        # The dot makes this a child of the base logger, so it inherits its handler
        # and level; any other separator gets a parentless logger and no handler.
        target_name = self.logger.name
        if guild_id is not None:
            target_name = f"{self.logger.name}.{guild_id}"

        # Get the target logger and call its log method
        target_logger = logging.getLogger(target_name)
        target_logger.log(level, msg, *args, **kwargs)


logger = GuildLoggerAdapter(logger, {})

# The messages that have arrived since the gateway session began, which wait until the bot has
# caught up on what it missed before it. None once it has: they are then counted as they arrive.
waiting_messages: list[discord.Message] | None = []
# Held while the bot starts or catches up
catch_up_lock = asyncio.Lock()
# Extract x and y coordinates from the dictionary
x_coords: numpy.ndarray = numpy.array(list(TIMEOUT_DURATION_OUTLINE.keys()))
y_coords: numpy.ndarray = numpy.array(list(TIMEOUT_DURATION_OUTLINE.values()))
# Create a linear interpolation function
linear_interp = interp1d(
    x_coords, y_coords, fill_value="extrapolate"
)  # linear interpolation
# Generate points to plot the function
x_values: numpy.ndarray = numpy.linspace(min(x_coords), max(x_coords), 500)
y_values: numpy.ndarray = linear_interp(x_values)
shutdown_event = asyncio.Event()
# Initialize a lock for thread-safe file access
data_lock = asyncio.Lock()
# The ban requests have their own, since a day change holds data_lock for longer than Discord
# waits for the answer to a request
ban_requests_lock = asyncio.Lock()
# The SHA-256 of each file the bot keeps, as it last read or wrote it
fingerprints: dict[str, str] = {}
# The slowmode resets resumed at startup, held until they are done
slowmode_resets: set[asyncio.Task] = set()
# Whether Discord could be reached when that was last looked at
discord_reachable: bool = True
# The task that runs the bot, set once it has logged in
bot_task: asyncio.Task | None = None

# Global guild configurations - will be initialized during bot startup
GUILDS: GuildsType = {}


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


# Function to evaluate the linear interpolation at any given x
def calculate_timeout(x: fractions.Fraction) -> float:
    """
    Calculate the timeout duration based on the shallow score.
    :param x:
    :return:
    """
    return float(linear_interp(float(x)))


async def update_bot_nickname(guild: discord.Guild) -> None:
    """
    Update bot's nickname to match server name if not already correct
    :param guild:
    :return:
    """
    expected_nick = f"{guild.name} Bot"
    if guild.me.nick == expected_nick:
        return

    try:
        await guild.me.edit(nick=expected_nick)
        logger.info(f"Updated nickname to '{expected_nick}'", guild_id=guild.id)
    except discord.Forbidden:
        logger.error("Missing permissions to set nickname", guild_id=guild.id)
    except Exception as e:
        logger.error(f"Error setting nickname: {e}", guild_id=guild.id)


class DataIntegrityError(Exception):
    """
    A file the bot keeps is not what the bot last left in it.
    """


def refuse_data(problem: str) -> typing.NoReturn:
    """
    Stop the bot rather than act on a file that is not the bot's own.
    :param problem:
    """
    logger.error(problem, guild_id=None)
    shutdown_event.set()
    asyncio.get_running_loop().create_task(shutdown())
    raise DataIntegrityError(problem)


def read_store(path: str) -> str:
    """
    Read a file the bot keeps, checking that it is as the bot last saved it.
    :param path:
    :return: The file's contents.
    """
    try:
        with open(path, "rb") as file:
            content: bytes = file.read()
    except FileNotFoundError:
        if path in fingerprints:
            refuse_data(
                f"{path} was removed by something other than the bot while it ran."
            )
        raise
    digest: str = hashlib.sha256(content).hexdigest()
    if path not in fingerprints:
        # Read for the first time since startup, against the fingerprints of the last save.
        with open(f"{path}.sha256") as file:
            if digest not in file.read().split():
                raise DataIntegrityError(
                    f"{path} is not what the bot last saved: it was changed while the bot was not running. If the change is wanted, run `python src/bot.py --init` to accept it."
                )
        fingerprints[path] = digest
    elif digest != fingerprints[path]:
        refuse_data(f"{path} was changed by something other than the bot while it ran.")
    return content.decode("utf-8")


def sync_directory(directory: str) -> None:
    """
    Make the renames in a directory durable.
    :param directory:
    """
    descriptor: int = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_file(path: str, content: str) -> None:
    """
    Replace a file durably: the new file reaches the disk before it replaces the old one, and
    the replacement before this returns.
    :param path:
    :param content:
    """
    with open(f"{path}.tmp", "w", encoding="utf-8") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    os.replace(f"{path}.tmp", path)
    sync_directory(os.path.dirname(path))


def write_store(path: str, content: str) -> None:
    """
    Save a file the bot keeps. Its fingerprint is saved first, beside that of the save it
    replaces, so whichever of the two a power cut leaves is known to be the bot's own.
    :param path:
    :param content:
    """
    digest: str = hashlib.sha256(content.encode("utf-8")).hexdigest()
    known: list[str] = [fingerprints[path]] if path in fingerprints else []
    write_file(f"{path}.sha256", "\n".join(known + [digest]))
    write_file(path, content)
    fingerprints[path] = digest


def dropped_keys(saved: dict, new: dict, where: str = "") -> list[str]:
    """
    The keys of a saved dictionary, at any depth, that a new one no longer has.
    :param saved:
    :param new:
    :param where: The path to these dictionaries, for naming the keys.
    :return:
    """
    dropped: list[str] = []
    for key, value in saved.items():
        if key not in new:
            dropped.append(f"{where}{key}")
        elif isinstance(value, dict) and isinstance(new[key], dict):
            dropped.extend(dropped_keys(value, new[key], f"{where}{key}/"))
    return dropped


def setting_problems(value: typing.Any, default: typing.Any, name: str) -> list[str]:
    """
    How a setting differs from the shape of its default: no value set yet, the wrong type, or
    missing or unknown keys.
    :param value:
    :param default:
    :param name: The setting's name, for the problems.
    :return:
    """
    if value is None:
        return [f"{name} is not set."]
    if type(value) is not type(default):
        return [f"{name} must be {type(default).__name__}, not {type(value).__name__}."]
    if not isinstance(default, dict):
        return []
    return (
        [f"{name} is missing '{key}'." for key in default.keys() - value.keys()]
        + [
            f"{name} has an unknown key '{key}'."
            for key in value.keys() - default.keys()
        ]
        + [
            problem
            for key in default.keys() & value.keys()
            for problem in setting_problems(value[key], default[key], f"{name}.{key}")
        ]
    )


def config_problems(config_data: typing.Any) -> list[str]:
    """
    What a config gets wrong in itself, against the shape of the default guild config. What
    only Discord can tell, such as a guild the bot is not in, is not checked here.
    :param config_data:
    :return: One line per problem, none for a complete config.
    """
    if not isinstance(config_data, dict):
        return ["The config must be an object of guild IDs."]
    problems: list[str] = []
    for g_id_str, g_cfg in config_data.items():
        if not g_id_str.isdecimal():
            problems.append(f"'{g_id_str}' is not a guild ID.")
        problems.extend(setting_problems(g_cfg, GuildConfig().to_dict(), g_id_str))
        if (
            isinstance(g_cfg, dict)
            and isinstance(g_cfg.get("required_roles"), list)
            and not all(
                isinstance(group, list)
                and group
                and all(type(role_id) is int for role_id in group)
                for group in g_cfg["required_roles"]
            )
        ):
            problems.append(
                f"{g_id_str}.required_roles must be a list of non-empty lists of role IDs."
            )
    return problems


def unset(setting: typing.Any) -> typing.Any:
    """
    A setting with everything in it left for whoever sets the bot up to fill in.
    :param setting:
    :return:
    """
    if isinstance(setting, dict):
        return {key: unset(value) for key, value in setting.items()}
    return None


async def load_data() -> FullDataType:
    """
    Load data from the JSON file.
    :return: The data dictionary.
    """
    return {
        int(key1): {
            int(key2): MemberEntry.from_dict(value) for key2, value in subdict.items()
        }
        for key1, subdict in json.loads(read_store(DATA_FILE)).items()
    }


async def save_data(data: FullDataType) -> None:
    """
    Save data to the JSON file.
    :param data: The data dictionary to save.
    """
    json_dict: dict = {
        str(key1): {str(key2): value.to_dict() for key2, value in subdict.items()}
        for key1, subdict in data.items()
    }
    # The bot never removes a guild, a member or an opinion, so a save that would can only be
    # a bug.
    dropped: list[str] = dropped_keys(json.loads(read_store(DATA_FILE)), json_dict)
    if dropped:
        refuse_data(f"Refused to save data that drops {', '.join(dropped)}.")
    await asyncio.to_thread(write_store, DATA_FILE, json.dumps(json_dict, indent=2))


def format_severity(severity: fractions.Fraction) -> str:
    """
    Format the credibility value for display.
    :param severity:
    :return:
    """
    min_value: float = 10**-SEVERITY_DISPLAY_PRECISION
    if 0 < severity < min_value:
        return f"<{min_value}"
    elif -min_value < severity < 0:
        return f"-(<{min_value})"
    elif severity == 0:
        return "0"
    else:
        return (
            str(round(float(severity), SEVERITY_DISPLAY_PRECISION))
            .rstrip("0")
            .rstrip(".")
        )


async def get_justice_role(guild: discord.Guild) -> discord.Role:
    """
    Returns the Justice role in the given guild, creating one if it doesn't exist.

    :param guild: The guild to get the role from.
    :return: The Justice role.
    """
    justice_role: discord.Role | None = discord.utils.get(
        guild.roles, name=JUSTICE_ROLE_NAME
    )
    if not justice_role:
        logger.warning("Justice role missing", guild_id=guild.id)
        justice_role = await guild.create_role(
            name=JUSTICE_ROLE_NAME,
            hoist=True,
            reason="Created by bot to keep track of justices.",
        )
        logger.info(
            f"Created blank justice role (id={justice_role.id})—IT IS ADVISABLE TO CUSTOMIZE IT WITH PERMISSIONS AND DISPLAY OPTIONS (this will only be shown once).",
            guild_id=guild.id,
        )
    return justice_role


# -----------------------------------------------------------------------------
# Main logic functions
# -----------------------------------------------------------------------------


async def set_respect_role(
    guild: discord.Guild, member: discord.Member, score: fractions.Fraction
) -> None:
    """
    Set the respect role based on the score.
    :param guild:
    :param member:
    :param score:
    :return:
    """
    disrespectful_role: discord.Role | None = discord.utils.get(
        guild.roles, name=DISRESPECTFUL_ROLE_NAME
    )
    respectful_role: discord.Role | None = discord.utils.get(
        guild.roles, name=RESPECTFUL_ROLE_NAME
    )

    if disrespectful_role is None or respectful_role is None:
        both_missing: bool = disrespectful_role is None and respectful_role is None
        logger.warning(
            f"The {f"'{DISRESPECTFUL_ROLE_NAME}' " if disrespectful_role is None else ''}{'and ' if both_missing else ''}{f"'{RESPECTFUL_ROLE_NAME}' " if respectful_role is None else ''}role{'s' if both_missing else ''} do{'es' if respectful_role is not None or disrespectful_role is not None else ''} not exist. Creating {'them' if both_missing else 'it'}.",
            guild_id=guild.id,
        )
        i = False
        while True:
            if (disrespectful_role if i else respectful_role) is None:
                try:
                    created_role = await guild.create_role(
                        name=DISRESPECTFUL_ROLE_NAME if i else RESPECTFUL_ROLE_NAME,
                        reason="Created by bot for voting system.",
                    )
                    # Update the appropriate variable
                    if i:
                        disrespectful_role = created_role
                    else:
                        respectful_role = created_role
                except discord.Forbidden:
                    logger.error(
                        f"Missing permissions to create '{DISRESPECTFUL_ROLE_NAME if i else RESPECTFUL_ROLE_NAME}' role",
                        guild_id=guild.id,
                    )
            if i:
                break
            i = True

    if disrespectful_role is None or respectful_role is None:
        return

    try:
        if score >= 0.0:
            if disrespectful_role in member.roles:
                await member.remove_roles(
                    disrespectful_role, reason=f"Respect score of {score} is positive."
                )
            if respectful_role not in member.roles:
                await member.add_roles(
                    respectful_role, reason=f"Respect score of {score} is positive."
                )
                logger.info(
                    f"{member.display_name} has been upgraded to '{RESPECTFUL_ROLE_NAME}'.",
                    guild_id=guild.id,
                )
        elif (
            disrespectful_role not in member.roles
            and respectful_role not in member.roles
        ):
            await member.add_roles(disrespectful_role, reason="Bad respect score.")
            logger.info(
                f"{member.display_name} has been assigned '{DISRESPECTFUL_ROLE_NAME}' because their roles were missing and their respect score is negative.",
                guild_id=guild.id,
            )
        elif score < min(-1.0, -0.01 * sum(not memb.bot for memb in guild.members)):
            if respectful_role in member.roles:
                await member.remove_roles(
                    respectful_role,
                    reason=f"Respect score of {score} is unacceptably bad.",
                )
                if disrespectful_role not in member.roles:
                    await member.add_roles(disrespectful_role)
                    logger.info(
                        f"{member.display_name} has been downgraded to '{DISRESPECTFUL_ROLE_NAME}'.",
                        guild_id=guild.id,
                    )
    except discord.Forbidden:
        logger.error(
            f'Missing permissions to update the respect roles of "{member.display_name}" (id={member.id})',
            guild_id=guild.id,
        )


# -----------------------------------------------------------------------------
# Event listeners
# -----------------------------------------------------------------------------


@bot.event
async def on_message(message: discord.Message, override: bool = False) -> None:
    """

    :param override:
    :param message:
    """
    if message.guild is None or message.guild.id not in GUILDS:
        return
    if waiting_messages is not None and not override:
        waiting_messages.append(message)
        return
    # Excluded channels earn no credibility live either, as the catch-up never reads them.
    if isinstance(message.channel, discord.Thread):
        channel_ids: set[int | None] = {message.channel.id, message.channel.parent_id}
    else:
        channel_ids = {message.channel.id, message.channel.category_id}
    if channel_ids & set(CREDIBILITY_EARNING_EXCLUSION_CHANNELS):
        return
    # update the user's [latest_message_time] and [conversation_start_time] in the data file
    author: discord.Member | discord.User = message.author
    if (
        message.author == bot.user
        and message.raw_mentions
        and message.content.startswith(f"<@{message.raw_mentions[0]}>")
    ):
        # A vote announcement opens with the voter's mention, which the justices list, say,
        # does not. raw_mentions follows the text, where the order of mentions is Discord's
        # and not promised.
        author = next(
            (memb for memb in message.mentions if memb.id == message.raw_mentions[0]),
            message.author,
        )
    author_id: int = author.id

    async with data_lock:
        data: FullDataType = await load_data()
        if author_id not in data[message.guild.id]:
            await _on_member_join_impl(author, data, message.guild)

        # The time it was sent: the catch-up reads messages in that order and resumes after the
        # latest, and the live event fires only for new messages, never for an edit.
        message_timestamp: float = message.created_at.timestamp()
        if message_timestamp <= data[message.guild.id][author_id].latest_message_time:
            # Counted already: the catch-up reads some of what also arrives live.
            return

        # Check if the difference in time is greater than 300 seconds (5 minutes)
        if (
            message_timestamp - data[message.guild.id][author_id].latest_message_time
            > 300
        ):
            # Update credibility based on the time difference and reset conversation start time
            data[message.guild.id][author_id].credibility += (
                fractions.Fraction(
                    data[message.guild.id][author_id].latest_message_time
                    - data[message.guild.id][author_id].conversation_start_time
                )
                * CREDIBILITY_RATIO
            )
            data[message.guild.id][
                author_id
            ].conversation_start_time = message_timestamp

        data[message.guild.id][author_id].latest_message_time = message_timestamp
        await save_data(data)


# -----------------------------------------------------------------------------
# Justice toolbox
# -----------------------------------------------------------------------------


async def is_justice(interaction: discord.Interaction) -> bool:
    """
    Whether the member using the Justice Toolbox is a Justice, telling them if not. Each use is
    checked, since a toolbox opened by a Justice stays open after they lose the role.
    :param interaction:
    :return:
    """
    justice_role: discord.Role = await get_justice_role(interaction.guild)
    if justice_role in interaction.user.roles:
        return True
    # noinspection PyUnresolvedReferences
    await interaction.response.send_message(
        "You must be a Justice to access the Justice Toolbox.", ephemeral=True
    )
    return False


class JusticeToolboxView(discord.ui.View):
    def __init__(self):
        super().__init__(timeout=None)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await is_justice(interaction)

    @discord.ui.button(label="Set Slowmode", style=discord.ButtonStyle.primary)
    async def set_slowmode(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ):
        """
        :param interaction:
        :param _button:
        """
        modal = SetSlowmodeModal()
        # noinspection PyUnresolvedReferences
        await interaction.response.send_modal(modal)

    @discord.ui.button(label="Request Ban/Unban", style=discord.ButtonStyle.danger)
    async def request_ban(
        self, interaction: discord.Interaction, _button: discord.ui.Button
    ):
        """

        :param interaction:
        :param _button:
        """
        select = BanUnbanView()
        # noinspection PyUnresolvedReferences
        await interaction.response.send_message(
            "Select whether you would like request to ban or to unban a user.",
            view=select,
            ephemeral=True,
        )


class SetSlowmodeModal(discord.ui.Modal):
    def __init__(self):
        super().__init__(title="Set Slowmode for the Current Channel")
        self.length = discord.ui.TextInput(label="Length, seconds", required=True)
        self.reset_time = discord.ui.TextInput(
            label="Reset Time, minutes (optional)", required=False
        )
        self.add_item(self.length)
        self.add_item(self.reset_time)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await is_justice(interaction)

    async def on_submit(self, interaction: discord.Interaction):
        # Validate input for length
        try:
            length = int(self.length.value)
            if not 0 <= length <= MAX_SLOWMODE_DELAY:
                raise ValueError("Slowmode is out of range.")
        except ValueError:
            # noinspection PyUnresolvedReferences
            await interaction.response.edit_message(
                content=f"{ERROR_SYMBOL} Invalid slowmode length. Slowmode must be a whole number of seconds from 0 to {MAX_SLOWMODE_DELAY}."
            )
            return

        # Optional reset time validation. The reset is recorded in the audit log, so that it
        # outlasts a restart, and must fall due while the audit log still holds it.
        reset_time: float | None = None
        if self.reset_time.value:
            try:
                reset_time = float(self.reset_time.value)
                if not 0 < reset_time < AUDIT_LOG_RETENTION.total_seconds() / 60.0:
                    raise ValueError("Reset time is out of range.")
            except ValueError:
                # noinspection PyUnresolvedReferences
                await interaction.response.edit_message(
                    content=f"{ERROR_SYMBOL} Invalid reset time. Please enter a positive number of minutes, less than {AUDIT_LOG_RETENTION.total_seconds() / 60.0:g}."
                )
                return

        if interaction.channel.slowmode_delay == length:
            # Discord records no change, so there is nothing a reset could be kept with, and
            # whoever set this slowmode decides when it ends.
            # noinspection PyUnresolvedReferences
            await interaction.response.edit_message(
                content=f"{ERROR_SYMBOL} Slowmode for {interaction.channel.mention} is already {length} second{'s' if length != 1 else ''}."
            )
            return

        reset_due: datetime.datetime | None = (
            (discord.utils.utcnow() + datetime.timedelta(minutes=reset_time)).replace(
                microsecond=0
            )
            if reset_time is not None
            else None
        )
        try:
            await interaction.channel.edit(
                slowmode_delay=length,
                reason=f'{f"{SLOWMODE_RESET_NOTE}{reset_due.isoformat()}; set" if reset_due is not None else "Set"} by user {interaction.user.id} ("{interaction.user.display_name}") via Justice Toolbox',
            )
        except discord.errors.Forbidden:
            # noinspection PyUnresolvedReferences
            await interaction.response.edit_message(
                content=f"{ERROR_SYMBOL} I do not have permission to set slowmode in this channel."
            )
            return
        except discord.errors.HTTPException as e:
            # noinspection PyUnresolvedReferences
            await interaction.response.edit_message(
                content=f"{ERROR_SYMBOL} Discord refused the slowmode: {e.text}"
            )
            return
        # noinspection PyUnresolvedReferences
        await interaction.response.edit_message(
            content=f"{SUCCESS_SYMBOL} Slowmode for {interaction.channel.mention} has been set to {length} second{'s' if length != 1 else ''} {f'with a reset time of {reset_time} minutes' if reset_time is not None else ''}."
        )
        if reset_due is not None:
            await reset_slowmode(interaction.channel, reset_due)


def slowmode_reset_due(entry: discord.AuditLogEntry) -> datetime.datetime | None:
    """
    When the slowmode change an audit log entry records is due to be reset, if the bot made it
    to be reset.
    :param entry:
    :return:
    """
    if entry.user is None or entry.user.id != bot.user.id:
        return None
    reason: str = entry.reason or ""
    if not reason.startswith(SLOWMODE_RESET_NOTE):
        return None
    return datetime.datetime.fromisoformat(
        reason.removeprefix(SLOWMODE_RESET_NOTE).partition(";")[0]
    )


def slowmode_update_action(
    channel: discord.abc.GuildChannel | discord.Thread,
) -> discord.AuditLogAction:
    """
    The audit log action under which Discord records a change to a channel's slowmode.
    :param channel:
    :return:
    """
    if isinstance(channel, discord.Thread):
        return discord.AuditLogAction.thread_update
    return discord.AuditLogAction.channel_update


async def reset_slowmode(
    channel: discord.abc.GuildChannel | discord.Thread, due: datetime.datetime
) -> None:
    """
    Reset a slowmode set from the Justice Toolbox once it is due, unless it has been changed since.
    :param channel:
    :param due:
    """
    await discord.utils.sleep_until(due)
    try:
        latest_change: discord.AuditLogEntry | None = None
        async for entry in channel.guild.audit_logs(
            limit=None, action=slowmode_update_action(channel)
        ):
            if (
                entry.target.id == channel.id
                and getattr(entry.after, "slowmode_delay", None) is not None
            ):
                latest_change = entry
                break
    except discord.errors.Forbidden:
        logger.warning(
            "Unable to preserve slowmodes set since one to be reset — missing audit log permissions",
            guild_id=channel.guild.id,
        )
    except discord.errors.HTTPException as e:
        logger.warning(
            f"Unable to tell whether the slowmode in #{channel.name} was changed before its reset: {e}",
            guild_id=channel.guild.id,
        )
    else:
        if latest_change is None or slowmode_reset_due(latest_change) != due:
            return
    try:
        await channel.edit(
            slowmode_delay=0,
            reason="Reset as set via Justice Toolbox",
        )
    except discord.errors.Forbidden:
        logger.error(
            f"Missing permissions to reset slowmode in #{channel.name}",
            guild_id=channel.guild.id,
        )
    except discord.errors.HTTPException as e:
        logger.error(
            f"Failed to reset slowmode in #{channel.name}: {e}",
            guild_id=channel.guild.id,
        )


async def resume_slowmode_resets(guild: discord.Guild) -> None:
    """
    Resume the slowmode resets set from the Justice Toolbox that a restart interrupted: those
    that are still the latest change to their channel's slowmode.
    :param guild:
    """
    seen_channel_ids: set[int] = set()
    try:
        for action in (
            discord.AuditLogAction.channel_update,
            discord.AuditLogAction.thread_update,
        ):
            async for entry in guild.audit_logs(limit=None, action=action):
                if (
                    entry.target.id in seen_channel_ids
                    or getattr(entry.after, "slowmode_delay", None) is None
                ):
                    continue
                seen_channel_ids.add(entry.target.id)
                due: datetime.datetime | None = slowmode_reset_due(entry)
                channel: discord.abc.GuildChannel | discord.Thread | None = (
                    guild.get_channel_or_thread(entry.target.id)
                )
                if due is not None and channel is not None:
                    task: asyncio.Task = asyncio.create_task(
                        reset_slowmode(channel, due)
                    )
                    slowmode_resets.add(task)
                    task.add_done_callback(slowmode_resets.discard)
    except discord.errors.Forbidden:
        logger.warning(
            "Unable to resume slowmode resets — missing audit log permissions",
            guild_id=guild.id,
        )
    except discord.errors.HTTPException as e:
        logger.error(f"Failed to resume slowmode resets: {e}", guild_id=guild.id)


BanRequestType = dict[str, bool | str]  # {"request": bool, "reason": str}
BanRequestsType = dict[
    int, dict[int, dict[int, BanRequestType]]
]  # {server_id: {user_id: {requester_id: BanRequest}}}


class RequestBanModal(discord.ui.Modal):
    def __init__(self, ban_bool: bool, **kwargs):
        title = "Request Ban" if ban_bool else "Request Unban"
        super().__init__(title=title, **kwargs)
        self.ban_bool = ban_bool
        self.target: discord.ui.TextInput = discord.ui.TextInput(
            label=f"User ID to {'Ban' if self.ban_bool else 'Unban'}",
            required=True,
            placeholder="012345678910111213",
            style=discord.TextStyle.short,
        )
        self.reason = discord.ui.TextInput(
            label=f"Reason for {'Ban' if self.ban_bool else 'Unban'}",
            style=discord.TextStyle.paragraph,
            required=True,
            min_length=60,
        )

        # Add the text inputs to the modal
        self.add_item(self.target)
        self.add_item(self.reason)

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await is_justice(interaction)

    async def on_submit(self, interaction: discord.Interaction):
        try:
            target_object: discord.User = await bot.fetch_user(int(self.target.value))
        except (ValueError, discord.errors.NotFound, discord.errors.HTTPException):
            # noinspection PyUnresolvedReferences
            await interaction.response.edit_message(
                content=f"{ERROR_SYMBOL} Invalid user ID. Please enter a valid user ID."
            )
            return

        reason = self.reason.value
        async with ban_requests_lock:
            ban_requests: BanRequestsType = read_ban_requests()
            if interaction.guild.id not in ban_requests:
                ban_requests[interaction.guild.id] = {}
            if target_object.id not in ban_requests[interaction.guild.id]:
                ban_requests[interaction.guild.id][target_object.id] = {}
            existing_request: dict[str, bool | str] | None = ban_requests[
                interaction.guild.id
            ][target_object.id].get(interaction.user.id)
            request_changed: bool = (
                existing_request["request"] != self.ban_bool
                if existing_request
                else False
            )
            ban_requests[interaction.guild.id][target_object.id][
                interaction.user.id
            ] = {
                "request": self.ban_bool,
                "reason": reason,
            }
            await save_ban_requests(ban_requests)
        target_requests: dict[int, BanRequestType] = ban_requests[interaction.guild.id][
            target_object.id
        ]
        if self.ban_bool:
            # If all current justices have requested a ban, ban the user
            justice_ids: list[int] = await get_justice_ids(interaction.guild)
            if len(justice_ids) == JUSTICE_COUNT and all(
                justice_id in target_requests and target_requests[justice_id]["request"]
                for justice_id in justice_ids
            ):
                # Ban the user
                try:
                    await interaction.guild.ban(
                        target_object, reason="Requested by justices."
                    )
                except discord.errors.Forbidden:
                    # noinspection PyUnresolvedReferences
                    await interaction.response.edit_message(
                        content=f"{ERROR_SYMBOL} Sorry, I am unable to ban this user."
                    )
                    return
        else:
            # If 2/3 of current justices have requested an unban, unban the user. Without
            # justices, there is no one to request it.
            justice_ids: list[int] = await get_justice_ids(interaction.guild)
            try:
                if (
                    justice_ids
                    and sum(
                        1
                        for justice_id in justice_ids
                        if justice_id in target_requests
                        and not target_requests[justice_id]["request"]
                    )
                    >= 2 * len(justice_ids) / 3
                    and any(
                        ban.user.id == target_object.id
                        for ban in [ban async for ban in interaction.guild.bans()]
                    )
                ):
                    # Unban the user
                    await interaction.guild.unban(
                        target_object, reason="Requested by justices."
                    )
            except discord.errors.Forbidden:
                # noinspection PyUnresolvedReferences
                await interaction.response.edit_message(
                    content=f"{ERROR_SYMBOL} Sorry, I am unable to unban this user."
                )
                return
        # noinspection PyUnresolvedReferences
        await interaction.response.edit_message(
            content=f'{SUCCESS_SYMBOL} {f"{'Unb' if not self.ban_bool else 'B'}an r" if not request_changed else "R"}equest {"submitted" if not existing_request else "updated" + (f" from **{'ban' if existing_request['request'] else 'unban'}** to **{'ban' if self.ban_bool else 'unban'}**" if request_changed else "")} for user {self.target.value} ("{target_object.display_name}").'
        )


class BanUnbanSelect(discord.ui.Select):
    def __init__(self):
        # To make it a multi-select dropdown, add the parameter max_values=2
        options = [
            discord.SelectOption(label="Ban", value="ban"),
            discord.SelectOption(label="Unban", value="unban"),
            discord.SelectOption(label="Cancel Prior Request", value="cancel"),
        ]
        super().__init__(placeholder="Select an action", options=options)

    async def callback(self, interaction: discord.Interaction):
        # Save the user's choice in the interaction or context
        choice = self.values[0]
        if choice == "cancel":
            async with ban_requests_lock:
                ban_requests: BanRequestsType = read_ban_requests()
            user_requests: list[tuple[int, str, bool]] = []
            for target_id in ban_requests.get(interaction.guild.id, {}):
                if interaction.user.id in ban_requests[interaction.guild.id][target_id]:
                    target_object: discord.User = await bot.fetch_user(target_id)
                    user_requests.append(
                        (
                            target_id,
                            target_object.display_name,
                            ban_requests[interaction.guild.id][target_id][
                                interaction.user.id
                            ]["request"],
                        )
                    )
            if not user_requests:
                # noinspection PyUnresolvedReferences
                await interaction.response.send_message(
                    f"{ERROR_SYMBOL} You have no ban requests to cancel.",
                    ephemeral=True,
                    delete_after=15,
                )
            else:
                # noinspection PyUnresolvedReferences
                await interaction.response.send_message(
                    "Select a ban request to cancel.",
                    view=BanRequestCancelView(user_requests),
                    ephemeral=True,
                    delete_after=60,
                )
            return
        # Pass the choice to the modal
        modal = RequestBanModal(ban_bool=choice == "ban")
        # noinspection PyUnresolvedReferences
        await interaction.response.send_modal(modal)


class BanRequestCancelSelect(discord.ui.Select):
    def __init__(self, requests: list[tuple[int, str, bool]]):
        # Ban/Unban [User id] ("display name")
        options = [
            discord.SelectOption(
                label=f'{"Ban" if request[2] else "Unban"} {request[0]} ("{request[1]}")',
                value=str(request[0]),
            )
            for request in requests
        ]
        super().__init__(placeholder="Select a ban request to cancel", options=options)
        self.requests = requests

    async def callback(self, interaction: discord.Interaction):
        # Delete the ban request from the file
        target_id = int(self.values[0])
        async with ban_requests_lock:
            ban_requests: BanRequestsType = read_ban_requests()
            for requester_id in ban_requests[interaction.guild.id][target_id]:
                if requester_id == interaction.user.id:
                    ban_requests[interaction.guild.id][target_id].pop(requester_id)
                    await save_ban_requests(ban_requests)
                    # noinspection PyUnresolvedReferences
                    # Find the user id in the self.requests list and get the display name
                    await interaction.response.send_message(
                        f'{SUCCESS_SYMBOL} Ban request for user {target_id} ("{next(request[1] for request in self.requests if request[0] == target_id)}") has been cancelled.',
                        ephemeral=True,
                    )
                    break


class BanUnbanView(discord.ui.View):
    def __init__(self):
        super().__init__()
        self.add_item(BanUnbanSelect())

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await is_justice(interaction)


class BanRequestCancelView(discord.ui.View):
    def __init__(self, requests: list[tuple[int, str, bool]]):
        super().__init__()
        self.add_item(BanRequestCancelSelect(requests=requests))

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await is_justice(interaction)


def read_ban_requests() -> BanRequestsType:
    """
    Read the ban requests from the JSON file.
    :return:
    """
    return {
        int(guild_key): {
            int(target_key): {
                int(user_key): value for user_key, value in subdict.items()
            }
            for target_key, subdict in guild_dict.items()
        }
        for guild_key, guild_dict in json.loads(read_store(BAN_REQUESTS_FILE)).items()
    }


async def save_ban_requests(ban_requests: BanRequestsType) -> None:
    """
    Save the ban requests to the JSON file.
    :param ban_requests:
    """
    # Read first, so that a change made by something else is not overwritten unseen.
    read_store(BAN_REQUESTS_FILE)
    await asyncio.to_thread(
        write_store,
        BAN_REQUESTS_FILE,
        json.dumps(
            {
                str(guild_key): {
                    str(target_key): {
                        str(user_key): value for user_key, value in subdict.items()
                    }
                    for target_key, subdict in guild_dict.items()
                }
                for guild_key, guild_dict in ban_requests.items()
            },
            indent=2,
        ),
    )


async def dm_member(
    member: discord.Member | discord.User, message: str, guild_id: int
) -> None:
    """
    Send a direct message to a member, creating a DM channel if necessary.
    :param member:
    :param message:
    :param guild_id:
    """

    try:
        await member.send(message)
    except discord.errors.Forbidden:
        logger.error(
            f'Forbidden to send message to "{member.display_name}" (id={member.id}).',
            guild_id=guild_id,
        )
    except discord.errors.HTTPException as e:
        if member.bot and e.code == 50007:
            # Discord refuses every DM between bots, with 400 rather than 403.
            logger.info(
                f'Unable to send message to bot "{member.display_name}" (id={member.id}).',
                guild_id=guild_id,
            )
        else:
            logger.error(
                f'Failed to send message to "{member.display_name}" (id={member.id}): {e}',
                guild_id=guild_id,
            )


async def message_generator(
    channel, after: datetime.datetime, before: discord.Object
) -> AsyncGenerator[discord.Message, None]:
    """
    Async generator that yields messages from a channel in chronological order.
    """
    try:
        async for message in channel.history(
            after=after, before=before, oldest_first=True, limit=None
        ):
            if shutdown_event.is_set():
                logger.info(
                    f"Shutdown requested. Aborting message gathering in {channel.name}.",
                    guild_id=channel.guild.id,
                )
                return
            yield message
    except discord.Forbidden:
        logger.info(
            f"No permission to read history in channel {channel.name} ({channel.id})",
            guild_id=channel.guild.id,
        )
    except discord.DiscordServerError:
        raise
    except discord.HTTPException as e:
        logger.error(
            f"Failed to fetch messages from channel {channel.name} ({channel.id}): {e}",
            guild_id=channel.guild.id,
        )


def collect_generators(
    channel: discord.abc.GuildChannel,
    after_time: datetime.datetime,
    before: discord.Object,
    processed: set[int],
) -> list[AsyncGenerator[discord.Message, None]]:
    """
    Collect async message generators while tracking processed channels
    """
    generators = []

    # Skip excluded channels and already processed channels
    if channel.id in CREDIBILITY_EARNING_EXCLUSION_CHANNELS or channel.id in processed:
        return generators

    processed.add(channel.id)

    if isinstance(channel, discord.CategoryChannel):
        # Process category children
        for subchannel in channel.channels:
            generators.extend(
                collect_generators(subchannel, after_time, before, processed)
            )
    elif isinstance(channel, (discord.TextChannel, discord.VoiceChannel)):
        # Process text/voice channel and its threads
        generators.append(message_generator(channel, after_time, before))
        if isinstance(channel, discord.TextChannel):
            for thread in channel.threads:
                if thread.id not in processed:
                    generators.append(message_generator(thread, after_time, before))
                    processed.add(thread.id)
    elif isinstance(channel, discord.ForumChannel):
        # Process forum channel threads
        for thread in channel.threads:
            if thread.id not in processed:
                generators.append(message_generator(thread, after_time, before))
                processed.add(thread.id)

    return generators


async def process_messages_in_order(
    generators: list[AsyncGenerator[discord.Message, None]],
) -> None:
    """
    Process messages from multiple generators in chronological order using a priority queue. When
    Discord cannot be reached, it stops there, since counting on past what could not be read would
    hide it from the next catch-up, which goes on from the latest message counted.
    """
    heap = []
    # Initialize heap with first message from each generator
    for gen in generators:
        try:
            msg = await gen.__anext__()
            heapq.heappush(heap, (msg.created_at.timestamp(), id(gen), gen, msg))
        except StopAsyncIteration:
            continue
        except CONNECTION_ERRORS:
            raise
        except Exception as e:
            logger.error(f"Error retrieving message: {e}", guild_id=None)
            continue

    while heap:
        if shutdown_event.is_set():
            logger.info(
                "Shutdown requested. Halting missed-message processing.", guild_id=None
            )
            return

        created_at_ts, gen_id, gen, msg = heapq.heappop(heap)
        await on_message(msg, True)

        try:
            next_msg = await gen.__anext__()
            heapq.heappush(
                heap, (next_msg.created_at.timestamp(), id(gen), gen, next_msg)
            )
        except StopAsyncIteration:
            pass
        except CONNECTION_ERRORS:
            raise
        except Exception as e:
            logger.error(f"Error retrieving next message: {e}", guild_id=None)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def missing_file_remedy(path: str) -> str:
    """
    What to do about a file the bot keeps that is missing.
    :param path:
    :return:
    """
    if path == CONFIG_FILE:
        return "Set the bot up with `python src/bot.py --init`."
    if path.endswith(".sha256"):
        return (
            "Run `python src/bot.py --init` to accept the file it belongs to as it is."
        )
    return "Put it back (the data's nightly snapshots are in data_backup/, and an empty {} starts a file over), then run `python src/bot.py --init` to accept it."


async def set_up() -> bool:
    """
    Write or complete the files the bot keeps, which it runs only with. It can be run any
    number of times: the config stays a draft until every setting in it is set, and only then
    are the data files created and the draft made the config, last, so that a setup cut short
    simply runs again. Afterwards, it accepts a kept file changed by hand as it is.
    :return: Whether the bot is set up.
    """
    setting_up_config: bool = not os.path.exists(CONFIG_FILE)
    config_path: str = CONFIG_DRAFT_FILE if setting_up_config else CONFIG_FILE
    if setting_up_config and not os.path.exists(CONFIG_DRAFT_FILE):
        write_file(
            CONFIG_DRAFT_FILE,
            json.dumps(
                {str(guild.id): unset(GuildConfig().to_dict()) for guild in bot.guilds},
                indent=2,
            ),
        )
        logger.info(
            f"Wrote {CONFIG_DRAFT_FILE} for {', '.join(f'{guild.name} ({guild.id})' for guild in bot.guilds)}. Set every setting in it, remove any guild the bot should not serve, and run --init again.",
            guild_id=None,
        )
        return False
    try:
        with open(config_path) as config_file:
            problems: list[str] = config_problems(json.load(config_file))
    except json.JSONDecodeError as e:
        problems = [f"Not valid JSON: {e}"]
    for problem in problems:
        logger.error(f"{config_path}: {problem}", guild_id=None)
    if problems:
        return False

    for path in (DATA_FILE, BAN_REQUESTS_FILE):
        if not os.path.exists(path):
            if not setting_up_config:
                # A data file of a bot that is set up was lost; whether to restore it or
                # start it over is for a person to decide.
                logger.error(
                    f"{path} is missing. {missing_file_remedy(path)}", guild_id=None
                )
                return False
            write_store(path, "{}")
            logger.info(f"Created an empty {path}.", guild_id=None)
            continue
        with open(path, "rb") as file:
            digest: str = hashlib.sha256(file.read()).hexdigest()
        try:
            with open(f"{path}.sha256") as file:
                known: list[str] = file.read().split()
        except FileNotFoundError:
            known = []
        if digest not in known:
            write_file(f"{path}.sha256", digest)
            logger.info(f"Accepted {path} as it is.", guild_id=None)

    if setting_up_config:
        os.replace(CONFIG_DRAFT_FILE, CONFIG_FILE)
        sync_directory(os.path.dirname(CONFIG_FILE))
    logger.info("Setup is complete. Run the bot without --init.", guild_id=None)
    return True


@bot.event
async def on_ready() -> None:
    """
    Event that runs when the bot is ready, at every new gateway session: starting it at the
    first, or setting it up when started with --init, and catching up at the others. A startup
    or catch-up that fails stops the bot as failed, for systemd to start it again.
    """
    global started, startup_failed, setup_complete
    session_messages: list[discord.Message] | None = waiting_messages
    async with catch_up_lock:
        await wait_for_guilds(GUILDS)
        # A session begun since then has yet to load its guilds, and fires this once it has.
        if shutdown_event.is_set() or waiting_messages is not session_messages:
            return
        if SETTING_UP:
            try:
                setup_complete = await set_up()
            finally:
                await shutdown()
            return
        try:
            if started:
                await catch_up(session_messages)
            else:
                started = True
                await _on_ready_impl(session_messages)
        except DataIntegrityError:
            # refuse_data has stopped the bot already.
            raise
        except Exception:
            if shutdown_event.is_set():
                # The stop closes the connection under what startup still had in flight.
                logger.info("Shutdown requested. Catching up stopped.", guild_id=None)
                return
            logger.exception("Starting or catching up failed.", guild_id=None)
            startup_failed = True
            shutdown_event.set()
            await shutdown()
            return
    # In case the bot was down at midnight. It pauses for a while, which the catch-up of the next
    # session need not wait for.
    if waiting_messages is None:
        await day_change()


@bot.event
async def on_connect() -> None:
    """
    Event that runs when a new gateway session begins, before it is ready. Of the time before it,
    Discord sends nothing; when a session resumes instead, it sends what the bot missed.
    """
    global waiting_messages
    waiting_messages = []


async def catch_up(session_messages: list[discord.Message]) -> None:
    """
    Catch up on what happened before a gateway session began, trying until Discord answers or
    another session begins, whose own catch-up covers this one's.
    :param session_messages: The messages waiting since the session began.
    """
    global waiting_messages
    logger.info("Catching up on missed messages...", guild_id=None)
    backoff = ExponentialBackoff()
    while waiting_messages is session_messages and not shutdown_event.is_set():
        try:
            await _catch_up_impl()
            while not shutdown_event.is_set():
                if not session_messages:
                    if waiting_messages is session_messages:
                        waiting_messages = None
                    return
                await on_message(session_messages.pop(0), True)
        except CONNECTION_ERRORS as e:
            delay: float = backoff.delay()
            logger.info(
                f"Discord did not answer while catching up ({e!r}). Trying again in {delay:.0f} seconds.",
                guild_id=None,
            )
            await asyncio.sleep(delay)


async def _catch_up_impl() -> None:
    """
    Welcome the members who joined, and count the messages sent after the latest one the data
    records and until now. The ones sent from here on wait, so messages are counted in the order
    they were sent, and a catch-up cut short anywhere leaves the next one to go on from the latest
    counted.
    """
    guild_objects: list[discord.Guild] = [
        guild for g_id in GUILDS if (guild := bot.get_guild(g_id)) is not None
    ]
    async with data_lock:
        dta: FullDataType = await load_data()
        after_time = datetime.datetime.fromtimestamp(
            max(
                [discord.utils.DISCORD_EPOCH / 1000]
                + [
                    member_entry.latest_message_time
                    for g_id in GUILDS
                    for member_entry in dta[g_id].values()
                ]
            )
        )
        # Members who joined meanwhile are welcomed now rather than at the day change.
        for g in guild_objects:
            for member in g.members:
                if member.id not in dta[g.id]:
                    await _on_member_join_impl(member, dta, g)

    # "Now" is the newest message there is, as the Pi's clock can be wrong after a power cut.
    before = discord.Object(
        id=1
        + max(
            (
                getattr(channel, "last_message_id", None) or 0
                for g in guild_objects
                for channel in [*g.channels, *g.threads]
            ),
            default=0,
        )
    )

    # Collect all message generators with duplicate prevention
    processed_channels = set()
    generators = []
    for g in guild_objects:
        for channel in g.channels:
            generators.extend(
                collect_generators(channel, after_time, before, processed_channels)
            )

        # Also check for any threads that might not be in channel.threads
        # (Discord.py sometimes doesn't load all threads immediately)
        for thread in g.threads:
            if (
                thread.id not in processed_channels
                and thread.id not in CREDIBILITY_EARNING_EXCLUSION_CHANNELS
                and thread.parent_id not in CREDIBILITY_EARNING_EXCLUSION_CHANNELS
            ):
                generators.append(message_generator(thread, after_time, before))
                processed_channels.add(thread.id)

    # Process messages in order
    await process_messages_in_order(generators)


async def wait_for_guilds(guild_ids: typing.Iterable[int]) -> None:
    """
    Wait until Discord has none of these guilds down: in an outage of its own, a guild has no
    channels, roles or members.
    :param guild_ids:
    """
    while any(
        guild.unavailable
        for g_id in guild_ids
        if (guild := bot.get_guild(g_id)) is not None
    ):
        await bot.wait_for("guild_available")


async def _on_ready_impl(session_messages: list[discord.Message]) -> None:
    """
    Start the bot: check the files it keeps, sync the commands, start the day_change loop and
    catch up on what happened while it was down.
    :param session_messages: The messages waiting since the gateway session began.
    """
    global GUILDS
    # Every file the bot keeps is made once, by --init. One that is missing was removed, and
    # the bot does not start over in its place. Read before any handler acts, so that the bot
    # never runs without them.
    path: str = CONFIG_FILE
    try:
        with open(CONFIG_FILE) as config_file:
            config_data: dict = json.load(config_file)
        path = DATA_FILE
        dta: FullDataType = await load_data()
        path = BAN_REQUESTS_FILE
        read_ban_requests()
    except FileNotFoundError as e:
        logger.error(
            f"{e.filename} is missing. {missing_file_remedy(e.filename)}", guild_id=None
        )
        await shutdown()
        return
    except DataIntegrityError as e:
        logger.error(str(e), guild_id=None)
        await shutdown()
        return
    except Exception as e:
        logger.error(f"Failed to read {path}: {e!r}", guild_id=None)
        await shutdown()
        return

    problems: list[str] = config_problems(config_data)
    if problems:
        for problem in problems:
            logger.error(f"{CONFIG_FILE}: {problem}", guild_id=None)
        await shutdown()
        return

    await wait_for_guilds([int(g_id_str) for g_id_str in config_data])
    guilds: GuildsType = {}
    for g_id_str, g_cfg in config_data.items():
        g_id: int = int(g_id_str)
        guild: discord.Guild | None = bot.get_guild(g_id)
        if guild is None:
            logger.error(
                f"Configured guild id={g_id} not found - bot not in server. Skipping entry.",
                guild_id=None,
            )
            continue
        # A role deleted on Discord takes its group out of the requirements; the rest of the
        # config holds.
        valid_roles: list[list[int]] = []
        for role_group in g_cfg["required_roles"]:
            missing_role_ids: list[int] = [
                role_id for role_id in role_group if not guild.get_role(role_id)
            ]
            if missing_role_ids:
                logger.error(
                    f"{guild.name}: Role ID {missing_role_ids[0]} not found in guild. Skipping group.",
                    guild_id=g_id,
                )
            else:
                valid_roles.append(role_group)
        guilds[g_id] = GuildConfig.from_dict({**g_cfg, "required_roles": valid_roles})

    if not guilds:
        logger.error("No valid guild configurations found.", guild_id=None)
        await shutdown()
        return

    # A guild served for the first time gets its data before any handler can act there, with
    # everyone already in it recorded and given their respect role, but not welcomed.
    new_guilds: list[discord.Guild] = [
        bot.get_guild(g_id) for g_id in guilds if g_id not in dta
    ]
    for gld in new_guilds:
        dta[gld.id] = {member.id: MemberEntry() for member in gld.members}
    if new_guilds:
        await save_data(dta)
    for gld in new_guilds:
        for member in gld.members:
            await set_respect_role(gld, member, fractions.Fraction(0))
        logger.info(
            f"Started serving {gld.name}: recorded its {len(gld.members)} members without welcoming them.",
            guild_id=gld.id,
        )

    # Atomically set GUILDS after all validation succeeds
    # Mutate existing GUILDS so a missing name raises instead of silently creating a local.
    GUILDS.clear()
    GUILDS.update(guilds)

    guild_objects: list[discord.Guild] = [bot.get_guild(g_id) for g_id in GUILDS]

    logger.info("Verifying bot nicknames...", guild_id=None)
    for gld in guild_objects:
        await update_bot_nickname(gld)

    @bot.tree.command(
        name="justice_toolbox",
        description="Access the Justice Toolbox.",
        guilds=guild_objects,
    )
    async def slash_justice_toolbox(interaction: discord.Interaction) -> None:
        """
        Access the Justice Toolbox.
        :param interaction:
        """
        if not await is_justice(interaction):
            return
        # noinspection PyUnresolvedReferences
        await interaction.response.send_message(
            "Justice Toolbox", view=JusticeToolboxView(), ephemeral=True
        )

    @bot.tree.command(
        name="my_opinions",
        description="View your opinions, constructed from your votes.",
        guilds=guild_objects,
    )
    async def slash_my_opinions(interaction: discord.Interaction) -> None:
        """
        Output a table of percentages, adding to <= 1
        """
        output = ""
        async with data_lock:
            data: FullDataType = await load_data()
            if interaction.user.id not in data[interaction.guild.id]:
                await _on_member_join_impl(interaction.user, data, interaction.guild)

            if len(data[interaction.guild.id][interaction.user.id].opinions) == 0:
                # noinspection PyUnresolvedReferences
                await interaction.response.send_message(
                    "You have not voted on anyone yet.", ephemeral=True
                )
                return
            for target_id, severity in data[interaction.guild.id][
                interaction.user.id
            ].opinions.items():
                target: discord.User = await bot.fetch_user(target_id)
                output += f"**{target.display_name}**: {format_severity(severity)}\n"
        # noinspection PyUnresolvedReferences
        await interaction.response.send_message(output, ephemeral=True)

    @bot.tree.command(
        name="vote",
        description="Vote for a user with a severity ranging from -1 to 1. See The Rules for more information.",
        guilds=guild_objects,
    )
    async def slash_vote(
        interaction: discord.Interaction,
        target: discord.User,
        severity: float,
        reason: str,
        hidden: bool,
    ) -> None:
        """
        Vote for a user with a severity ranging from -1 to 1.
        :param hidden:
        :param reason:
        :param interaction:
        :param target:
        :param severity:
        :return:
        """
        fraction_severity: fractions.Fraction = fractions.Fraction(severity)
        if fraction_severity == 0:
            # noinspection PyUnresolvedReferences
            await interaction.response.send_message(
                "You cannot vote with a severity of 0.", ephemeral=True
            )
            return
        if target.id == interaction.user.id:
            # noinspection PyUnresolvedReferences
            await interaction.response.send_message(
                "You cannot vote for yourself.", ephemeral=True
            )
            return

        # Check if bot has permission to send messages for non-hidden votes
        if (
            not hidden
            and not interaction.channel.permissions_for(
                interaction.guild.me
            ).send_messages
        ):
            # noinspection PyUnresolvedReferences
            await interaction.response.send_message(
                "Sorry, I'm missing permissions to send messages in this channel. Please contact a server admin or try voting in another channel.",
                ephemeral=True,
            )
            return
        async with data_lock:
            data: FullDataType = await load_data()
            if interaction.user.id not in data[interaction.guild.id]:
                await _on_member_join_impl(interaction.user, data, interaction.guild)
            target_member: discord.Member | None = interaction.guild.get_member(
                target.id
            )
            # If the target is not in the server, still process the vote but just don't take immediate action
            if target.id not in data[interaction.guild.id]:
                await _on_member_join_impl(target, data, interaction.guild)
            if fraction_severity < -1 or fraction_severity > 1:
                # noinspection PyUnresolvedReferences
                await interaction.response.send_message(
                    "Invalid severity value. Please use a value between -1 and 1.",
                    ephemeral=True,
                )
                logger.info(
                    f"Invalid severity value for {interaction.user.display_name} to vote for {target.display_name} with severity {fraction_severity}.",
                    guild_id=interaction.guild.id,
                )
                return
            previous_opinion: fractions.Fraction = data[interaction.guild.id][
                interaction.user.id
            ].opinions.get(target.id, fractions.Fraction(0))
            data[interaction.guild.id][interaction.user.id].opinions[target.id] = (
                previous_opinion + fraction_severity
            )

            # And adjust the rest of the user's opinions to make sure their absolute sum is less than or equal to 1
            adjust_factor: fractions.Fraction = fractions.Fraction(
                1,
                max(
                    1,
                    sum(
                        abs(value)
                        for value in data[interaction.guild.id][
                            interaction.user.id
                        ].opinions.values()
                    ),
                ),
            )
            for key in data[interaction.guild.id][interaction.user.id].opinions:
                data[interaction.guild.id][interaction.user.id].opinions[key] *= (
                    adjust_factor
                )
            assert (
                sum(
                    map(
                        abs,
                        data[interaction.guild.id][
                            interaction.user.id
                        ].opinions.values(),
                    )
                )
                <= 1
            )
            # A vote counts for as much as it changes the voter's opinion of the target, so that
            # voting again cannot take an opinion's effect past its maximum severity.
            fraction_severity = (
                data[interaction.guild.id][interaction.user.id].opinions[target.id]
                - previous_opinion
            )
            if fraction_severity == 0:
                # noinspection PyUnresolvedReferences
                await interaction.response.send_message(
                    f"Your opinion on {target.display_name} is already {format_severity(previous_opinion)}, the maximum severity.",
                    ephemeral=True,
                )
                return

            data[interaction.guild.id][target.id].shallow_score = data[
                interaction.guild.id
            ][target.id].shallow_score + fraction_severity * max(
                data[interaction.guild.id][interaction.user.id].credibility,
                fractions.Fraction(1, 100),
            )
            if target_member is not None:
                await set_respect_role(
                    interaction.guild,
                    target_member,
                    data[interaction.guild.id][target.id].shallow_score
                    + data[interaction.guild.id][target.id].deep_score,
                )
                # An upvote can always shorten a timeout, however high it takes the score.
                if fraction_severity > 0 or data[interaction.guild.id][
                    target.id
                ].shallow_score < (TIMEOUT_THRESHOLD + 1.0):
                    # Timeout procedure
                    timeout_minutes = calculate_timeout(
                        data[interaction.guild.id][target.id].shallow_score
                        + min(
                            data[interaction.guild.id][target.id].deep_score,
                            fractions.Fraction(1, 2),
                        )
                    )
                    old_duration: datetime.timedelta = datetime.timedelta()
                    if (
                        data[interaction.guild.id][target_member.id].suspended_timeout
                        is not None
                    ):
                        # A member missing roles has their timeout on hold, and the vote acts
                        # on that one.
                        old_duration = datetime.timedelta(
                            seconds=data[interaction.guild.id][
                                target_member.id
                            ].suspended_timeout
                        )
                    elif (
                        target_member.timed_out_until is not None
                        and (target_member.timed_out_until - discord.utils.utcnow())
                        > old_duration
                    ):
                        old_duration = (
                            target_member.timed_out_until - discord.utils.utcnow()
                        )
                    new_duration: datetime.timedelta = datetime.timedelta(
                        minutes=timeout_minutes
                    )
                    # A downvote only lengthens a timeout, and an upvote only shortens one.
                    if (
                        fraction_severity < 0
                        and new_duration > old_duration
                        or fraction_severity > 0
                        and new_duration < old_duration
                    ):
                        if (
                            data[interaction.guild.id][
                                target_member.id
                            ].suspended_timeout
                            is not None
                        ):
                            data[interaction.guild.id][
                                target_member.id
                            ].suspended_timeout = new_duration.total_seconds()
                        else:
                            await _smart_timeout(
                                target_member,
                                new_duration,
                                f"Voted {fraction_severity} by a member.",
                                f"You have been timed out for {timeout_minutes} minutes due to your low respect score. Please take this time to reflect on your behavior. If you have any questions, feel free to reach out to a moderator."
                                if old_duration
                                < TIMEOUT_NOTIFICATION_THRESHOLD
                                < new_duration
                                else None,
                            )
            await save_data(data)

            formatted_severity: str = format_severity(fraction_severity)
            if not hidden:
                # Send a message publicly
                public_message: str = f"{interaction.user.mention} has {'up' if fraction_severity > 0 else 'down'}voted {target.mention} with severity {formatted_severity}. Reason: {reason}"  # If changing this line, also update on_message.
                await interaction.channel.send(
                    public_message,
                    allowed_mentions=discord.AllowedMentions(
                        users=[interaction.user, target]
                    ),
                )
            try:
                # noinspection PyUnresolvedReferences
                await interaction.response.send_message(
                    f"Vote successful! Your opinion on {target.display_name} is now {format_severity(data[interaction.guild.id][interaction.user.id].opinions[target.id])}",
                    ephemeral=True,
                    delete_after=15,
                )
            except discord.errors.NotFound:
                logger.error(
                    f'Interaction not found to send vote confirmation to "{interaction.user.display_name}". Processing may have taken too long. Proceeding to send a DM.',
                    guild_id=interaction.guild.id,
                )
                await dm_member(
                    interaction.user,
                    f"With apologies for the delay, your vote for {target.display_name} with severity {formatted_severity} has been successfully processed. Your opinion on {target.display_name} is now "
                    f"{data[interaction.guild.id][interaction.user.id].opinions[target.id]}.",
                    interaction.guild.id,
                )

    async with data_lock:
        logger.info("Bot is ready, starting to sync commands...", guild_id=None)
        commands_synced: list[discord.app_commands.AppCommand] = []
        for gld in guild_objects:
            commands_synced.extend(await bot.tree.sync(guild=gld))

        assert not bot.tree.get_commands()
        assert len(commands_synced) == sum(
            len(bot.tree.get_commands(guild=g)) for g in guild_objects
        )
        logger.info("Slash commands synced!", guild_id=None)
        day_change.start()
        logger.info(f"Logged in as {bot.user.name} (ID: {bot.user.id})", guild_id=None)

    for g in guild_objects:
        await resume_slowmode_resets(g)

    await catch_up(session_messages)
    logger.info("Initialization complete.", guild_id=None)


def last_day_change() -> datetime.datetime | None:
    """
    When the latest day change ran, read from the names of the snapshots of the data it takes.
    :return: None if it never has.
    """
    times: list[datetime.datetime] = []
    if os.path.exists(DATA_BACKUP_DIRECTORY):
        for name in os.listdir(DATA_BACKUP_DIRECTORY):
            try:
                times.append(datetime.datetime.strptime(name, SNAPSHOT_NAME_FORMAT))
            except ValueError:
                # Not a snapshot
                continue
    return max(times, default=None)


async def get_justice_ids(guild: discord.Guild) -> list[int]:
    """
    Get the justice ids from the justices channel.

    :return:
    """
    # Fetch justice ids from the justices channel
    justice_channel_category: discord.CategoryChannel | None = discord.utils.get(
        guild.categories, name=JUSTICE_CHANNEL_CATEGORY
    )
    if justice_channel_category is not None:
        justice_channel: discord.TextChannel | None = discord.utils.get(
            justice_channel_category.text_channels, name=JUSTICE_CHANNEL_NAME
        )
        if justice_channel is not None:
            # The list is the bot's latest message there, whatever else has been posted since.
            async for message in justice_channel.history(limit=None):
                if message.author == bot.user:
                    # Read the mentions from the text: message.mentions holds only the users
                    # the message pinged, and the list pings only new justices.
                    return message.raw_mentions
    return []


@bot.event
async def on_member_join(member: discord.Member) -> None:
    """
    Standard Discord.py event handler for when a member joins the server.
    This wrapper loads the data and calls the custom implementation.

    :param member: The member who joined
    """
    if member.guild.id not in GUILDS:
        return
    async with data_lock:
        data: FullDataType = await load_data()
        await _on_member_join_impl(member, data, member.guild)


async def _on_member_join_impl(
    member: discord.Member | discord.User, data: FullDataType, guild: discord.Guild
) -> None:
    """
    Event that runs when a member joins the server, welcoming them and setting their roles.
    :param guild:
    :param data:
    :param member:
    :return:
    """
    message_sent: bool = False
    welcome_dm: str = GUILDS[guild.id].welcome_dm
    if member.id not in data[guild.id]:
        message_sent = True
        data[guild.id][member.id] = MemberEntry()
        await save_data(data)
    if not hasattr(member, "guild"):
        if welcome_dm:
            logger.info(
                f"Unable to welcome user {member.display_name} (id={member.id}) because they are not a member. Data has been updated.",
                guild_id=guild.id,
            )
        return
    if message_sent:
        if welcome_dm:
            # DM the member
            sending_message: str = ""
            # If the member joined over 5 minutes ago
            if (
                member.joined_at is not None
                and (discord.utils.utcnow() - member.joined_at).total_seconds() > 300
            ):
                sending_message += "With apologies for the delay,\n"
            sending_message += welcome_dm
            if member.id != bot.user.id:
                await dm_member(member, sending_message, guild.id)
        else:
            message_sent = False
    else:
        await set_justice_role(member, await get_justice_ids(guild))

    await set_respect_role(
        guild,
        member,
        data[guild.id][member.id].shallow_score + data[guild.id][member.id].deep_score,
    )

    # Construct the appropriate message based on the situation
    welcome_status: str
    if message_sent:
        welcome_status = "welcomed to the server"
    else:
        welcome_status = "recognized as a new server member"
        if welcome_dm:
            welcome_status += (
                " (no message was sent because this isn't their first time)"
            )

    logger.info(
        f"{member.display_name} has been {welcome_status} and their roles have been set.",
        guild_id=guild.id,
    )


async def set_justice_role(member: discord.Member, justice_ids: list[int]) -> None:
    """
    Set the Justice role to the member if they are a justice.
    :param member:
    :param justice_ids:
    :return:
    """
    try:
        justice_role: discord.Role = await get_justice_role(member.guild)
        if member.id in justice_ids and not any(
            role.name == JUSTICE_ROLE_NAME for role in member.roles
        ):
            await member.add_roles(justice_role)
        elif member.id not in justice_ids and any(
            role.name == JUSTICE_ROLE_NAME for role in member.roles
        ):
            await member.remove_roles(justice_role)
    except discord.Forbidden:
        logger.error(
            f'Missing permissions to update the {JUSTICE_ROLE_NAME} role of "{member.display_name}" (id={member.id})',
            guild_id=member.guild.id,
        )


def justice_score(
    server_data: ServerDataType, member: discord.Member
) -> tuple[fractions.Fraction, datetime.datetime]:
    """
    Calculate the justice score of a member. Used for sorting justices.
    :param server_data:
    :param member:
    :return:
    """
    return server_data[member.id].deep_score, member.joined_at


def is_timeout_prolongation_log(
    message: discord.Message, target_member_ids: list[int]
) -> bool:
    """
    IMPORTANT: THIS WILL NEED UPDATING IF THERE IS A CHANGE IN THE LOGGING FORMAT

    Check if the message is a timeout prolongation log.
    :param message:
    :param target_member_ids:
    :return:
    """
    if message.author.id != ELARA_LOGGER_ID or not message.embeds:
        return False
    for embed in message.embeds:
        if (
            embed.title != "Member Timeout: Updated"
            or not any(
                str(memb_id) in embed.fields[0].value for memb_id in target_member_ids
            )
            or str(bot.user.id) not in embed.fields[1].value
            or embed.fields[3].value != ROLE_TIMEOUT_REASON
        ):
            return False
    return True


class DiscordConnectionErrorFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        """
        Filter out specific known network errors from discord.py logs.
        These are unavoidable for my home network and irrelevant to the bot's functionality.
        """
        if record.exc_info is None:
            return True

        exc_type = record.exc_info[0]
        error_types = (
            aiohttp.client_exceptions.ClientConnectorError,
            aiohttp.client_exceptions.WSServerHandshakeError,
            socket.gaierror,
        )

        return not (isinstance(exc_type, type) and issubclass(exc_type, error_types))


for logger_name in ("discord.client", "discord.gateway", "discord.http", "discord"):
    logging.getLogger(logger_name).addFilter(DiscordConnectionErrorFilter())


async def _smart_timeout(
    member: discord.Member,
    duration: datetime.timedelta | None,
    reason: str,
    message: str | None,
) -> bool:
    """
    Apply a smart timeout that respects other moderators' decisions

    :param member: The member to apply the timeout to.
    :param duration: The timedelta object representing the new timeout duration.
    :param reason: The reason for the timeout.
    :param message: An optional message to send to the user if the timeout is applied.
    """
    current_duration: datetime.timedelta = (
        member.timed_out_until - discord.utils.utcnow()
        if member.timed_out_until
        else datetime.timedelta()
    )

    can_update: bool = True
    if current_duration > datetime.timedelta():
        try:
            async for entry in member.guild.audit_logs(
                limit=None,
                oldest_first=False,
                action=discord.AuditLogAction.member_update,
            ):
                if entry.target.id == member.id and (
                    getattr(entry.before, "timed_out_until", None)
                    or getattr(entry.after, "timed_out_until", None)
                ):
                    can_update = (
                        entry.user.id == member.guild.me.id
                        or duration is not None
                        and duration > current_duration
                    )
                    break
        except discord.errors.Forbidden:
            logger.warning(
                "Unable to preserve moderator-issued timeouts — missing audit log permissions",
                guild_id=member.guild.id,
            )

    if can_update:
        try:
            await member.timeout(duration, reason=reason)
            if message is not None:
                await dm_member(member, message, member.guild.id)
            return True
        except discord.errors.Forbidden:
            logger.warning(
                f'Forbidden to set timeout for member "{member.display_name}" (id={member.id}).',
                guild_id=member.guild.id,
            )
    return False


async def _day_change_for_guild(guild: discord.Guild) -> None:
    """
    Perform the daily update for a single guild, refreshing scores, roles and channels.
    :param guild:
    :return:
    """
    async with data_lock:
        # Reloaded per guild, since other handlers write between guilds.
        data: FullDataType = await load_data()

        # Create a snapshot of the member list to prevent race conditions
        members: list[discord.Member] = []

        for member in guild.members:
            if member.id not in data[guild.id]:
                await _on_member_join_impl(member, data, guild)
            # Bots cannot vote or use the Justice Toolbox, so they are neither part of the
            # community the scores scale by nor candidates for the justices.
            if not member.bot:
                members.append(member)
        for member_id in data[guild.id]:
            if data[guild.id][member_id].shallow_score > 0:
                data[guild.id][member_id].deep_score += fractions.Fraction(
                    math.sqrt(data[guild.id][member_id].shallow_score)
                ) / (len(members) ** (fractions.Fraction(1, 3)))
                data[guild.id][member_id].shallow_score = fractions.Fraction(0)
            elif data[guild.id][member_id].shallow_score < 0:
                data[guild.id][member_id].deep_score += data[guild.id][
                    member_id
                ].shallow_score
                data[guild.id][member_id].shallow_score /= fractions.Fraction(4, 1)
                if data[guild.id][member_id].shallow_score > fractions.Fraction(
                    -1, 100
                ):
                    data[guild.id][member_id].shallow_score = fractions.Fraction(0)
            elif data[guild.id][member_id].deep_score > fractions.Fraction(1, 10):
                data[guild.id][member_id].deep_score -= fractions.Fraction(1, 128)

            # Apply credibility decay
            data[guild.id][member_id].credibility = max(
                fractions.Fraction(0),
                data[guild.id][member_id].credibility
                - CREDIBILITY_DECAY * CREDIBILITY_RATIO,
            )

        # Calculate justices
        justices: list[discord.Member] = []
        if len(data[guild.id].keys()) >= JUSTICE_COUNT * 5:
            justices = sorted(
                members,
                key=lambda memb: justice_score(data[guild.id], memb),
                reverse=True,
            )[:JUSTICE_COUNT]
            if (
                data[guild.id][justices[-1].id].deep_score
                <= JUSTICE_DEEP_SCORE_REQUIREMENT
            ):
                justices = []
        # Saved before acting on Discord, and each action's record as it is taken, so that
        # neither a failure nor a power cut partway leaves Discord changed and the data not.
        await save_data(data)

        log_deletions: list[int] = []
        for member_id in data[guild.id]:
            member = guild.get_member(member_id)

            if member is not None:
                await set_justice_role(member, [j.id for j in justices])

            # Timeout members that are missing required roles
            if member is not None and not member.bot:
                member_role_ids: set[int] = set(rl.id for rl in member.roles)
                if not all(
                    member_role_ids & role_category
                    for role_category in GUILDS[member.guild.id].required_roles
                ):
                    now = discord.utils.utcnow()
                    original_timeout_seconds: float = (
                        (member.timed_out_until - now).total_seconds()
                        if member.timed_out_until is not None
                        and member.timed_out_until > now
                        else 0.0
                    )
                    was_timed_out: bool = (
                        original_timeout_seconds
                        > TIMEOUT_NOTIFICATION_THRESHOLD.total_seconds()
                    )

                    if data[guild.id][member_id].suspended_timeout is None:
                        if await _smart_timeout(
                            member,
                            MISSING_ROLE_TIMEOUT_DURATION,
                            ROLE_TIMEOUT_REASON,
                            MISSING_ROLE_MESSAGE(was_timed_out, guild.name),
                        ):
                            data[guild.id][
                                member_id
                            ].suspended_timeout = original_timeout_seconds
                            await save_data(data)
                    elif await _smart_timeout(
                        member,
                        MISSING_ROLE_TIMEOUT_DURATION,
                        ROLE_TIMEOUT_REASON,
                        None,
                    ):
                        log_deletions.append(member_id)

    # Nothing below touches the data, so it runs unlocked.

    # Make a leaderboard of the five justices
    message_content: str = ""
    i: int
    for i, justice_member in enumerate(justices):
        message_content += f"{i + 1}. {justice_member.mention}\n"
    if not message_content:
        message_content = "No justices have been determined yet."

    try:
        justice_channel_category: discord.CategoryChannel | None = discord.utils.get(
            guild.categories, name=JUSTICE_CHANNEL_CATEGORY
        )
        if justice_channel_category is None:
            justice_channel_category = await guild.create_category(
                JUSTICE_CHANNEL_CATEGORY
            )
            assert justice_channel_category is not None
        justice_channel: discord.TextChannel | None = discord.utils.get(
            justice_channel_category.text_channels, name=JUSTICE_CHANNEL_NAME
        )
        found: bool = False
        previous_justice_ids: set[int] = set()
        if justice_channel is None:
            bot_role: discord.Role | None = guild.self_role
            assert bot_role is not None, (
                f"No role is managed by the bot in guild '{guild.name}'."
            )
            overwrites: dict[discord.Role, discord.PermissionOverwrite] = {
                guild.default_role: discord.PermissionOverwrite(
                    send_messages=False,
                    create_public_threads=False,
                    create_private_threads=False,
                ),
                # The bot's access must not depend on what @everyone is allowed.
                bot_role: discord.PermissionOverwrite(
                    read_messages=True,
                    read_message_history=True,
                    send_messages=True,
                    manage_messages=True,
                ),
            }
            # Discord refuses a new channel whose overwrites set a permission the bot lacks in
            # the guild. The bot cannot grant itself such a permission, and @everyone, whose
            # permissions the bot shares, lacks it too, so leaving it out changes nothing.
            bot_permissions: discord.Permissions = guild.me.guild_permissions
            justice_channel = await justice_channel_category.create_text_channel(
                JUSTICE_CHANNEL_NAME,
                overwrites={
                    target: discord.PermissionOverwrite(
                        **{
                            name: value
                            for name, value in overwrite
                            if value is not None and getattr(bot_permissions, name)
                        }
                    )
                    for target, overwrite in overwrites.items()
                },
            )
        else:
            async for message in justice_channel.history():
                if message.author == bot.user:
                    previous_justice_ids = set(message.raw_mentions)
                if not found and message.content != message_content:
                    await message.delete()
                else:
                    found = True
        if not found:
            # Only mention the justices that aren't in previous_justice_ids
            await justice_channel.send(
                message_content,
                allowed_mentions=discord.AllowedMentions(
                    users=[
                        discord.Object(id=justice_id)
                        for justice_id in set(justice.id for justice in justices)
                        - previous_justice_ids
                    ]
                ),
            )
    except discord.errors.Forbidden:
        logger.warning(
            f"Unable to update the justice list in `#{JUSTICE_CHANNEL_NAME}`",
            guild_id=guild.id,
        )

    # Purge the polls channel, but only if the guild has it enabled
    if GUILDS[guild.id].purge_polls:
        polls_channel: discord.TextChannel | None = discord.utils.get(
            guild.text_channels, name="polls"
        )
        if polls_channel is not None:
            try:
                deleted_count: int = len(
                    await polls_channel.purge(
                        after=datetime.datetime(year=2024, month=7, day=14),
                        check=lambda msg: msg.poll is None
                        and not msg.pinned
                        and not msg.content.startswith("[POLL]"),
                        bulk=True,
                        limit=None,
                        oldest_first=True,
                        reason="Clean up non-poll messages.",
                    )
                )
                if deleted_count > 0:
                    logger.info(
                        f"Deleted {deleted_count} non-poll messages in the polls channel.",
                        guild_id=guild.id,
                    )
            except discord.errors.Forbidden:
                logger.warning(
                    "Unable to purge polls channel `#polls`", guild_id=guild.id
                )
    logger.info("Data update complete.", guild_id=guild.id)

    if GUILDS[guild.id].logger.enabled:
        await asyncio.sleep(30)

        logger_channel: discord.TextChannel | None = discord.utils.get(
            guild.text_channels, name=GUILDS[guild.id].logger.channel_name
        )
        if logger_channel is not None:
            try:
                # Use the day_change_time of today as the after parameter
                deleted = await logger_channel.purge(
                    after=datetime.datetime.combine(
                        datetime.date.today(), DAY_CHANGE_TIME
                    ),
                    check=lambda msg: is_timeout_prolongation_log(msg, log_deletions),
                    bulk=True,
                    limit=None,
                    reason="Clean up timeout logs.",
                )
                logger.info(
                    f"Deleted {len(deleted)} role timeout prolongation logs from the logger channel.",
                    guild_id=guild.id,
                )
            except discord.errors.Forbidden:
                logger.warning(
                    f"Unable to purge logger channel `#{GUILDS[guild.id].logger.channel_name}`",
                    guild_id=guild.id,
                )
        else:
            logger.warning(
                f"Unable to access logger channel `#{GUILDS[guild.id].logger.channel_name}`",
                guild_id=guild.id,
            )


@tasks.loop(time=DAY_CHANGE_TIME)
async def day_change() -> None:
    """
    Loop that runs every day to update the data and assign roles.
    :return:
    """
    if shutdown_event.is_set():
        logger.info("Shutdown requested. Skipping day change.", guild_id=None)
        return
    async with data_lock:
        # It runs once a day: at midnight, or once the bot is back after a midnight it was down
        # for.
        latest_day_change: datetime.datetime | None = last_day_change()
        if (
            latest_day_change is not None
            and latest_day_change.date() >= datetime.date.today()
        ):
            return
        logger.info("Day change has started.")
        if not os.path.exists(DATA_BACKUP_DIRECTORY):
            os.makedirs(DATA_BACKUP_DIRECTORY)
        backup_file: str = (
            DATA_BACKUP_DIRECTORY
            + f"/{datetime.datetime.now().strftime(SNAPSHOT_NAME_FORMAT)}"
        )
        # Only data checked to be the bot's own is kept.
        write_file(backup_file, read_store(DATA_FILE))

    failed_guilds: list[int] = []
    for g_id in GUILDS:
        if shutdown_event.is_set():
            logger.info("Shutdown requested. Halting day change.", guild_id=None)
            return

        # Looked up at each run: a new gateway session replaces every guild discord.py keeps.
        guild: discord.Guild | None = bot.get_guild(g_id)
        if guild is None:
            failed_guilds.append(g_id)
            logger.error("Guild not found - bot not in server.", guild_id=g_id)
            continue
        try:
            # Members load after the guild at a new session, and can time out at startup.
            if not guild.chunked:
                await guild.chunk()
            await _day_change_for_guild(guild)
        except Exception:
            failed_guilds.append(guild.id)
            logger.exception("Day change failed.", guild_id=guild.id)

    if failed_guilds:
        logger.error(
            f"Day change complete for {len(GUILDS) - len(failed_guilds)} of "
            f"{len(GUILDS)} guilds.",
            guild_id=None,
        )
    else:
        logger.info("Full day change complete.", guild_id=None)


async def answers(url: str) -> bool:
    """
    Whether a server answers.
    :param url:
    :return:
    """
    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10)
        ) as session:
            async with session.get(url) as response:
                return response.ok
    except (aiohttp.ClientError, asyncio.TimeoutError):
        return False


@tasks.loop(minutes=1)
async def watch_connection() -> None:
    """
    Loop that checks in with the down alert while the bot is connected to Discord and has caught
    up. Otherwise it says nothing, and the alert reports the silence. While the bot is not
    connected, the loop looks for Discord to be back in reach, for the bot to connect at once.
    :return:
    """
    global discord_reachable
    # The latency is infinite once the connection is lost.
    if math.isfinite(bot.latency):
        discord_reachable = True
        if HEALTHCHECK_URL and waiting_messages is None:
            await answers(HEALTHCHECK_URL)
        return
    was_reachable: bool = discord_reachable
    discord_reachable = await answers("https://discord.com/api/v10/gateway")
    # If Discord can be reached all along and still takes no connection, discord.py's growing
    # waits are the right ones.
    if discord_reachable and not was_reachable and not math.isfinite(bot.latency):
        logger.info("Discord is back in reach. Connecting now.", guild_id=None)
        bot.connect_now()


# When a user updates their roles, check if they have the required roles
@bot.event
async def on_member_update(before: discord.Member, after: discord.Member):
    """
    Event that runs when a member updates their roles, checking if they have the required roles.
    :param before:
    :param after:
    :return:
    """
    if before.roles == after.roles or after.guild.id not in GUILDS:
        return
    if not all(
        set(rl.id for rl in before.roles) & role_category
        for role_category in GUILDS[before.guild.id].required_roles
    ) and all(
        set(rl.id for rl in after.roles) & role_category
        for role_category in GUILDS[after.guild.id].required_roles
    ):
        assert before.id == after.id
        async with data_lock:
            data: FullDataType = await load_data()
            if after.id not in data[after.guild.id]:
                await _on_member_join_impl(after, data, after.guild)
            if data[after.guild.id][after.id].suspended_timeout is not None:
                if data[after.guild.id][after.id].suspended_timeout > 0.0:
                    duration = datetime.timedelta(
                        seconds=data[after.guild.id][after.id].suspended_timeout
                    )
                    await _smart_timeout(
                        after,
                        duration,
                        "Resume timeout from before role-acquisition obligation.",
                        TIMEOUT_RESUME_MESSAGE(after.guild.name, duration),
                    )
                else:
                    await _smart_timeout(
                        after,
                        None,
                        "Acquired necessary roles.",
                        ROLE_RESTORATION_MESSAGE(after.guild.name),
                    )
                data[after.guild.id][after.id].suspended_timeout = None
                await save_data(data)


@bot.event
async def on_guild_join(guild: discord.Guild) -> None:
    """
    Event that runs when the bot joins a new guild, setting the bot's nickname.
    :param guild:
    """
    await update_bot_nickname(guild)
    if guild.id not in GUILDS:
        logger.info(
            f"Joined new guild—add it to {CONFIG_FILE} if you want the bot to work here.",
            guild_id=guild.id,
        )


async def shutdown() -> None:
    """
    Gracefully shuts down the bot.
    """
    logger.debug("Waiting to acquire data_lock...", guild_id=None)
    await data_lock.acquire()
    logger.debug("Data lock acquired; closing bot...", guild_id=None)
    # Ending the task that runs the bot closes the Discord connection on its way out. Closing the
    # bot alone would leave that task waiting out the pause before its next attempt to reconnect,
    # up to 17 minutes when the internet is down.
    bot_task.cancel()


def signal_handler() -> None:
    """
    Signal handler for SIGTERM.
    """
    logger.info(
        "SIGTERM Received—Shutting Down".center(
            shutil.get_terminal_size().columns, "="
        ),
        guild_id=None,
    )
    shutdown_event.set()
    asyncio.get_running_loop().create_task(shutdown())


@bot.event
async def setup_hook() -> None:
    """
    Runs once, in the task that runs the bot, before it connects to Discord.
    """
    global bot_task
    bot_task = asyncio.current_task()
    # Registered with the event loop, since a handler set with signal.signal does not wake it: an
    # idle bot would only begin to shut down at its next heartbeat.
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, signal_handler)
    if not SETTING_UP:
        watch_connection.start()


# Run the bot
try:
    bot.run(TOKEN, log_handler=console_handler, log_formatter=formatter)
except asyncio.CancelledError:
    logger.info(
        "Shutdown Complete".center(shutil.get_terminal_size().columns, "="),
        guild_id=None,
    )
if startup_failed or SETTING_UP and not setup_complete:
    sys.exit(1)
