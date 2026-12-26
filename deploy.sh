#!/bin/bash

# Installs the checkout it is in on the Pi and restarts the bot. kams-bot-deploy@.service
# runs it, as the bot's user, from a fresh clone of main.
set -e

cd "$(dirname "$0")"
CHECKOUT=$PWD
BOT_DIR=$HOME/KaMS-Club-Bot
USER=$(whoami)

# The requirements are the step most likely to fail, so they come first: the bot keeps running
# until they are there.
if [ ! -d "$BOT_DIR/venv" ]; then
  python3.12 -m venv "$BOT_DIR/venv"
fi
"$BOT_DIR/venv/bin/pip" install --upgrade pip
"$BOT_DIR/venv/bin/pip" install -r requirements.txt

sudo systemctl stop kams-bot@$USER.service

rm -rf "$BOT_DIR/src" "$BOT_DIR/ip-updater" "$BOT_DIR/monitor"
cp -r src ip-updater monitor "$BOT_DIR/"

UNITS_CHANGED=false
for unit in *.service *.timer ip-updater/*.service ip-updater/*.timer; do
  if ! cmp -s "$unit" "/etc/systemd/system/$(basename "$unit")"; then
    echo "$(basename "$unit") has changed, updating..."
    sudo cp "$unit" /etc/systemd/system/
    UNITS_CHANGED=true
  fi
done
if [ "$UNITS_CHANGED" = true ]; then
  sudo systemctl daemon-reload
  sudo systemctl try-restart ip-updater@$USER.timer
fi

cd "$BOT_DIR"

if [ -s "$CHECKOUT/upgrade_script.sh" ]; then
  bash "$CHECKOUT/upgrade_script.sh"
fi

sudo systemctl enable kams-bot@$USER.service kams-bot-deploy@$USER.service kams-bot-power-cut@$USER.service
sudo systemctl enable --now kams-bot-notify@$USER.timer kams-bot-undervoltage@$USER.timer kams-bot-power-record.service
# A deploy starts the bot even after its restart limit was hit.
sudo systemctl reset-failed kams-bot@$USER.service
sudo systemctl restart kams-bot@$USER.service
