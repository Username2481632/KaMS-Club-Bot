#!/bin/bash
set -e

# The bot checks in with the down alert itself.
if [ -e /etc/systemd/system/kams-bot-heartbeat@.timer ]; then
  sudo systemctl disable --now "kams-bot-heartbeat@$(whoami).timer"
  sudo rm -f /etc/systemd/system/kams-bot-heartbeat@.timer /etc/systemd/system/kams-bot-heartbeat@.service
  sudo systemctl daemon-reload
fi
# Its address reaches .env with a push, but a deploy at boot can bring this without one.
ADDRESS=~/.config/KaMS-Club-Bot/healthcheck_url
if [ -e "$ADDRESS" ]; then
  if ! grep -q '^HEALTHCHECK_URL=' .env; then
    printf '\nHEALTHCHECK_URL=%s\n' "$(cat "$ADDRESS")" >> .env
    sync .env
  fi
  rm "$ADDRESS"
fi

# A file's fingerprint is kept on the file itself, carried over as it was recorded.
for file in data.json ban_requests.json; do
  if [ -e "$file" ] && [ -e "$file.sha256" ]; then
    python3 -c 'import os, sys; os.setxattr(sys.argv[1], "user.sha256", open(f"{sys.argv[1]}.sha256", "rb").read())' "$file"
    sync "$file"
  fi
  rm -f "$file.sha256"
done
