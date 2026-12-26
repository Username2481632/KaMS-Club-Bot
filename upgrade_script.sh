#!/bin/bash
set -e

# A file's fingerprint is kept beside it, carried over as it was recorded.
for file in data.json ban_requests.json; do
  if [ -e "$file" ] && [ ! -e "$file.sha256" ]; then
    python3 - "$file" <<'PYTHON'
import os
import sys

path = sys.argv[1]
if "user.sha256" in os.listxattr(path):
    with open(f"{path}.sha256.tmp", "wb") as file:
        file.write(os.getxattr(path, "user.sha256"))
        file.flush()
        os.fsync(file.fileno())
    os.replace(f"{path}.sha256.tmp", f"{path}.sha256")
    os.removexattr(path, "user.sha256")
PYTHON
  fi
done
