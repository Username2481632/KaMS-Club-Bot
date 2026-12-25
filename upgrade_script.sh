# kams-bot-deploy@ runs at boot in place of kams-bot-startup-deploy@.
sudo rm -f /etc/systemd/system/kams-bot-startup-deploy@.service /etc/systemd/system/multi-user.target.wants/kams-bot-startup-deploy@*.service
sudo systemctl daemon-reload
