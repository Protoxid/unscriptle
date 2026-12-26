# Leaving a persona on, day and night

A small rented Linux server is enough: 1 core, 2 GB of memory, 20 GB of disk, Ubuntu 24.04. Your own computer can then be off.

**Only one copy of a persona may run at a time.** Two copies would answer twice and grow two different memories. Stop it on your computer first.

Make the persona in Studio on your own computer before you begin. On the server, `YOUR_IP` is its address.

## 1. Prepare the server

Log in with `ssh root@YOUR_IP`, then:

```bash
apt update && apt upgrade -y
apt install -y git python3-venv ufw unattended-upgrades
ufw allow OpenSSH && ufw --force enable
adduser --system --group --home /opt/persona --shell /bin/bash persona
```

Use a login key instead of a password, and switch password logins off once the key works.

## 2. Install the program

`REPOSITORY` is `https://github.com/Protoxid/unscriptle.git`, or the address of your own copy. A private repository needs its own read-only deploy key on the server.

```bash
sudo -iu persona
git clone REPOSITORY app
python3 -m venv venv
cd app
../venv/bin/pip install -r requirements.txt
exit
```

## 3. Bring the persona over

The persona has a folder of its own; Studio's last page shows where it is. Below, `NAME` is the name of that folder and `FOLDER` its full path. On the server it goes to `/opt/persona/app/characters/NAME`.

The keys are encrypted for your own computer, so make a readable copy for the move. On your own computer, with the persona stopped, from the program's folder (leave out `--persona NAME` if the persona lies loose in the program's folder):

```
ssh root@YOUR_IP mkdir -p /opt/persona/app/characters/NAME
python scripts/maintain.py --persona NAME copy-for-another-computer ../move
scp -r ../move/persona ../move/.env root@YOUR_IP:/opt/persona/app/characters/NAME/
scp -r FOLDER/data root@YOUR_IP:/opt/persona/app/characters/NAME/
```

`data` holds the memory. It opens only with the keys in that copy. **Delete the folder `move` right after:** anyone who has it can read your keys.

Then put an empty file called `lives_elsewhere` into `characters/NAME/data` on your own computer. As long as it is there, the copy left behind does not start, neither from Studio nor by hand. Delete it if the persona comes back for good.

Back on the server:

```bash
cd /opt/persona/app/characters/NAME
chown -R persona:persona /opt/persona/app/characters
chmod 600 .env
chmod -R go-rwx persona data
sed -i 's/\r$//' .env
cd /opt/persona/app
sudo -u persona -H ../venv/bin/python scripts/maintain.py lock-files
```

The last line encrypts the keys again, now for the server's `persona` account. The server finds the only persona there by itself. For a second one, make a second service, and add `--persona NAME` to the commands of both.

## 4. Check it offline

```bash
sudo -iu persona
cd app
../venv/bin/python scripts/run_tests.py --jobs 2
../venv/bin/python agent_runner.py --status
exit
```

The tests should all pass, and the status should show your persona's name.

## 5. Start

```bash
cp /opt/persona/app/deploy/systemd/persona.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now persona
journalctl -u persona -f
```

The log says `[Daemon] Started`. Ctrl+C closes the log, not the persona. Now send `/health` to your bot: the answer comes within seconds. After a restart of the server the persona starts by itself.

## Everyday use

| What | How |
| --- | --- |
| Stop | `systemctl stop persona` finishes what is being sent and saves. This can take minutes |
| Start | `systemctl start persona` |
| See the log | `journalctl -u persona -f` |
| Change a setting | Edit `/opt/persona/app/characters/NAME/.env`, then `systemctl restart persona`. A new key goes in as `NAME=value`; run `lock-files` as in step 3 to encrypt it |
| Update | Stop, then as `persona`: `git pull` and `../venv/bin/pip install -r requirements.txt`, then start |
| Maintenance | Stop, then as `persona`: `../venv/bin/python scripts/maintain.py …`, then start |

## Backups

Copy `data/vault.enc` away regularly, and keep the memory key in a password manager: `python scripts/maintain.py --persona NAME show-memory-key` shows it. Together they are the whole memory; apart, the copy is useless to anyone else.

```
scp root@YOUR_IP:/opt/persona/app/characters/NAME/data/vault.enc .
```

The program can also push the encrypted memory to a branch called `state-NAME` (`state` for a persona loose in the program's folder) of the repository it was cloned from. That needs your own private repository and a deploy key with write access. Never use a public repository or a public fork for it: everyone could download the encrypted memory. Set `PERSONA_BACKUP_MINUTES=60` in `.env`, and give Git a name once, as `persona` in the `app` folder: `git config user.name persona` and `git config user.email persona@localhost`. From then on it refuses to start when another copy has written to that branch.

**To restore,** put `vault.enc` back into an otherwise empty `data` folder, with the same memory key as `DATA_ENCRYPTION_KEY=…` in `.env`. If it came from the `state-NAME` branch, also run in the `app` folder `git fetch origin state-NAME` and `git rev-parse FETCH_HEAD > characters/NAME/data/.state_base`. Without that branch, make an empty file instead: `touch characters/NAME/data/.state_base`.
