# Scheduling the Learning Job

The project has no always-on training loop inside the Trading Runner. Data
collection is continuous (Trading Runner). Training runs on a fixed schedule
with a systemd timer that calls `learning_jobs.py run` once per week.

## Install (Linux, user-level or system-level)

1. Copy the project to `/opt/vpofa` (or edit the paths in the unit file) and
   install the Python packages there:
   `python3 -m venv .venv && .venv/bin/pip install -r "VPOFA v4.0/requirements-dev.txt"`.
2. Copy the two unit files:
   - system-level: `sudo cp deploy/vpofa-learning.* /etc/systemd/system/`
   - user-level: `cp deploy/vpofa-learning.* ~/.config/systemd/user/`
3. Edit `WorkingDirectory`, `User` and `ExecStart` in
   `vpofa-learning.service` to your paths.
4. Enable the timer:
   - system-level: `sudo systemctl daemon-reload && sudo systemctl enable --now vpofa-learning.timer`
   - user-level: `systemctl --user daemon-reload && systemctl --user enable --now vpofa-learning.timer`
5. Check: `systemctl list-timers | grep vpofa` and
   `journalctl -u vpofa-learning.service -n 50`.

## What one scheduled run does

1. Reads the four paper streams from the data source.
2. Trains and evaluates a LightGBM challenger with purged walk-forward.
3. Checks the promotion gates, including paper and shadow evidence.
4. Saves a `learning_runs` row. If all gates pass it creates an approval
   request and a `PromotionRequest` in `awaiting_approval`.

It never changes the champion, never starts shadow mode and never places an
order. The admin still approves the request and runs
`learning_jobs.py activate <request_id> --by <name> --role admin`.

## Starting Shadow Mode (after the job)

```bash
.venv/bin/python "VPOFA v4.0/learning_jobs.py" shadow <model_id> --by <admin> --role admin
```

The Trading Runner (already running) loads the shadow model on its next
cycle. It then evaluates the champion arm and the challenger arm on the same
forward bars, with the same rule, capital, risk config and cost model. No
order is sent. The comparison is in the dashboard (Equity & Drawdown →
Shadow Comparison) and in the next learning job report.

Shadow Mode plus 100 closed challenger shadow trades and the 4-week paper
minimum can take months. This is intended: promotion is slow on purpose.
