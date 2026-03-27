# Daily Refresh Scheduler (Windows)

This project supports scheduled dataset refresh through:

`scripts/run_daily_refresh.ps1`

## Setup Steps

1. Open **Task Scheduler**.
2. Click **Create Task**.
3. General tab:
- Name: `ACO-MORO Daily Refresh`
- Select `Run whether user is logged on or not`.
4. Triggers tab:
- Add trigger: **Daily**
- Choose preferred time.
5. Actions tab:
- Action: **Start a program**
- Program/script: `powershell.exe`
- Add arguments:
  `-ExecutionPolicy Bypass -File "C:\path\to\multimodal_project\scripts\run_daily_refresh.ps1"`
- Start in:
  `C:\path\to\multimodal_project`
6. Settings tab:
- Enable retry on failure (for example every 30 minutes, up to 3 attempts).

## Logs

Refresh output is appended to:

`logs/data_refresh.log`

## Manual Run

From project root:

```powershell
python main.py --sync-data
```

