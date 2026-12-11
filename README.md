# Supertrend 50% Retest Scanner (DhanHQ + Telegram + GitHub Actions)

Automated 5-minute NSE intraday scanner for the **Supertrend (10, 2.0) + 50% Candle Retest + CPR + VWAP + ADX + 20 EMA** setup with a strict **0.7% target**, **14:15 IST entry cutoff**, and **max 2 alerts per symbol per day**.

## Setup Instructions

1. **Create a Private GitHub Repository** and upload all files from this ZIP archive (preserving the `.github/workflows/scanner.yml` folder structure).
2. **Add GitHub Repository Secrets** (`Settings` -> `Secrets and variables` -> `Actions` -> `New repository secret`):
   - `DHAN_CLIENT_ID`: Your DhanHQ Client ID
   - `DHAN_ACCESS_TOKEN`: Your active DhanHQ Access Token
   - `TG_BOT_TOKEN`: Your Telegram Bot Token from `@BotFather`
   - `TG_CHAT_ID`: Your Telegram Chat ID or Channel ID
3. **Verify Workflow Permissions:** Go to `Settings` -> `Actions` -> `General` -> `Workflow permissions` and ensure **Read and write permissions** is selected so `alert_state.json` can save state between runs.
4. **Test Manually:** Open the **Actions** tab, select **Supertrend 50% Retest Scanner**, and click **Run workflow**.
