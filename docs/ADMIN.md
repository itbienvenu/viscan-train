# VIScan training platform: admin notes

For the person who runs the server. Trainers only need the [README](../README.md).

## Server

The platform runs on the server from `~/viscan-train/src`, with data in `~/viscan-train/data`.

```bash
# deploy or update, from this repo's folder on your PC
rsync -az --delete --exclude .env --exclude .git ./ gashcode@viscan:viscan-train/src/
ssh gashcode@viscan 'cd ~/viscan-train/src && docker compose up -d --build api'
# rebuild the job image after changing images/base/Dockerfile or the SDK
ssh gashcode@viscan 'cd ~/viscan-train/src && docker compose --profile build build base'

# tokens (shown once)
ssh gashcode@viscan docker exec viscan-train python -m viscan_train_server.admin create-token <name>
ssh gashcode@viscan docker exec viscan-train python -m viscan_train_server.admin list-tokens
ssh gashcode@viscan docker exec viscan-train python -m viscan_train_server.admin revoke-token <name>

# datasets: from your PC with an admin token, or copy into data/datasets/<name>/<version>/ on the server
viscan-train dataset-upload malhari v1 ./data/malhari
```

Settings are in `~/viscan-train/src/.env` (see `.env.example`). The public address is a Cloudflare Tunnel:
the `tunnel` service connects out to Cloudflare with `CLOUDFLARE_TUNNEL_TOKEN`, and Cloudflare sends
`ai.viscan.site` to `http://api:8700`. No port is open to the internet. `VT_BIND` is the server's Tailscale IP,
so admins can also reach the API at http://viscan:8700 from the tailnet. A `@reboot` crontab entry starts
everything again after a reboot.

Cloudflare caps a request body at 100 MB and a response that takes more than 100 s to start. Code bundles are
far below that. Upload datasets over Tailscale instead: `viscan-train login --url http://viscan:8700 ...`.

### Limits and safety

- One job at a time, because there is one GPU. Others wait in the queue.
- Each job gets at most `VT_JOB_MEM_LIMIT` of RAM and `max_hours` of time (6 h by default, up to `VT_MAX_HOURS`).
- Job containers do not get the Docker socket and run with `no-new-privileges`. Datasets are mounted
  read-only. They do have internet access, to download base models and pip packages.
- Only admin tokens can upload datasets or choose a custom image.
- The site is public, so every `/v1` route needs a token. `/`, `/v1/health` and `/sdk` are open: they show
  no data. Tokens are 32 random bytes and can be revoked at once. Cloudflare Access can add a login in front
  of the site later.
- Every job keeps its uploaded code (`GET /v1/jobs/<id>/bundle`), so any model can be traced to the code that
  produced it.

## API

All `/v1` routes except `/v1/health` need `Authorization: Bearer <token>`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/health` | runner state and job counts |
| GET | `/v1/me` | who the token belongs to |
| GET | `/v1/datasets` | datasets and versions |
| POST | `/v1/datasets/{name}/{version}` | admin: upload a `.tar.gz` dataset |
| POST | `/v1/jobs` | multipart: `spec` (JSON) and `bundle` (`.tar.gz` of the code) |
| GET | `/v1/jobs`, `/v1/jobs/{id}` | list jobs, one job |
| POST | `/v1/jobs/{id}/cancel` | stop a queued or running job |
| GET | `/v1/jobs/{id}/logs?offset=N` | log text from a byte offset |
| GET | `/v1/jobs/{id}/metrics` | rows written by `log()` |
| GET | `/v1/jobs/{id}/outputs`, `/outputs/file?path=`, `/outputs/archive` | results |
| GET | `/v1/jobs/{id}/bundle` | the exact code that ran |

The job `spec` contains `entry`, `args` (a list or `{"name": value}`), `dataset` (`name` or `name:version`),
`base_model` (passed as `VISCAN_BASE_MODEL`), `gpus` (0 or 1), `max_hours`, `env` and `name`.

## Tests

```bash
cd server
pip install -r requirements.txt httpx pytest requests
python -m pytest tests
```
