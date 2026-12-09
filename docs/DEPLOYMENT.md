# Deployment and runtime guide

## Public product preview

The frontend is a static site: `index.html`, `styles.css` and `app.js`. The repository includes a GitHub Actions workflow at `.github/workflows/deploy-pages.yml`; it publishes only those three files through GitHub Pages after a push to `main` or a manual workflow run. Enable GitHub Pages with **Build and deployment → Source: GitHub Actions** in repository settings. The resulting URL follows `https://<owner>.github.io/<repository>/`.

The public preview uses browser-local storage and is intentionally labelled as a simulation environment. The Python SQLite API is not part of that static deployment. The preview must not imply that local SQLite persistence or model inference is available on the hosted site. The optional Docker/local Python server is for local engineering review only.

## Local application server

Python 3.11 or newer is sufficient; there are no third-party Python dependencies.

```bash
python server.py
```

Open `http://127.0.0.1:8765`. State changes are persisted to `data/safeops_demo.sqlite3`. The API binds to loopback by default.

## Docker

```bash
docker compose up --build
```

Open `http://127.0.0.1:8765`. The SQLite database is stored in the named `safeops-data` volume.

The container binds to `0.0.0.0` for Docker networking. Do not expose this demonstration API directly to the public internet: it has no authentication, tenancy isolation, role-based access or production-grade audit guarantees.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `HOST` | `127.0.0.1` | Bind address; Docker sets `0.0.0.0` internally |
| `PORT` | `8765` | HTTP port |

## Before a real deployment

A production environment needs authenticated operator identities, authorisation, TLS termination, persistent managed storage, server-side immutable audit, input validation aligned to the event schema, rate limiting, backups, retention enforcement, observability, incident response and a separately deployed inference service. RTSP credentials must be handled through a secret manager and must never be placed in browser storage or exported configuration.
