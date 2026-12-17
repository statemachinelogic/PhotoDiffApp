# Running PhotoDiff behind a proxy

This repository does not deploy PhotoDiff. The same container used locally can sit behind the proxy that already serves a site, on a name such as `diff.statemachinelogicllc.com`. Terminate TLS at the proxy. Set HSTS there. The app does not send HSTS, because that header breaks `http://127.0.0.1`.

There are no accounts and no saved comparisons.

## Public profile

Start the process with both of these set:

- `PHOTODIFF_PROFILE=public`
- `PHOTODIFF_PUBLIC_ORIGIN=https://diff.statemachinelogicllc.com`

Use the real public origin, including `https`. The public profile refuses to start when `PHOTODIFF_PUBLIC_ORIGIN` is empty. A browser comparison whose `Origin` header is anything else is rejected.

That profile uses:

- an 8 MB limit on each photo
- a 4096 px limit on the longest edge
- one comparison running at a time
- a batch of at most 3 comparisons
- Fast (1280 px) as the working size
- a 2 minute expiry, measured from when the comparison starts running
- API docs turned off

`MAX_UPLOAD_MB`, `MAX_EDGE`, `MAX_CONCURRENT`, `JOB_TTL_SECONDS`, and `CORS_ORIGINS` each override one of those values. Local defaults, when the profile is unset, are 25 MB, 8192 px, 2 comparisons at a time, a batch of 4, Balanced as the working size, and 15 minutes.

## One worker

Run a single Uvicorn worker. The pictures live in that process. More than one worker would split them across processes and the browser would miss jobs.

```bash
uvicorn photodiff.main:app --host 0.0.0.0 --port 8000 --workers 1 --no-server-header \
  --proxy-headers --forwarded-allow-ips 10.0.0.8
```

Replace `10.0.0.8` with the proxy's address. `--no-server-header` keeps the response from advertising Uvicorn. The container image already passes `--workers 1` and `--no-server-header`. Add the proxy flags when you run it:

```bash
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --memory 512m \
  -p 8000:8000 \
  -e PHOTODIFF_PROFILE=public \
  -e PHOTODIFF_PUBLIC_ORIGIN=https://diff.statemachinelogicllc.com \
  photodiff \
  uvicorn photodiff.main:app --host 0.0.0.0 --port 8000 --workers 1 --no-server-header \
  --proxy-headers --forwarded-allow-ips 10.0.0.8
```

The image's own command does not include `--proxy-headers`. The command above replaces it. Raise `--memory` for large photos. The 512 MB value was checked with a small comparison.

The proxy should:

- send `X-Forwarded-Proto: https`
- preserve the public `Host`
- be the only address in `FORWARDED_ALLOW_IPS`

PhotoDiff does not read `X-Forwarded-For` itself. It uses the client address Uvicorn records. Without `--proxy-headers` and `FORWARDED_ALLOW_IPS`, every visitor looks like the proxy. They then share one address, one queue of 4 jobs, and one limit of 30 comparisons a minute.

## Limits that stay in the app

A visitor can have 4 jobs queued or running. That cap is per session cookie and per client address, so dropping the cookie does not open another 4 slots. The process also stops at 12 jobs queued or running.

Each comparison counts as one of the 30 allowed per address per minute. A batch of 3 counts as 3. If the whole batch does not fit, none of it is started and none of the allowance is spent.

Two upload bodies can be buffered at once. A third is refused before it is read.

## Session

The browser gets an `HttpOnly` `SameSite=Strict` cookie named `photodiff_session`. In the public profile that cookie is also `Secure`. A job URL without the cookie does not return the photos. Image responses send `Cache-Control: no-store`.

Clear photos and replacing a photo delete the pictures immediately. Closing the tab leaves them until the timer.
