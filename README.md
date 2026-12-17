# PhotoDiff

PhotoDiff compares two photos in the browser. A Python service aligns the comparison photo onto the original, marks what changed, and builds a PDF report. Photos stay in memory for the comparison and are not written into the app's files or logs. Clear photos, or replacing a photo, drops them immediately. Closing the tab leaves them until the timer: 15 minutes locally, 2 minutes with `PHOTODIFF_PROFILE=public`. Reloading the page keeps the result. A PDF or ZIP exists only when you download it.

Accepted photos are JPEG, PNG, WEBP, BMP, and HEIC. The longest edge defaults to 8192 px locally. Progress uses a server-sent event stream.

## Run it locally

Use two terminals from this directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-dev.txt
cd backend
uvicorn photodiff.main:app --reload --port 8000
```

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server proxies `/api` to port 8000.

To serve the built UI and the API on one port:

```bash
cd frontend && npm install && npm run build
cd ../backend && uvicorn photodiff.main:app --port 8000
```

Then open http://localhost:8000.

Python 3.10 or newer. On Debian, OpenCV's wheel needs `libglib2.0-0`. The browser UI does not need Tk.

## How a comparison works

1. Drop an original photo and a comparison photo.
2. Choose sensitivity (0 finds only strong changes, 100 finds faint ones), noise suppression, whether to ignore lighting, and a working size.
3. Optionally draw rectangles on the comparison photo for timestamps, borders, or watermarks to ignore.
4. Compare. Progress arrives over a server-sent event stream. Balanced and Full show a fast preview first. You can add up to 10 comparison photos.
5. Inspect the original, the comparison, and the red highlight together. The highlight strength slider fades the red. Arrow keys step through the change list. Zoom and pan stay linked across the three photos. Compare in place skips the warp.
6. Download the overlay, the heatmap, or a five-page PDF.

Alignment tries AKAZE features and a homography first, then an affine fit, then a translation. If none of those beats comparing the photos in place, same-size photos are compared on their shared pixel grid. Different frames that cannot be aligned stop with a message, unless you turn on "Compare even if alignment fails."

Working sizes are the longest edge: Fast 1280, Balanced 2048, Full up to 4096. Larger files are reduced to that size for the comparison. Files over 25 MB or over 12000 px on a side are rejected.

## Tests

```bash
cd backend
pytest
```

## One container

```bash
docker build -t photodiff .
docker run --rm -p 8000:8000 photodiff
```

## A public demo later

This repo does not deploy anything. The same container can sit behind the proxy that already serves statemachinelogicllc.com, on a name such as `diff.statemachinelogicllc.com`.

For that host, set `PHOTODIFF_PROFILE=public`. That profile uses an 8 MB upload cap, a 4096 px edge, one comparison at a time, a 2 minute expiry, and Fast as the working size. Any of `MAX_UPLOAD_MB`, `MAX_EDGE`, `MAX_CONCURRENT`, `JOB_TTL_SECONDS`, and `CORS_ORIGINS` still override a single value.

Run one Uvicorn worker. The server keeps the pictures only in that process, and only until the tab closes, Clear photos is used, or the timer expires. Image responses are `Cache-Control: no-store`. A job URL without the browser's session cookie does not return the photos. Terminate TLS at the proxy. There are no accounts and no saved comparisons.

## Desktop script

The previous Tkinter script, `photo_diff.py`, remains in git history at `aa19af7`. This web app replaces it.
