# PhotoDiff

PhotoDiff compares two photos in the browser. A Python service aligns the comparison photo onto the original, marks what changed, and builds a PDF report. Photos stay in memory and are discarded when the job expires.

## Run it locally

Use two terminals from this directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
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
2. Choose sensitivity (0 finds only strong changes, 100 finds faint ones), whether to ignore lighting, and a working size.
3. Optionally draw rectangles on the comparison photo for timestamps, borders, or watermarks to ignore.
4. Compare. The bar follows reading, aligning, exposure matching, finding changes, and preparing images.
5. Inspect the result side by side, with a wipe, as a heatmap, or as boxes. Click a change to zoom to it.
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

For that host, set tighter limits than the local defaults:

- `MAX_UPLOAD_MB` (default 25)
- `MAX_EDGE` (default 12000)
- `MAX_CONCURRENT` (default 2)
- `JOB_TTL_SECONDS` (default 900)
- `CORS_ORIGINS` for any extra browser origin

Run a single Uvicorn worker. Jobs live in that process. Terminate TLS at the proxy. There are no accounts and no saved comparisons.

## Desktop script

The previous Tkinter script, `photo_diff.py`, remains in git history at `aa19af7`. This web app replaces it.
