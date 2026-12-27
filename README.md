# PhotoDiff

PhotoDiff compares two photos in the browser. A Python service lines the comparison photo up with the original, marks what changed, and can build a PDF report. The pictures stay in memory for the session. They are not written into the app's files or logs.

Accepted photos are JPEG, PNG, WEBP, BMP, and HEIC.

A live version of the app is hosted at https://photodiff.statemachinelogicllc.com.

- [Using PhotoDiff](docs/using-photodiff.md) explains the screen, the settings, and what happens to the photos.
- [Running behind a proxy](docs/running-behind-a-proxy.md) is for a later public host. This repository does not deploy anything.

The previous Tkinter script remains in git history at tag `desktop-v1` (`aa19af7`). This web app replaces it.

## Run it locally

Python 3.11 or newer, and Node 22 for the browser UI. On Debian, the OpenCV wheel needs `libglib2.0-0`. Pillow 13, FastAPI 0.168, and Uvicorn 0.57 require 3.11.

From this directory, in one terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-dev.txt
cd backend
uvicorn photodiff.main:app --reload --port 8000 --no-server-header
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server proxies `/api` to port 8000.

To serve the built UI and the API on one port:

```bash
cd frontend && npm install && npm run build
cd ../backend && uvicorn photodiff.main:app --port 8000 --no-server-header
```

Then open http://localhost:8000.

## One container

```bash
docker build -t photodiff .
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --memory 512m -p 8000:8000 photodiff
```

Those run flags were checked with a small comparison and a HEIC decode. Raise `--memory` if a large photo is refused by the kernel. Open http://localhost:8000.

## Tests

```bash
cd backend
pytest
```

GitHub Actions runs the tests, a dependency audit, the UI build, and `docker build` on pull requests.
