# Using PhotoDiff

Open the app, drop two photos, and press Compare under the two photo boxes. The original stays on the left side of the review. The comparison and the red highlight sit with it. Zoom and pan stay linked across the three photos. The center of the top banner has Help, which opens this guide in the app, a link to the source repository on GitHub, and a link to the State Machine Logic homepage.

## Photos

Click a photo box to browse, or drop a photo on it. JPEG, PNG, WEBP, BMP, and HEIC are accepted.

The comparison box can take more than one file. Locally that is the main comparison plus up to 3 more, 4 in total. A public host accepts 3 in total. Each extra comparison is listed under the review. Choose a row to open that result. Only one comparison is on screen at a time.

A file over 25 MB is rejected locally. The public profile uses 8 MB. A photo whose longest edge is over 8192 px is rejected locally, or over 4096 px on the public profile. Larger photos that are still under that edge are reduced to the working size before the comparison.

## Settings

Sensitivity runs from 0 to 100. Zero keeps only strong changes. One hundred keeps faint ones.

Noise suppression runs from 0 to 100. Higher hides JPEG grit and tiny specks. Lower keeps faint detail.

Ignore lighting is on by default. PhotoDiff then matches the overall lightness of the two photos before it looks for changes. Turn it off when a brightness change is itself the thing you want to see.

Working size is the longest edge used for the comparison:

- Fast, 1280 px
- Balanced, 2048 px
- Full, up to 4096 px

Balanced and Full show a fast preview first, then replace it with the requested size.

Alignment chooses how the comparison is lined up:

- Auto tries a homography, then an affine fit, then a translation. It keeps a warp only when that lines the photos up better than leaving them as they are.
- Homography, Affine, and Translation each use that one model.
- In place compares the photos on the shared pixel grid and does not warp.

If none of the models lines the photos up, the comparison stops with a message. Turn on "Compare even if alignment fails" to letterbox the comparison and continue. "Compare in place" on the review screen reruns the current pair without a warp.

Edge tolerance runs from 0 to 3 px. It trims a thin halo around a change so a small shift in the edge is not marked.

## Ignore boxes

Use "Draw areas to ignore" for a timestamp, a border, or a watermark that should not count as a change.

The control stays off until the photos have been lined up, because a box drawn on the raw comparison would land in the wrong place after alignment. In place mode is the exception: you can draw before the first compare, since nothing is warped.

After a result, draw on the aligned comparison, then press Compare again. The boxes are sent with that rerun.

## Review

Review shows the original, the aligned comparison, and the red highlight. The strength slider fades the red. Highlight style can be a red wash or boxes only.

Wipe drags a divider across the two photos. Heatmap shows where the lightness changed. The toolbar switches among these views.

The change list is on the right. Arrow keys move through it. Each change can be Open, Confirmed, or Ignore. Ignore hides it from the review and leaves it out of the PDF list. A comment can be up to 300 characters and is printed on the report.

Ctrl+O chooses the original. Ctrl+Shift+O chooses the comparison. Ctrl+Enter compares.

## Downloads

When the comparison is done you can download:

- the overlay
- the heatmap
- a CSV or JSON list of the changes
- a ZIP of the original, comparison, overlay, heatmap, and crops
- a five-page PDF: a cover, the original, the comparison, the highlighted changes, and the change list

The PDF uses DejaVu Sans, so accented Latin text is kept. Characters outside that font, including Chinese, Japanese, and Korean, are omitted.

The report fields are your name, an image name, a summary, and a location. They exist only in the file you download.

## What happens to the photos

PhotoDiff keeps the pictures in memory in the one server process. It does not write them to disk or put the image bytes in the log.

Clear photos deletes every comparison in the current batch, not only the one on screen. Replacing the original or the comparison deletes the current job. Cancel stops a comparison that is still running.

Closing the tab does not delete the job immediately. It stays until the timer: 15 minutes locally, 2 minutes with the public profile. The timer starts when that comparison starts running. A rerun starts the timer again.

Reloading the page restores the result for that job. The file pickers are empty, and Compare runs the comparison again from the bytes the server still has. If the timer has already expired, the result is gone.
