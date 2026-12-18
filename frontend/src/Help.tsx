export function Help() {
  return (
    <main className="help-page">
      <article>
        <p className="help-kicker">Help</p>
        <h1>How to use PhotoDiff</h1>
        <p className="help-lead">
          PhotoDiff lines up two photos and marks what changed. Drop the pictures, press Compare, and review the highlight.
        </p>

        <section className="privacy" aria-labelledby="privacy-title">
          <h2 id="privacy-title">Photos are not stored</h2>
          <p>
            The pictures stay in memory for the comparison. PhotoDiff does not save them to disk, does not keep an account, and does not write the image bytes into its log.
          </p>
          <ul>
            <li>Clear photos deletes every comparison in the batch immediately.</li>
            <li>Replacing a photo deletes the current comparison immediately.</li>
            <li>Closing the tab leaves the pictures only until the timer: 15 minutes on a local server, 2 minutes on the public site. The timer starts when that comparison starts running.</li>
            <li>Reloading the page can show the result again while the timer is still going. The file pickers come back empty.</li>
          </ul>
        </section>

        <section>
          <h2>Compare</h2>
          <ol>
            <li>Click the Original box to browse, or drop a photo on it. JPEG, PNG, WEBP, BMP, and HEIC are accepted.</li>
            <li>Drop the comparison the same way. You can add extra comparison photos: 4 in total locally, 3 on the public site. Each one is listed under the review. Choose a row to open it.</li>
            <li>Press Compare, directly under the two photos. Balanced and Full show a fast preview, then the full result. Sensitivity, noise, lighting, working size, and alignment sit below the button when you want a different result.</li>
          </ol>
          <p>
            A local photo can be up to 25 MB, with a longest edge of 8192 px. The public site allows 8 MB and 4096 px. Larger photos that are still under the edge limit are reduced to the working size.
          </p>
        </section>

        <section>
          <h2>Settings</h2>
          <dl>
            <dt>Sensitivity</dt>
            <dd>0 keeps only strong changes. 100 keeps faint ones.</dd>
            <dt>Noise suppression</dt>
            <dd>Higher hides JPEG grit and tiny specks. Lower keeps faint detail.</dd>
            <dt>Ignore lighting</dt>
            <dd>On by default. PhotoDiff matches the overall lightness before it looks for changes. Turn it off when the brightness change is what you want to see.</dd>
            <dt>Working size</dt>
            <dd>Fast is 1280 px, Balanced is 2048 px, and Full is up to 4096 px along the longest edge.</dd>
            <dt>Alignment</dt>
            <dd>Auto tries to line the photos up and keeps a warp only when it helps. Homography, Affine, and Translation each use one model. In place compares the pixels as they are.</dd>
            <dt>Edge tolerance</dt>
            <dd>0 to 3 px. It trims a thin halo so a tiny edge shift is not marked.</dd>
          </dl>
          <p>
            If the photos cannot be lined up, the comparison stops with a message. Turn on “Compare even if alignment fails” to continue anyway. “Compare in place” on the review screen reruns the current pair without a warp.
          </p>
        </section>

        <section>
          <h2>Review</h2>
          <p>
            Review shows the original, the lined-up comparison, and the red highlight together. The strength slider fades the red. Highlight style can be a wash or boxes only. Wipe drags a divider across the two photos. Heatmap shows where the lightness changed.
          </p>
          <p>
            The change list is on the right. Arrow keys move through it. Mark a change Open, Confirmed, or Ignore. Ignore hides it from the review and leaves it out of the PDF. A comment can be up to 300 characters and is printed on the report.
          </p>
          <p>
            Draw areas to ignore for a timestamp, border, or watermark. Drawing stays off until the photos are lined up, because a box on the raw photo would land in the wrong place. In place mode lets you draw before the first compare. After a result, draw on the aligned photo and press Compare again.
          </p>
          <p>Ctrl+O chooses the original. Ctrl+Shift+O chooses the comparison. Ctrl+Enter compares.</p>
        </section>

        <section>
          <h2>Downloads</h2>
          <p>When the comparison is done you can download:</p>
          <ul>
            <li>the overlay and the heatmap</li>
            <li>a CSV or JSON list of the changes</li>
            <li>a ZIP of the original, comparison, overlay, heatmap, and crops</li>
            <li>a five-page PDF: a cover, the original, the comparison, the highlighted changes, and the change list</li>
          </ul>
          <p>
            The PDF uses DejaVu Sans. Accented Latin text is kept. Characters outside that font, including Chinese, Japanese, and Korean, are omitted. The name, image name, summary, and location exist only in the file you download.
          </p>
        </section>

        <p className="help-back">
          <a href="/">Back to compare</a>
        </p>
      </article>
    </main>
  )
}
