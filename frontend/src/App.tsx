import { useEffect, useRef, useState, type RefObject } from "react"
import { createJob, cropUrl, downloadReport, fetchJob, imageUrl, stageLabel } from "./api"
import type { ExcludeRect, Job, Mode } from "./types"
import { Viewer } from "./Viewer"

export function App() {
  const [original, setOriginal] = useState<File | null>(null)
  const [comparison, setComparison] = useState<File | null>(null)
  const originalUrl = useObjectUrl(original)
  const comparisonUrl = useObjectUrl(comparison)
  const [sensitivity, setSensitivity] = useState(50)
  const [ignoreLighting, setIgnoreLighting] = useState(true)
  const [working, setWorking] = useState("balanced")
  const [allowUnaligned, setAllowUnaligned] = useState(false)
  const [excludeMode, setExcludeMode] = useState(false)
  const [excludeRects, setExcludeRects] = useState<ExcludeRect[]>([])
  const [mode, setMode] = useState<Mode>("side")
  const [job, setJob] = useState<Job | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [selectedId, setSelectedId] = useState<number | null>(null)
  const [report, setReport] = useState({ name: "", imageName: "", summary: "", location: "" })
  const [saving, setSaving] = useState(false)
  const originalInput = useRef<HTMLInputElement>(null)
  const comparisonInput = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  const running = job?.status === "queued" || job?.status === "running"
  const result = job?.status === "done" ? job.result : null
  const aligned = Boolean(result?.alignment.applied && result.alignment.method !== "none")

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null
      if (target?.closest("input, textarea")) return
      if (!(event.ctrlKey || event.metaKey)) return
      const key = event.key.toLowerCase()
      if (key === "enter") {
        event.preventDefault()
        void runCompare()
      } else if (key === "o" && event.shiftKey) {
        event.preventDefault()
        comparisonInput.current?.click()
      } else if (key === "o") {
        event.preventDefault()
        originalInput.current?.click()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  })

  function chooseOriginal(file: File | null) {
    if (!file) return
    if (result && !window.confirm("Replacing the original clears the current result. Continue?")) return
    abortRef.current?.abort()
    setOriginal(file)
    setJob(null)
    setNotice(null)
    setSelectedId(null)
  }

  function chooseComparison(file: File | null) {
    if (!file) return
    abortRef.current?.abort()
    setComparison(file)
    setJob(null)
    setNotice(null)
    setSelectedId(null)
  }

  async function runCompare() {
    if (!original || !comparison || running) return
    setNotice(null)
    setSelectedId(null)
    abortRef.current?.abort()
    const abort = new AbortController()
    abortRef.current = abort
    try {
      const created = await createJob({
        original,
        comparison,
        sensitivity,
        ignoreLighting,
        working,
        allowUnaligned,
        exclude: excludeRects,
      })
      setJob(created)
      let current = created
      while (!abort.signal.aborted && current.status !== "done" && current.status !== "error") {
        await delay(300)
        current = await fetchJob(created.id)
        if (!abort.signal.aborted) setJob(current)
      }
      if (current.status === "error") setNotice(current.error?.message ?? "Comparison failed.")
      if (current.status === "done") setMode(current.result?.differences.length ? "boxes" : "side")
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Comparison failed.")
    }
  }

  async function saveReport() {
    if (!job || job.status !== "done") return
    setSaving(true)
    try {
      await downloadReport(job.id, report)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "The report could not be built.")
    } finally {
      setSaving(false)
    }
  }

  const serverOriginal = job?.status === "done" && aligned ? imageUrl(job.id, "original") : originalUrl
  const serverComparison = job?.status === "done" && aligned ? imageUrl(job.id, "comparison") : comparisonUrl
  const overlay = job?.status === "done" ? imageUrl(job.id, "overlay") : null
  const heatmap = job?.status === "done" ? imageUrl(job.id, "heatmap") : null
  const regions = result?.differences ?? []

  return (
    <div className="app">
      <header>
        <div>
          <p className="brand">PhotoDiff</p>
          <p className="tag">Compare two photos and mark what changed.</p>
        </div>
        <button className="primary" disabled={!original || !comparison || running} onClick={() => void runCompare()}>
          {running ? "Comparing" : "Compare"}
        </button>
      </header>
      <aside className="side">
        <DropZone
          title="Original"
          file={original}
          inputRef={originalInput}
          onFile={chooseOriginal}
        />
        <DropZone
          title="Comparison"
          file={comparison}
          inputRef={comparisonInput}
          onFile={chooseComparison}
        />
        <label className="field">
          Sensitivity {sensitivity}
          <input
            type="range"
            min={0}
            max={100}
            value={sensitivity}
            onChange={(event) => setSensitivity(Number(event.target.value))}
          />
          <span className="hint">Higher finds fainter changes. The number is 0 to 100.</span>
        </label>
        <label className="check">
          <input type="checkbox" checked={ignoreLighting} onChange={(event) => setIgnoreLighting(event.target.checked)} />
          Ignore lighting
        </label>
        <label className="field">
          Working size
          <select value={working} onChange={(event) => setWorking(event.target.value)}>
            <option value="fast">Fast, 1280 px</option>
            <option value="balanced">Balanced, 2048 px</option>
            <option value="full">Full, up to 4096 px</option>
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={allowUnaligned} onChange={(event) => setAllowUnaligned(event.target.checked)} />
          Compare even if alignment fails
        </label>
        <label className="check">
          <input type="checkbox" checked={excludeMode} onChange={(event) => setExcludeMode(event.target.checked)} />
          Draw areas to ignore
        </label>
        {excludeRects.length > 0 && (
          <ul className="excludes">
            {excludeRects.map((rect, index) => (
              <li key={rect.id}>
                Area {index + 1}
                <button
                  type="button"
                  onClick={() => setExcludeRects(excludeRects.filter((item) => item.id !== rect.id))}
                >
                  Remove
                </button>
              </li>
            ))}
          </ul>
        )}
        <p className="hint">Ctrl+O original, Ctrl+Shift+O comparison, Ctrl+Enter compare.</p>
      </aside>
      <main>
        <div className="toolbar">
          {(["side", "wipe", "heat", "boxes"] as Mode[]).map((item) => (
            <button key={item} className={mode === item && !excludeMode ? "on" : ""} onClick={() => { setMode(item); setExcludeMode(false) }}>
              {item === "side" ? "Side by side" : item === "wipe" ? "Wipe" : item === "heat" ? "Heatmap" : "Boxes"}
            </button>
          ))}
        </div>
        {running && (
          <div className="progress" role="status">
            <span>{stageLabel(job?.stage ?? "queued")}</span>
            <div><span style={{ width: `${job?.percent ?? 0}%` }} /></div>
          </div>
        )}
        {notice && <p className="banner">{notice}</p>}
        {result?.alignment.message && <p className="banner quiet">{result.alignment.message}</p>}
        {result?.resized && <p className="banner quiet">Shown at the working size, which is smaller than the file.</p>}
        {result?.truncated && <p className="banner quiet">Showing the 300 largest changes.</p>}
        {result && (
          <p className="alignment">
            {result.alignment.applied ? "Aligned" : "Not aligned"} · {result.alignment.method}
            {result.alignment.applied ? ` · ${Math.round(result.alignment.confidence * 100)}%` : ""}
          </p>
        )}
        <Viewer
          mode={mode}
          originalUrl={serverOriginal}
          comparisonUrl={serverComparison}
          overlayUrl={overlay}
          heatmapUrl={heatmap}
          regions={regions}
          selectedId={selectedId}
          onSelect={(id) => {
            setSelectedId(id)
            setMode("boxes")
            setExcludeMode(false)
          }}
          excludeMode={excludeMode}
          excludeSourceUrl={comparisonUrl}
          excludeRects={excludeRects}
          onExcludeRects={(rects) =>
            setExcludeRects(rects.map((rect) => ({ ...rect, id: rect.id === "draft" ? crypto.randomUUID() : rect.id })))
          }
        />
      </main>
      <aside className="diffs">
        <h2>Changes</h2>
        {regions.length === 0 && <p className="hint">{result ? "No changes passed the threshold." : "Run a comparison to list changes."}</p>}
        <ul>
          {regions.map((region) => (
            <li key={region.id}>
              <button className={selectedId === region.id ? "selected" : ""} onClick={() => { setSelectedId(region.id); setMode("boxes"); setExcludeMode(false) }}>
                {job && <img src={cropUrl(job.id, region.id)} alt="" />}
                <span>
                  <strong>#{region.id + 1}</strong>
                  <span>{region.width}×{region.height} · {region.score.toFixed(2)}</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
        <form
          className="report"
          onSubmit={(event) => {
            event.preventDefault()
            void saveReport()
          }}
        >
          <h2>Report</h2>
          <input placeholder="Your name" value={report.name} onChange={(event) => setReport({ ...report, name: event.target.value })} />
          <input placeholder="Image name" value={report.imageName} onChange={(event) => setReport({ ...report, imageName: event.target.value })} />
          <textarea placeholder="Summary" value={report.summary} onChange={(event) => setReport({ ...report, summary: event.target.value })} />
          <input placeholder="Location" value={report.location} onChange={(event) => setReport({ ...report, location: event.target.value })} />
          <button type="submit" disabled={job?.status !== "done" || saving}>{saving ? "Saving" : "Download PDF"}</button>
          {job?.status === "done" && (
            <div className="downloads">
              <a href={imageUrl(job.id, "overlay")} download="overlay.webp">Overlay</a>
              <a href={imageUrl(job.id, "heatmap")} download="heatmap.webp">Heatmap</a>
            </div>
          )}
        </form>
      </aside>
    </div>
  )
}

function DropZone({
  title,
  file,
  inputRef,
  onFile,
}: {
  title: string
  file: File | null
  inputRef: RefObject<HTMLInputElement>
  onFile: (file: File | null) => void
}) {
  return (
    <label
      className="drop"
      onDragOver={(event) => event.preventDefault()}
      onDrop={(event) => {
        event.preventDefault()
        onFile(event.dataTransfer.files?.[0] ?? null)
      }}
    >
      <span>{title}</span>
      <strong>{file ? file.name : "Drop a photo or browse"}</strong>
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,image/bmp"
        onChange={(event) => onFile(event.target.files?.[0] ?? null)}
      />
    </label>
  )
}

function useObjectUrl(file: File | null): string | null {
  const [url, setUrl] = useState<string | null>(null)
  useEffect(() => {
    if (!file) {
      setUrl(null)
      return
    }
    const next = URL.createObjectURL(file)
    setUrl(next)
    return () => URL.revokeObjectURL(next)
  }, [file])
  return url
}

function delay(ms: number) {
  return new Promise((resolve) => window.setTimeout(resolve, ms))
}
