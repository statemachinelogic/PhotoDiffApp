import { useEffect, useRef, useState, type RefObject } from "react"
import { cancelJob, createBatch, createJob, cropUrl, deleteJob, downloadReport, imageUrl, rerunJob, stageLabel, watchJob } from "./api"
import type { ExcludeRect, Job, Mode } from "./types"
import { Help } from "./Help"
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
  const [noise, setNoise] = useState(50)
  const [edgeTolerance, setEdgeTolerance] = useState(1)
  const [alignmentMode, setAlignmentMode] = useState("auto")
  const [highlightStyle, setHighlightStyle] = useState<"wash" | "boxes">("wash")
  const [strength, setStrength] = useState(70)
  const [maxBatch, setMaxBatch] = useState(4)
  const [extras, setExtras] = useState<File[]>([])
  const [batch, setBatch] = useState<Job[]>([])
  const [notes, setNotes] = useState<Record<number, { status: string; comment: string }>>({})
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
  const jobIdRef = useRef<string | null>(null)

  const running = job?.status === "queued" || job?.status === "running"
  const result = job && job.status !== "cancelled" ? job.result : null
  const version = job && result ? `${job.id}-${result.preview ? "preview" : "final"}-${result.working_size.width}` : ""
  const aligned = Boolean(result)
  const canDraw = alignmentMode === "in_place" || Boolean(result)

  useEffect(() => {
    jobIdRef.current = job?.id ?? null
  }, [job])

  useEffect(() => {
    const saved = sessionStorage.getItem("photodiff-job")
    if (!saved) return
    return watchJob(saved, (current) => {
      setJob(current)
      if (current.status === "done" || current.result) setMode("side")
    })
  }, [])

  useEffect(() => {
    if (job?.id && job.status !== "cancelled") sessionStorage.setItem("photodiff-job", job.id)
    else sessionStorage.removeItem("photodiff-job")
  }, [job])

  useEffect(() => {
    fetch("/api/health")
      .then((response) => response.json())
      .then((body: { default_working?: string; max_batch?: number }) => {
        if (body.default_working) setWorking(body.default_working)
        if (body.max_batch) setMaxBatch(body.max_batch)
      })
      .catch(() => undefined)
  }, [])

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      const target = event.target as HTMLElement | null
      if (target?.closest("input, textarea, select")) return
      if (event.key === "ArrowDown" || event.key === "ArrowRight" || event.key === "ArrowUp" || event.key === "ArrowLeft") {
        if (!regions.length) return
        event.preventDefault()
        const direction = event.key === "ArrowDown" || event.key === "ArrowRight" ? 1 : -1
        const index = regions.findIndex((region) => region.id === selectedId)
        const next = regions[(index + direction + regions.length) % regions.length]
        setSelectedId(next.id)
        setMode("side")
        setExcludeMode(false)
        return
      }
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
    const previous = jobIdRef.current
    if (previous) void deleteJob(previous)
    setOriginal(file)
    setJob(null)
    setBatch([])
    setNotice(null)
    setSelectedId(null)
  }

  function chooseComparison(file: File | null) {
    if (!file) return
    abortRef.current?.abort()
    const previous = jobIdRef.current
    if (previous) void deleteJob(previous)
    setComparison(file)
    setJob(null)
    setBatch([])
    setNotice(null)
    setSelectedId(null)
  }

  function settings(mode = alignmentMode) {
    const boxes = mode === "in_place" || result ? excludeRects : []
    return { sensitivity, ignoreLighting, working, allowUnaligned, alignmentMode: mode, noise, edgeTolerance, exclude: boxes }
  }

  async function runCompare(mode = alignmentMode) {
    if (running) return
    if (job && job.status === "done" && (!original || !comparison)) {
      try {
        const updated = await rerunJob(job.id, settings(mode))
        setJob(updated)
        const abort = new AbortController()
        abortRef.current = abort
        await follow(job.id, abort)
      } catch (error) {
        setNotice(error instanceof Error ? error.message : "Comparison failed.")
      }
      return
    }
    if (!original || !comparison) return
    if (extras.length && mode === alignmentMode) {
      const previous = jobIdRef.current
      if (previous) void deleteJob(previous)
      try {
        const created = await createBatch(original, [comparison, ...extras].slice(0, maxBatch), settings(mode))
        setBatch(created.jobs)
        setJob(created.jobs[0] ?? null)
        for (const item of created.jobs) {
          watchJob(item.id, (current) => {
            setBatch((prev) => prev.map((entry) => (entry.id === current.id ? current : entry)))
            setJob((active) => (active?.id === current.id ? current : active))
          })
        }
      } catch (error) {
        setNotice(error instanceof Error ? error.message : "Comparison failed.")
      }
      return
    }
    if (job && job.status === "done" && mode === alignmentMode) {
      const updated = await rerunJob(job.id, settings(mode))
      setJob(updated)
      await follow(job.id, abortRef.current ?? new AbortController())
      return
    }
    const previous = jobIdRef.current
    if (previous) void deleteJob(previous)
    setNotice(null)
    setSelectedId(null)
    abortRef.current?.abort()
    const abort = new AbortController()
    abortRef.current = abort
    try {
      const created = await createJob({
        original,
        comparison,
        ...settings(mode),
      })
      if (abort.signal.aborted) {
        void deleteJob(created.id)
        return
      }
      setJob(created)
      await follow(created.id, abort)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Comparison failed.")
    }
  }

  function follow(id: string, abort: AbortController) {
    return new Promise<void>((resolve) => {
      const stop = watchJob(id, (current) => {
        if (abort.signal.aborted) {
          stop()
          resolve()
          return
        }
        setJob(current)
        if (current.status === "done" || current.result) setMode("side")
        if (current.status === "error") setNotice(current.error?.message ?? "Comparison failed.")
        if (current.status === "done" || current.status === "error" || current.status === "cancelled") {
          stop()
          resolve()
        }
      })
      abort.signal.addEventListener("abort", () => {
        stop()
        resolve()
      })
    })
  }

  async function stopCompare() {
    const id = job?.id
    abortRef.current?.abort()
    if (id) await cancelJob(id)
  }

  async function clearPhotos() {
    abortRef.current?.abort()
    const ids = new Set(batch.map((item) => item.id))
    if (jobIdRef.current) ids.add(jobIdRef.current)
    await Promise.all([...ids].map((id) => deleteJob(id)))
    jobIdRef.current = null
    setOriginal(null)
    setComparison(null)
    setExtras([])
    setBatch([])
    setNotes({})
    setJob(null)
    setExcludeRects([])
    setNotice(null)
    setSelectedId(null)
  }

  async function saveReport() {
    if (!job || job.status !== "done") return
    setSaving(true)
    try {
      await downloadReport(job.id, {
        ...report,
        notes: Object.entries(notes).map(([id, note]) => ({ id: Number(id), status: note.status, comment: note.comment })),
      })
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "The report could not be built.")
    } finally {
      setSaving(false)
    }
  }

  const serverOriginal = job && aligned ? imageUrl(job.id, "original", version) : originalUrl
  const serverComparison = job && aligned ? imageUrl(job.id, "comparison", version) : comparisonUrl
  const overlay = job && result ? imageUrl(job.id, "overlay", version) : null
  const heatmap = job && result ? imageUrl(job.id, "heatmap", version) : null
  const regions = result?.differences ?? []
  const help = window.location.pathname === "/help"

  return (
    <div className="app">
      <header>
        <div>
          <p className="brand">PhotoDiff</p>
          <p className="tag">Compare two photos and mark what changed.</p>
        </div>
        <div className="banner-links">
          <a className={help ? "repo-link on" : "repo-link"} href="/help">
            Help
          </a>
          <a className="repo-link" href="https://github.com/statemachinelogic/PhotoDiffApp" target="_blank" rel="noreferrer">
            Source on GitHub
          </a>
          <a className="repo-link" href="https://www.statemachinelogicllc.com" target="_blank" rel="noreferrer">
            State Machine Logic
          </a>
        </div>
      </header>
      {help ? <Help /> : <>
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
          multiple
          onFile={(file) => chooseComparison(file)}
          onFiles={(files) => {
            chooseComparison(files[0] ?? null)
            setExtras(files.slice(1, maxBatch))
          }}
        />
        <div className="compare-actions">
          <button className="primary" disabled={running || !((original && comparison) || job?.status === "done")} onClick={() => void runCompare()}>
            {running ? "Comparing" : "Compare"}
          </button>
          {running && (
            <button type="button" onClick={() => void stopCompare()}>
              Cancel
            </button>
          )}
        </div>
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
        <label className="field">
          Noise suppression {noise}
          <input type="range" min={0} max={100} value={noise} onChange={(event) => setNoise(Number(event.target.value))} />
          <span className="hint">Higher hides JPEG grit and tiny specks. Lower keeps faint detail.</span>
        </label>
        <label className="field">
          Alignment
          <select aria-label="Alignment" value={alignmentMode} onChange={(event) => setAlignmentMode(event.target.value)}>
            <option value="auto">Auto</option>
            <option value="homography">Homography</option>
            <option value="affine">Affine</option>
            <option value="translation">Translation</option>
            <option value="in_place">In place</option>
          </select>
        </label>
        <label className="field">
          Edge tolerance {edgeTolerance} px
          <input aria-label={`Edge tolerance ${edgeTolerance} pixels`} type="range" min={0} max={3} value={edgeTolerance} onChange={(event) => setEdgeTolerance(Number(event.target.value))} />
        </label>
        <label className="field">
          Highlight style
          <select aria-label="Highlight style" value={highlightStyle} onChange={(event) => setHighlightStyle(event.target.value as "wash" | "boxes")}>
            <option value="wash">Red wash</option>
            <option value="boxes">Boxes only</option>
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={allowUnaligned} onChange={(event) => setAllowUnaligned(event.target.checked)} />
          Compare even if alignment fails
        </label>
        <button type="button" className="quiet-button" onClick={() => void clearPhotos()}>
          Clear photos
        </button>
        <label className="check">
          <input type="checkbox" checked={canDraw && excludeMode} disabled={!canDraw} onChange={(event) => setExcludeMode(event.target.checked)} />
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
        <p className="hint">{canDraw ? "Ignore boxes apply to the photo you are drawing on." : "Ignore boxes wait until the photos are aligned. In place lets you draw before the compare."} Ctrl+O original, Ctrl+Shift+O comparison, Ctrl+Enter compare. Arrow keys step through changes.</p>
      </aside>
      <main>
        <div className="toolbar">
          {(["side", "wipe", "heat", "boxes"] as Mode[]).map((item) => (
            <button key={item} className={mode === item && !excludeMode ? "on" : ""} onClick={() => { setMode(item); setExcludeMode(false) }}>
              {item === "side" ? "Review" : item === "wipe" ? "Wipe" : item === "heat" ? "Heatmap" : "Highlight"}
            </button>
          ))}
        </div>
        {running && (
          <div className="progress" role="status" aria-live="polite">
            <span>{stageLabel(job?.stage ?? "queued")}</span>
            <div><span style={{ width: `${job?.percent ?? 0}%` }} /></div>
          </div>
        )}
        {notice && <p className="banner">{notice}</p>}
        {result?.resized && <p className="banner quiet">Shown at the working size, which is smaller than the file.</p>}
        {result?.truncated && <p className="banner quiet">Showing the 300 largest changes.</p>}
        {batch.length > 1 && (
          <ul className="batch">
            {batch.map((item, index) => (
              <li key={item.id}>
                <button type="button" className={job?.id === item.id ? "on" : ""} aria-label={`Open comparison ${index + 1}`} onClick={() => { setJob(item); setSelectedId(null) }}>
                  Comparison {index + 1}: {item.result?.alignment.message ?? item.status}
                  {item.result ? ` · ${item.result.differences.length} changes` : ""}
                </button>
              </li>
            ))}
          </ul>
        )}
        {result && (
          <div className="alignment-row">
            <p className="alignment">{result.alignment.message}{result.alignment.transform ? ` (${result.alignment.transform})` : ""}{result.preview ? " Preview is showing while the full size finishes." : ""} {typeof result.changed_percent === "number" ? `${Math.round(result.changed_percent * 1000) / 10}% changed.` : ""} {typeof result.ssim === "number" ? `Similarity ${result.ssim.toFixed(3)}.` : ""}</p>
            <button type="button" disabled={running || !((original && comparison) || job?.status === "done")} onClick={() => void runCompare("in_place")}>
              Compare in place
            </button>
          </div>
        )}
        {result && (
          <label className="strength">
            Highlight {strength}
            <input type="range" min={0} max={100} value={strength} onChange={(event) => setStrength(Number(event.target.value))} />
          </label>
        )}
        <Viewer
          mode={mode}
          originalUrl={serverOriginal}
          comparisonUrl={serverComparison}
          overlayUrl={overlay}
          heatmapUrl={heatmap}
          regions={regions.filter((region) => notes[region.id]?.status !== "ignore")}
          selectedId={selectedId}
          onSelect={(id) => {
            setSelectedId(id)
            setMode("side")
            setExcludeMode(false)
          }}
          excludeMode={canDraw && excludeMode}
          excludeSourceUrl={result ? serverComparison : comparisonUrl}
          excludeRects={excludeRects}
          onExcludeRects={(rects) =>
            setExcludeRects(rects.map((rect) => ({ ...rect, id: rect.id === "draft" ? newId() : rect.id })))
          }
          strength={highlightStyle === "boxes" ? 0 : strength}
        />
      </main>
      <aside className="diffs">
        <h2>Changes</h2>
        {regions.length === 0 && <p className="hint">{result ? "No changes passed the threshold." : "Run a comparison to list changes."}</p>}
        <ul>
          {regions.map((region) => (
            <li key={region.id}>
              <button className={selectedId === region.id ? "selected" : ""} onClick={() => { setSelectedId(region.id); setMode("side"); setExcludeMode(false) }}>
                {job && <img src={`${cropUrl(job.id, region.id)}?v=${version}`} alt="" />}
                <span>
                  <strong>#{region.id + 1}</strong>
                  <span>{region.width}×{region.height} · {region.score.toFixed(2)}</span>
                  <select
                    aria-label={`Status for change ${region.id + 1}`}
                    value={notes[region.id]?.status ?? "open"}
                    onClick={(event) => event.stopPropagation()}
                    onChange={(event) => setNotes({ ...notes, [region.id]: { status: event.target.value, comment: notes[region.id]?.comment ?? "" } })}
                  >
                    <option value="open">Open</option>
                    <option value="confirmed">Confirmed</option>
                    <option value="ignore">Ignore</option>
                  </select>
                  <input
                    aria-label={`Comment for change ${region.id + 1}`}
                    maxLength={300}
                    placeholder="Comment"
                    value={notes[region.id]?.comment ?? ""}
                    onClick={(event) => event.stopPropagation()}
                    onChange={(event) => setNotes({ ...notes, [region.id]: { status: notes[region.id]?.status ?? "open", comment: event.target.value } })}
                  />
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
              <a href={imageUrl(job.id, "overlay", version)} download="overlay.webp">Overlay</a>
              <a href={imageUrl(job.id, "heatmap", version)} download="heatmap.webp">Heatmap</a>
              <a href={`/api/jobs/${job.id}/changes.csv`}>CSV</a>
              <a href={`/api/jobs/${job.id}/changes.json`}>JSON</a>
              <a href={`/api/jobs/${job.id}/export.zip`}>ZIP</a>
            </div>
          )}
        </form>
      </aside>
      </>}
    </div>
  )
}

function newId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) return crypto.randomUUID()
  return `id-${Date.now()}-${Math.random().toString(16).slice(2)}`
}

function DropZone({
  title,
  file,
  inputRef,
  onFile,
  onFiles,
  multiple = false,
}: {
  title: string
  file: File | null
  inputRef: RefObject<HTMLInputElement>
  onFile: (file: File | null) => void
  onFiles?: (files: File[]) => void
  multiple?: boolean
}) {
  return (
    <label
      className="drop"
      onDragOver={(event) => event.preventDefault()}
      onDrop={(event) => {
        event.preventDefault()
        const files = Array.from(event.dataTransfer.files ?? [])
        if (onFiles) onFiles(files)
        else onFile(files[0] ?? null)
      }}
    >
      <span>{title}</span>
      <strong>{file ? file.name : "Click to browse, or drop a photo"}</strong>
      <span className="hint">JPEG, PNG, WEBP, BMP, or HEIC</span>
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp,image/bmp,image/heic,image/heif,.heic,.heif"
        multiple={multiple}
        onChange={(event) => {
          const files = Array.from(event.target.files ?? [])
          if (onFiles) onFiles(files)
          else onFile(files[0] ?? null)
        }}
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

