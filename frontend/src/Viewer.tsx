import { useEffect, useRef, useState, type Dispatch, type MutableRefObject, type PointerEvent as ReactPointerEvent, type SetStateAction } from "react"
import type { ExcludeRect, Mode, Region } from "./types"

type SharedView = {
  zoom: number
  focus: { x: number; y: number } | null
  setZoom: Dispatch<SetStateAction<number>>
  setFocus: Dispatch<SetStateAction<{ x: number; y: number } | null>>
  moved: MutableRefObject<boolean>
}

type ViewProps = {
  mode: Mode
  originalUrl: string | null
  comparisonUrl: string | null
  overlayUrl: string | null
  heatmapUrl: string | null
  regions: Region[]
  selectedId: number | null
  onSelect: (id: number) => void
  excludeMode: boolean
  excludeSourceUrl: string | null
  excludeRects: ExcludeRect[]
  onExcludeRects: (rects: ExcludeRect[]) => void
  strength: number
}

export function Viewer(props: ViewProps) {
  if (props.excludeMode) {
    return (
      <ExcludeSurface
        url={props.excludeSourceUrl}
        rects={props.excludeRects}
        onChange={props.onExcludeRects}
      />
    )
  }
  if (props.mode === "side" && props.overlayUrl && props.comparisonUrl) {
    return <LinkedReview {...props} />
  }
  if (props.mode === "side") {
    return (
      <div className="split view">
        <Pane label="Original" src={props.originalUrl} />
        <Pane label="Comparison" src={props.comparisonUrl} />
      </div>
    )
  }
  if (props.mode === "wipe") {
    return <Wipe originalUrl={props.originalUrl} overlayUrl={props.overlayUrl} />
  }
  if (props.mode === "heat") {
    return (
      <div className="split view">
        <Pane label="Heatmap" src={props.heatmapUrl} />
      </div>
    )
  }
  return (
    <div className="split view">
      <Pane
        label="Highlighted"
        src={props.overlayUrl}
        regions={props.regions}
        selectedId={props.selectedId}
        onSelect={props.onSelect}
      />
    </div>
  )
}

function LinkedReview(props: ViewProps) {
  const [zoom, setZoom] = useState(1)
  const [focus, setFocus] = useState<{ x: number; y: number } | null>(null)
  const moved = useRef(false)
  const shared: SharedView = { zoom, focus, setZoom, setFocus, moved }
  return (
    <div className="split three view">
      <Pane label="Original" src={props.originalUrl} shared={shared} />
      <Pane label="Comparison" src={props.comparisonUrl} shared={shared} />
      <Pane
        label="Highlighted"
        src={props.comparisonUrl}
        coverSrc={props.overlayUrl}
        coverOpacity={props.strength / 100}
        regions={props.regions}
        selectedId={props.selectedId}
        onSelect={props.onSelect}
        shared={shared}
      />
    </div>
  )
}

function Pane({
  label,
  src,
  regions = [],
  selectedId = null,
  onSelect,
  shared,
  coverSrc = null,
  coverOpacity = 1,
}: {
  label: string
  src: string | null
  regions?: Region[]
  selectedId?: number | null
  onSelect?: (id: number) => void
  shared?: SharedView
  coverSrc?: string | null
  coverOpacity?: number
}) {
  return (
    <figure className="pane">
      <figcaption>{label}</figcaption>
      {!src ? (
        <section className="stage empty">
          <p>{label} will show up here.</p>
        </section>
      ) : (
        <Stage
          src={src}
          label={label}
          regions={regions}
          selectedId={selectedId}
          onSelect={onSelect}
          shared={shared}
          coverSrc={coverSrc}
          coverOpacity={coverOpacity}
        />
      )}
    </figure>
  )
}

function Stage({
  src,
  label,
  regions,
  selectedId,
  onSelect,
  shared,
  coverSrc,
  coverOpacity = 1,
}: {
  src: string
  label: string
  regions: Region[]
  selectedId: number | null
  onSelect?: (id: number) => void
  shared?: SharedView
  coverSrc?: string | null
  coverOpacity?: number
}) {
  const stageRef = useRef<HTMLDivElement>(null)
  const [natural, setNatural] = useState({ width: 0, height: 0 })
  const [fit, setFit] = useState(1)
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [frame, setFrame] = useState({ width: 0, height: 0 })
  const drag = useRef<{ x: number; y: number; panX: number; panY: number; focusX: number; focusY: number } | null>(null)
  const pointers = useRef(new Map<number, { x: number; y: number }>())
  const pinch = useRef<number | null>(null)
  const moved = useRef(false)
  const live = useRef({ shared, fit, natural })
  live.current = { shared, fit, natural }

  useEffect(() => {
    moved.current = false
  }, [src])

  useEffect(() => {
    const stage = stageRef.current
    if (!stage || natural.width === 0) return
    const measure = () => {
      const rect = stage.getBoundingClientRect()
      const next = Math.min(rect.width / natural.width, rect.height / natural.height)
      setFrame({ width: rect.width, height: rect.height })
      setFit(next > 0 && Number.isFinite(next) ? next : 1)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(stage)
    return () => observer.disconnect()
  }, [natural])

  useEffect(() => {
    const stage = stageRef.current
    if (!stage || natural.width === 0 || fit <= 0 || moved.current || selectedId != null) return
    const rect = stage.getBoundingClientRect()
    if (rect.width < 2 || rect.height < 2) return
    setZoom(1)
    setPan({
      x: (rect.width - natural.width * fit) / 2,
      y: (rect.height - natural.height * fit) / 2,
    })
  }, [src, natural, fit, selectedId])

  useEffect(() => {
    if (selectedId == null) return
    const region = regions.find((item) => item.id === selectedId)
    const stage = stageRef.current
    if (!region || !stage || natural.width === 0) return
    const rect = stage.getBoundingClientRect()
    const target = Math.min(
      6,
      Math.max(1, 0.55 * Math.min(rect.width / (region.width * fit), rect.height / (region.height * fit))),
    )
    const cx = region.x + region.width / 2
    const cy = region.y + region.height / 2
    const nextZoom = Number.isFinite(target) ? target : 1
    if (shared) {
      shared.moved.current = true
      shared.setZoom(nextZoom)
      shared.setFocus({ x: cx, y: cy })
      return
    }
    setZoom(nextZoom)
    setPan({
      x: rect.width / 2 - nextZoom * cx * fit,
      y: rect.height / 2 - nextZoom * cy * fit,
    })
  }, [selectedId, regions, natural, fit, shared])

  useEffect(() => {
    const stage = stageRef.current
    if (!stage) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const rect = stage.getBoundingClientRect()
      const cursorX = event.clientX - rect.left
      const cursorY = event.clientY - rect.top
      const current = live.current
      if (current.shared && current.fit > 0 && current.natural.width > 0) {
        const link = current.shared
        const oldZoom = link.zoom
        const next = Math.min(8, Math.max(1, oldZoom * (event.deltaY < 0 ? 1.1 : 1 / 1.1)))
        const point = link.focus ?? { x: current.natural.width / 2, y: current.natural.height / 2 }
        const panX = rect.width / 2 - oldZoom * current.fit * point.x
        const panY = rect.height / 2 - oldZoom * current.fit * point.y
        const imageX = (cursorX - panX) / (oldZoom * current.fit)
        const imageY = (cursorY - panY) / (oldZoom * current.fit)
        link.moved.current = true
        link.setZoom(next)
        link.setFocus({
          x: (rect.width / 2 - cursorX) / (next * current.fit) + imageX,
          y: (rect.height / 2 - cursorY) / (next * current.fit) + imageY,
        })
        return
      }
      moved.current = true
      setZoom((current) => {
        const next = Math.min(8, Math.max(1, current * (event.deltaY < 0 ? 1.1 : 1 / 1.1)))
        const scale = next / current
        setPan((position) => ({
          x: cursorX - (cursorX - position.x) * scale,
          y: cursorY - (cursorY - position.y) * scale,
        }))
        return next
      })
    }
    stage.addEventListener("wheel", onWheel, { passive: false })
    return () => stage.removeEventListener("wheel", onWheel)
  }, [])

  const focusPoint = shared ? (shared.focus ?? { x: natural.width / 2, y: natural.height / 2 }) : null
  const viewZoom = shared ? shared.zoom : zoom
  const viewPan = focusPoint
    ? {
        x: frame.width / 2 - viewZoom * fit * focusPoint.x,
        y: frame.height / 2 - viewZoom * fit * focusPoint.y,
      }
    : pan
  const worldWidth = natural.width * fit
  const worldHeight = natural.height * fit

  return (
    <section
      className="stage"
      ref={stageRef}
      aria-label={label}
      onPointerDown={(event) => {
        moved.current = true
        pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY })
        const point = shared?.focus ?? { x: natural.width / 2, y: natural.height / 2 }
        drag.current = { x: event.clientX, y: event.clientY, panX: viewPan.x, panY: viewPan.y, focusX: point.x, focusY: point.y }
        event.currentTarget.setPointerCapture(event.pointerId)
      }}
      onPointerMove={(event) => {
        pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY })
        if (shared && pointers.current.size >= 2) {
          const [first, second] = [...pointers.current.values()]
          const distance = Math.hypot(first.x - second.x, first.y - second.y)
          if (pinch.current && pinch.current > 0) {
            shared.moved.current = true
            shared.setZoom(Math.min(8, Math.max(1, shared.zoom * (distance / pinch.current))))
          }
          pinch.current = distance
          return
        }
        if (!drag.current) return
        if (shared) {
          shared.moved.current = true
          shared.setFocus({
            x: drag.current.focusX - (event.clientX - drag.current.x) / (shared.zoom * fit),
            y: drag.current.focusY - (event.clientY - drag.current.y) / (shared.zoom * fit),
          })
          return
        }
        setPan({
          x: drag.current.panX + event.clientX - drag.current.x,
          y: drag.current.panY + event.clientY - drag.current.y,
        })
      }}
      onPointerUp={(event) => {
        pointers.current.delete(event.pointerId)
        if (pointers.current.size < 2) pinch.current = null
        drag.current = null
      }}
    >
      <div
        className="world"
        style={{
          width: worldWidth || undefined,
          height: worldHeight || undefined,
          transform: `translate(${viewPan.x}px, ${viewPan.y}px) scale(${viewZoom})`,
        }}
      >
        <img
          src={src}
          alt={label}
          draggable={false}
          onLoad={(event) => {
            setNatural({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })
          }}
        />
        {coverSrc && <img className="cover" src={coverSrc} alt="" draggable={false} style={{ opacity: coverOpacity }} />}
        {regions.length > 0 && natural.width > 0 && (
          <svg viewBox={`0 0 ${natural.width} ${natural.height}`} preserveAspectRatio="none">
            {regions.map((region) => (
              <rect
                key={region.id}
                x={region.x}
                y={region.y}
                width={region.width}
                height={region.height}
                className={region.id === selectedId ? "region selected" : "region"}
                onPointerDown={(event) => event.stopPropagation()}
                onClick={(event) => {
                  event.stopPropagation()
                  onSelect?.(region.id)
                }}
              />
            ))}
          </svg>
        )}
      </div>
    </section>
  )
}

function Wipe({ originalUrl, overlayUrl }: { originalUrl: string | null; overlayUrl: string | null }) {
  const [position, setPosition] = useState(55)
  if (!originalUrl || !overlayUrl) {
    return (
      <section className="stage empty view">
        <p>Compare two photos to use the wipe.</p>
      </section>
    )
  }
  return (
    <div className="wipe-layout view">
      <img className="wipe-photo" src={originalUrl} alt="Original" />
      <img className="wipe-photo top" src={overlayUrl} alt="Highlighted comparison" style={{ clipPath: `inset(0 0 0 ${position}%)` }} />
      <input
        className="wipe-range"
        type="range"
        min={0}
        max={100}
        value={position}
        aria-label="Wipe between original and highlighted"
        onChange={(event) => setPosition(Number(event.target.value))}
      />
    </div>
  )
}

function ExcludeSurface({
  url,
  rects,
  onChange,
}: {
  url: string | null
  rects: ExcludeRect[]
  onChange: (rects: ExcludeRect[]) => void
}) {
  const wrapRef = useRef<HTMLDivElement>(null)
  const start = useRef<{ x: number; y: number } | null>(null)
  const [draft, setDraft] = useState<ExcludeRect | null>(null)

  function point(event: ReactPointerEvent) {
    const bounds = wrapRef.current?.getBoundingClientRect()
    if (!bounds || bounds.width === 0 || bounds.height === 0) return { x: 0, y: 0 }
    return {
      x: clamp((event.clientX - bounds.left) / bounds.width),
      y: clamp((event.clientY - bounds.top) / bounds.height),
    }
  }

  if (!url) {
    return (
      <section className="stage empty view">
        <p>Upload a comparison photo, then draw rectangles over areas to ignore.</p>
      </section>
    )
  }

  const shown = draft ? [...rects, draft] : rects
  return (
    <section className="stage exclude-stage view">
      <div
        className="exclude-wrap"
        ref={wrapRef}
        onPointerDown={(event) => {
          start.current = point(event)
          event.currentTarget.setPointerCapture(event.pointerId)
        }}
        onPointerMove={(event) => {
          if (!start.current) return
          setDraft(rectFrom(start.current, point(event)))
        }}
        onPointerUp={(event) => {
          if (!start.current) return
          const next = rectFrom(start.current, point(event))
          start.current = null
          setDraft(null)
          if (next.width > 0.01 && next.height > 0.01) onChange([...rects, next])
        }}
      >
        <img src={url} alt="Comparison photo for excluded areas" draggable={false} />
        <svg viewBox="0 0 1 1" preserveAspectRatio="none">
          {shown.map((rect) => (
            <rect key={rect.id} x={rect.x} y={rect.y} width={rect.width} height={rect.height} className="region" />
          ))}
        </svg>
      </div>
    </section>
  )
}

function rectFrom(a: { x: number; y: number }, b: { x: number; y: number }): ExcludeRect {
  const x = Math.min(a.x, b.x)
  const y = Math.min(a.y, b.y)
  return {
    id: "draft",
    x,
    y,
    width: Math.abs(a.x - b.x),
    height: Math.abs(a.y - b.y),
  }
}

function clamp(value: number): number {
  return Math.min(1, Math.max(0, value))
}
