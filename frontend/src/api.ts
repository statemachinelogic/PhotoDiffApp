import type { ExcludeRect, Job } from "./types"

export const STAGE_LABELS: Record<string, string> = {
  queued: "Waiting",
  decode: "Reading photos",
  align: "Aligning",
  normalize: "Matching exposure",
  diff: "Finding changes",
  encode: "Preparing images",
  preview: "Showing a fast preview",
  done: "Done",
  cancelled: "Cleared",
  error: "Stopped",
}

export function stageLabel(stage: string): string {
  return STAGE_LABELS[stage] ?? "Working"
}

export function imageUrl(jobId: string, kind: "original" | "comparison" | "overlay" | "heatmap", version = ""): string {
  const base = `/api/jobs/${jobId}/${kind}.webp`
  return version ? `${base}?v=${encodeURIComponent(version)}` : base
}

export function cropUrl(jobId: string, regionId: number): string {
  return `/api/jobs/${jobId}/crops/${regionId}.webp`
}

type CompareInput = {
  original: File
  comparison: File
  sensitivity: number
  ignoreLighting: boolean
  working: string
  allowUnaligned: boolean
  alignmentMode: "auto" | "in_place"
  noise: number
  exclude: ExcludeRect[]
}

export async function createJob(input: CompareInput): Promise<Job> {
  const body = new FormData()
  body.append("original", input.original)
  body.append("comparison", input.comparison)
  body.append("sensitivity", String(input.sensitivity))
  body.append("ignore_lighting", String(input.ignoreLighting))
  body.append("working", input.working)
  body.append("allow_unaligned", String(input.allowUnaligned))
  body.append("alignment_mode", input.alignmentMode)
  body.append("noise", String(input.noise))
  body.append(
    "exclude",
    JSON.stringify(input.exclude.map(({ x, y, width, height }) => ({ x, y, width, height }))),
  )
  return parse<Job>(await fetch("/api/jobs", { method: "POST", body }))
}

export async function fetchJob(id: string): Promise<Job> {
  return parse<Job>(await fetch(`/api/jobs/${id}`))
}

export async function deleteJob(id: string): Promise<void> {
  await fetch(`/api/jobs/${id}`, { method: "DELETE" })
}

export async function cancelJob(id: string): Promise<void> {
  await fetch(`/api/jobs/${id}/cancel`, { method: "POST" })
}

export async function downloadReport(id: string, fields: { name: string; imageName: string; summary: string; location: string }): Promise<void> {
  const response = await fetch(`/api/jobs/${id}/report.pdf`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: fields.name,
      image_name: fields.imageName,
      summary: fields.summary,
      location: fields.location,
    }),
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    throw new Error(payload?.detail?.message || "The report could not be built.")
  }
  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  const link = document.createElement("a")
  link.href = url
  link.download = "photodiff-report.pdf"
  link.click()
  URL.revokeObjectURL(url)
}

async function parse<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(payload?.detail?.message || "The request failed.")
  }
  return payload as T
}
