export type Region = {
  id: number
  x: number
  y: number
  width: number
  height: number
  area: number
  score: number
}

export type ExcludeRect = {
  id: string
  x: number
  y: number
  width: number
  height: number
}

export type Job = {
  id: string
  status: "queued" | "running" | "done" | "error" | "cancelled"
  stage: string
  percent: number
  error: { code: string; message: string } | null
  result: {
    alignment: {
      method: string
      applied: boolean
      inliers: number
      inlier_ratio: number
      confidence: number
      message: string
      transform?: string
    }
    changed_percent?: number
    ssim?: number
    working_size: { width: number; height: number }
    source_size: {
      original: { width: number; height: number }
      comparison: { width: number; height: number }
    }
    resized: boolean
    truncated: boolean
    preview?: boolean
    differences: Region[]
    settings: {
      sensitivity: number
      ignore_lighting: boolean
      working: string
      allow_unaligned: boolean
      alignment_mode?: string
      noise?: number
    }
  } | null
}

export type Mode = "side" | "wipe" | "heat" | "boxes"
