import { useEffect, useRef, useState } from 'react'
import { useAuth } from '../hooks/useAuth'
import { ApiError, uploadUserPhoto } from '../services/api'
import ValidationReportCard from './ValidationReportCard'

const CATEGORY_OPTIONS = [
  {
    value: 'full_body_front',
    label: 'Full-Body Front',
    description: 'Head-to-toe front posture for primary virtual try-on.',
  },
  {
    value: 'side_angled',
    label: 'Side / Angled',
    description: '45° or side profile showing depth and garment drape.',
  },
  {
    value: 'upper_body',
    label: 'Upper-Body',
    description: 'Waist-up framing suited for tops, shirts, and jackets.',
  },
]

const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp'])
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024

function formatBytes(bytes) {
  if (!bytes) return '0 KB'
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export default function PhotoUploadPanel({
  onUploaded,
  photoCount = 0,
  maxPhotos = 12,
}) {
  const { token } = useAuth()
  const fileInputRef = useRef(null)

  const [category, setCategory] = useState('full_body_front')
  const [setAsPrimary, setSetAsPrimary] = useState(false)
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [previewDims, setPreviewDims] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [isUploading, setIsUploading] = useState(false)
  const [errorMessage, setErrorMessage] = useState('')
  const [lastReport, setLastReport] = useState(null)

  const limitReached = photoCount >= maxPhotos

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl)
      }
    }
  }, [previewUrl])

  const resetSelection = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }
    setSelectedFile(null)
    setPreviewUrl(null)
    setPreviewDims(null)
    setUploadProgress(0)
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }

  const handleFileSelected = (file) => {
    if (!file) return
    setErrorMessage('')
    setLastReport(null)

    if (!ALLOWED_MIME_TYPES.has(file.type)) {
      setErrorMessage(
        'Unsupported image format. Please choose a JPEG, PNG, or WebP photograph.',
      )
      return
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setErrorMessage(
        `File size (${formatBytes(file.size)}) exceeds the 10 MB upload limit.`,
      )
      return
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }

    const nextUrl = URL.createObjectURL(file)
    setSelectedFile(file)
    setPreviewUrl(nextUrl)
    setPreviewDims(null)

    const probe = new Image()
    probe.onload = () => {
      setPreviewDims({ width: probe.naturalWidth, height: probe.naturalHeight })
    }
    probe.src = nextUrl
  }

  const handleDrop = (event) => {
    event.preventDefault()
    setIsDragging(false)
    if (isUploading || limitReached) return
    const droppedFile = event.dataTransfer?.files?.[0]
    if (droppedFile) {
      handleFileSelected(droppedFile)
    }
  }

  const handleSubmitUpload = async (event) => {
    event.preventDefault()
    if (!selectedFile || isUploading || limitReached) return

    setIsUploading(true)
    setUploadProgress(0)
    setErrorMessage('')

    try {
      const response = await uploadUserPhoto(token, {
        file: selectedFile,
        category,
        setAsPrimary: category === 'full_body_front' ? setAsPrimary : false,
        onProgress: (percent) => setUploadProgress(percent),
      })

      const uploadedPhoto = response?.data?.photo
      const report = response?.data?.validation_report || uploadedPhoto?.validation_report
      setLastReport(report || null)
      resetSelection()

      if (typeof onUploaded === 'function' && uploadedPhoto) {
        onUploaded(uploadedPhoto, report)
      }
    } catch (error) {
      if (error instanceof ApiError) {
        setErrorMessage(error.message)
      } else {
        setErrorMessage('Upload failed. Please try again.')
      }
    } finally {
      setIsUploading(false)
    }
  }

  const clientResolutionWarning =
    previewDims && (previewDims.width < 768 || previewDims.height < 1024)

  return (
    <article className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-7">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 className="font-display text-lg font-semibold text-ink">
            Upload Try-On Photograph
          </h2>
          <p className="mt-1 text-sm text-muted">
            Recommended minimum: 768 × 1024px portrait JPEG, PNG, or WebP (max 10 MB).
          </p>
        </div>
        <span className="shrink-0 rounded-full border border-border-light bg-surface-subtle px-2.5 py-0.5 text-xs font-medium text-muted tabular-nums">
          {photoCount} / {maxPhotos}
        </span>
      </div>

      <form onSubmit={handleSubmitUpload} className="mt-6 space-y-5">
        {/* Category Selection */}
        <div>
          <span className="block text-xs font-semibold uppercase tracking-wider text-muted">
            1. Select Photo Category
          </span>
          <div className="mt-2.5 grid grid-cols-1 gap-2.5">
            {CATEGORY_OPTIONS.map((option) => {
              const active = category === option.value
              return (
                <button
                  key={option.value}
                  type="button"
                  disabled={isUploading}
                  onClick={() => {
                    setCategory(option.value)
                    if (option.value !== 'full_body_front') {
                      setSetAsPrimary(false)
                    }
                  }}
                  className={`flex items-start justify-between gap-3 rounded-xl border p-3.5 text-left transition-all duration-200 ${
                    active
                      ? 'border-emerald-500 bg-emerald-500/6 ring-1 ring-emerald-500/30'
                      : 'border-border-light bg-surface hover:border-ink/25'
                  }`}
                >
                  <div>
                    <p className="text-sm font-semibold text-ink">{option.label}</p>
                    <p className="mt-0.5 text-xs text-muted">{option.description}</p>
                  </div>
                  <span
                    className={`mt-0.5 h-4 w-4 shrink-0 rounded-full border flex items-center justify-center ${
                      active ? 'border-emerald-600 bg-emerald-500' : 'border-border-light'
                    }`}
                  >
                    {active && <span className="h-1.5 w-1.5 rounded-full bg-white" />}
                  </span>
                </button>
              )
            })}
          </div>
        </div>

        {/* Drag and Drop Area */}
        <div>
          <span className="block text-xs font-semibold uppercase tracking-wider text-muted">
            2. Choose Photograph
          </span>

          <div
            onDragOver={(event) => {
              event.preventDefault()
              if (!isUploading && !limitReached) setIsDragging(true)
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`mt-2.5 rounded-xl border-2 border-dashed p-5 text-center transition-colors duration-200 ${
              isDragging
                ? 'border-emerald-500 bg-emerald-50/60'
                : 'border-border-light bg-surface-subtle/60 hover:border-ink/30'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              disabled={isUploading || limitReached}
              onChange={(event) => handleFileSelected(event.target.files?.[0])}
              className="sr-only"
              id="tryon-photo-file-input"
            />

            {!previewUrl ? (
              <div className="py-4">
                <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-xl border border-emerald-500/25 bg-emerald-500/10 text-emerald-700">
                  <svg className="h-5 w-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"
                    />
                  </svg>
                </div>
                <p className="mt-3 text-sm font-medium text-ink">
                  Drag and drop your photo here
                </p>
                <p className="mt-1 text-xs text-muted">
                  or browse from your device (JPEG, PNG, WebP)
                </p>
                <button
                  type="button"
                  disabled={isUploading || limitReached}
                  onClick={() => fileInputRef.current?.click()}
                  className="mt-4 inline-flex items-center justify-center rounded-lg border border-border-light bg-surface px-4 py-2 text-xs font-semibold text-ink transition-colors duration-200 hover:border-ink/40 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Select Photograph
                </button>
              </div>
            ) : (
              <div className="flex flex-col items-center gap-4 sm:flex-row sm:text-left">
                <img
                  src={previewUrl}
                  alt="Selected upload preview"
                  className="h-36 w-28 shrink-0 rounded-lg border border-border-light object-cover object-top"
                />
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-semibold text-ink">
                    {selectedFile?.name}
                  </p>
                  <p className="mt-1 text-xs text-muted tabular-nums">
                    {formatBytes(selectedFile?.size)}
                    {previewDims
                      ? ` · ${previewDims.width} × ${previewDims.height}px`
                      : ''}
                  </p>

                  {clientResolutionWarning && (
                    <p className="mt-2 rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900">
                      Below recommended 768 × 1024px. You can still upload, or choose a higher-resolution photo for best results.
                    </p>
                  )}

                  <div className="mt-3 flex flex-wrap gap-2">
                    <button
                      type="button"
                      disabled={isUploading}
                      onClick={() => fileInputRef.current?.click()}
                      className="rounded-md border border-border-light bg-surface px-3 py-1.5 text-xs font-medium text-ink hover:border-ink/40"
                    >
                      Change
                    </button>
                    <button
                      type="button"
                      disabled={isUploading}
                      onClick={resetSelection}
                      className="rounded-md px-3 py-1.5 text-xs font-medium text-muted hover:text-red-600"
                    >
                      Clear
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {category === 'full_body_front' && (
          <label className="flex cursor-pointer items-center gap-2.5 text-xs font-medium text-ink">
            <input
              type="checkbox"
              checked={setAsPrimary}
              disabled={isUploading}
              onChange={(event) => setSetAsPrimary(event.target.checked)}
              className="h-4 w-4 rounded border-border-light text-emerald-600 focus:ring-emerald-500"
            />
            <span>Set as my primary full-body try-on photograph</span>
          </label>
        )}

        {isUploading && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs font-medium text-ink">
              <span>Uploading &amp; running image quality checks...</span>
              <span className="tabular-nums">{uploadProgress}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-surface-subtle">
              <div
                className="h-full bg-emerald-500 transition-all duration-200"
                style={{ width: `${uploadProgress}%` }}
              />
            </div>
          </div>
        )}

        {errorMessage && (
          <div
            role="alert"
            className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs font-medium text-red-700"
          >
            {errorMessage}
          </div>
        )}

        {limitReached && (
          <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
            Maximum limit of {maxPhotos} saved photographs reached. Delete an existing photo to upload a new one.
          </div>
        )}

        <button
          type="submit"
          disabled={!selectedFile || isUploading || limitReached}
          className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-500 px-5 py-3 text-sm font-semibold text-midnight transition-colors duration-200 hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-55"
        >
          {isUploading ? 'Validating & Saving...' : 'Upload Photograph'}
        </button>
      </form>

      {lastReport && (
        <div className="mt-6">
          <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted">
            Latest Upload Validation Result
          </p>
          <ValidationReportCard report={lastReport} />
        </div>
      )}
    </article>
  )
}
