import { useEffect, useRef, useState } from 'react'
import { useAuth } from '../hooks/useAuth'
import { ApiError, uploadGarment } from '../services/api'
import { GARMENT_CATEGORY_OPTIONS } from '../constants/garments'
import AuthenticatedImage from './AuthenticatedImage'

const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp'])
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024

function formatBytes(bytes) {
  if (!bytes) return '0 KB'
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export default function GarmentUploadPanel({
  onUploaded,
  garmentCount = 0,
  maxGarments = 24,
}) {
  const { token } = useAuth()
  const fileInputRef = useRef(null)

  const [category, setCategory] = useState('jackets')
  const [name, setName] = useState('')
  const [garmentPhotoType, setGarmentPhotoType] = useState('auto')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [previewDims, setPreviewDims] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [isUploading, setIsUploading] = useState(false)
  const [errorMessage, setErrorMessage] = useState('')
  const [lastUploaded, setLastUploaded] = useState(null)

  const limitReached = garmentCount >= maxGarments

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
    setLastUploaded(null)

    if (!ALLOWED_MIME_TYPES.has(file.type)) {
      setErrorMessage(
        'Unsupported image format. Please choose a JPEG, PNG, or WebP garment image.',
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

  const handleSubmit = async (event) => {
    event.preventDefault()
    if (!selectedFile || isUploading || limitReached) return

    setIsUploading(true)
    setUploadProgress(0)
    setErrorMessage('')

    try {
      const response = await uploadGarment(token, {
        file: selectedFile,
        category,
        name,
        garmentPhotoType,
        onProgress: (percent) => setUploadProgress(percent),
      })
      const garment = response?.data?.garment || null
      setLastUploaded(garment)
      setName('')
      resetSelection()

      if (typeof onUploaded === 'function' && garment) {
        onUploaded(garment)
      }
    } catch (error) {
      if (error instanceof ApiError) {
        setErrorMessage(error.message)
      } else {
        setErrorMessage('Garment upload failed. Please try again.')
      }
    } finally {
      setIsUploading(false)
    }
  }

  const lowResolutionHint =
    previewDims && (previewDims.width < 512 || previewDims.height < 512)

  return (
    <article className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-7">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 className="font-display text-lg font-semibold text-ink">
            Upload Clothing Item
          </h2>
          <p className="mt-1 text-sm text-muted">
            Flat-lays or model-worn garment photos (recommended ≥ 512 × 512px).
          </p>
        </div>
        <span className="shrink-0 rounded-full border border-border-light bg-surface-subtle px-2.5 py-0.5 text-xs font-medium text-muted tabular-nums">
          {garmentCount} / {maxGarments}
        </span>
      </div>

      <form onSubmit={handleSubmit} className="mt-6 space-y-5">
        {/* Garment Name */}
        <div>
          <label
            htmlFor="garment-name-input"
            className="block text-xs font-semibold uppercase tracking-wider text-muted"
          >
            Garment Name (Optional)
          </label>
          <input
            id="garment-name-input"
            type="text"
            value={name}
            maxLength={100}
            disabled={isUploading || limitReached}
            onChange={(event) => setName(event.target.value)}
            placeholder="e.g., Tailored Charcoal Overshirt"
            className="mt-1.5 block w-full rounded-lg border border-border-light bg-surface px-3.5 py-2.5 text-sm text-ink placeholder:text-neutral-400 focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-500/20 disabled:opacity-60"
          />
        </div>

        {/* Category Selection */}
        <div>
          <span className="block text-xs font-semibold uppercase tracking-wider text-muted">
            Select Garment Category
          </span>
          <div className="mt-2.5 grid grid-cols-2 gap-2 sm:grid-cols-3">
            {GARMENT_CATEGORY_OPTIONS.map((option) => {
              const active = category === option.value
              return (
                <button
                  key={option.value}
                  type="button"
                  disabled={isUploading}
                  onClick={() => setCategory(option.value)}
                  className={`rounded-xl border px-3 py-2.5 text-xs font-semibold transition-all duration-200 ${
                    active
                      ? 'border-emerald-500 bg-emerald-500/10 text-emerald-800 ring-1 ring-emerald-500/30'
                      : 'border-border-light bg-surface text-ink hover:border-ink/30'
                  }`}
                >
                  {option.label}
                </button>
              )
            })}
          </div>
        </div>

        {/* Garment Photo Type */}
        <div>
          <span className="block text-xs font-semibold uppercase tracking-wider text-muted">
            Garment Photo Style
          </span>
          <div className="mt-2 grid grid-cols-3 gap-2">
            {[
              { value: 'auto', label: 'Auto Detect' },
              { value: 'flat-lay', label: 'Flat-Lay' },
              { value: 'model', label: 'Model-Worn' },
            ].map((opt) => {
              const active = garmentPhotoType === opt.value
              return (
                <button
                  key={opt.value}
                  type="button"
                  disabled={isUploading}
                  onClick={() => setGarmentPhotoType(opt.value)}
                  className={`rounded-xl border px-3 py-2 text-xs font-semibold transition-all duration-200 ${
                    active
                      ? 'border-emerald-500 bg-emerald-500/10 text-emerald-800 ring-1 ring-emerald-500/30'
                      : 'border-border-light bg-surface text-ink hover:border-ink/30'
                  }`}
                >
                  {opt.label}
                </button>
              )
            })}
          </div>
        </div>

        {/* Dropzone */}
        <div>
          <span className="block text-xs font-semibold uppercase tracking-wider text-muted">
            Garment Photograph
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
              id="garment-file-input"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              disabled={isUploading || limitReached}
              onChange={(event) => handleFileSelected(event.target.files?.[0])}
              className="sr-only"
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
                  Drag and drop clothing photo here
                </p>
                <p className="mt-1 text-xs text-muted">
                  JPEG, PNG, or WebP up to 10 MB
                </p>
                <button
                  type="button"
                  disabled={isUploading || limitReached}
                  onClick={() => fileInputRef.current?.click()}
                  className="mt-4 inline-flex items-center justify-center rounded-lg border border-border-light bg-surface px-4 py-2 text-xs font-semibold text-ink transition-colors duration-200 hover:border-ink/40 disabled:opacity-50"
                >
                  Select Garment Image
                </button>
              </div>
            ) : (
              <div className="flex flex-col items-center gap-4 sm:flex-row sm:text-left">
                <img
                  src={previewUrl}
                  alt="Selected garment preview"
                  className="h-36 w-28 shrink-0 rounded-lg border border-border-light bg-white object-contain"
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

                  {lowResolutionHint && (
                    <p className="mt-2 rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900">
                      Below recommended 512 × 512px. Uploading works, though sharper fabric details perform better during try-on.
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

        {isUploading && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs font-medium text-ink">
              <span>Uploading, segmenting &amp; generating thumbnail...</span>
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
            Maximum limit of {maxGarments} saved garments reached. Delete an item to upload another.
          </div>
        )}

        <button
          type="submit"
          disabled={!selectedFile || isUploading || limitReached}
          className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-500 px-5 py-3 text-sm font-semibold text-midnight transition-colors duration-200 hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-55"
        >
          {isUploading ? 'Processing Garment...' : 'Upload Garment'}
        </button>
      </form>

      {lastUploaded && (
        <div className="mt-6 rounded-xl border border-emerald-200 bg-emerald-50/40 p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-emerald-900">
              Saved &amp; Segmented: {lastUploaded.name}
            </span>
            <span className="text-[11px] text-muted tabular-nums">
              {lastUploaded.segmentation_metadata?.processing_time_ms} ms
            </span>
          </div>

          {lastUploaded.validation_report?.feedback?.length > 0 && (
            <ul className="mt-2 space-y-1">
              {lastUploaded.validation_report.feedback.map((tip) => (
                <li key={tip} className="text-xs text-amber-900">
                  • {tip}
                </li>
              ))}
            </ul>
          )}

          {lastUploaded.segmented_url && (
            <div className="mt-3 flex items-center gap-3">
              <div className="h-16 w-14 shrink-0 overflow-hidden rounded-lg border border-border-light bg-white p-1">
                <AuthenticatedImage
                  src={lastUploaded.segmented_url}
                  alt={`${lastUploaded.name} segmented preview`}
                  className="h-full w-full object-contain"
                />
              </div>
              <div className="text-xs text-muted">
                <p>
                  Background cutout ready (
                  {Math.round(
                    (lastUploaded.segmentation_metadata?.foreground_coverage || 0) * 100,
                  )}
                  % subject area).
                </p>
                {lastUploaded.segmentation_metadata?.dominant_colors?.length > 0 && (
                  <div className="mt-1.5 flex items-center gap-1.5">
                    <span>Palette:</span>
                    {lastUploaded.segmentation_metadata.dominant_colors.map((hex) => (
                      <span
                        key={hex}
                        title={hex}
                        className="h-3.5 w-3.5 rounded-full border border-border-light"
                        style={{ backgroundColor: hex }}
                      />
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </article>
  )
}
