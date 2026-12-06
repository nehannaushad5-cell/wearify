import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import AuthenticatedImage from '../components/AuthenticatedImage'
import GarmentUploadPanel from '../components/GarmentUploadPanel'
import { GARMENT_CATEGORY_OPTIONS } from '../constants/garments'
import { useAuth } from '../hooks/useAuth'
import {
  ApiError,
  deleteGarment,
  fetchGarmentDetail,
  fetchGarments,
} from '../services/api'

const FILTER_TABS = [
  { value: '', label: 'All' },
  ...GARMENT_CATEGORY_OPTIONS,
]

function formatDate(isoString) {
  if (!isoString) return '—'
  const date = new Date(isoString)
  if (Number.isNaN(date.getTime())) return '—'
  return date.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  })
}

export default function GarmentsPage() {
  const { token } = useAuth()

  const [garments, setGarments] = useState([])
  const [summary, setSummary] = useState({
    total_count: 0,
    max_garments: 24,
    counts_by_category: {},
  })
  const [activeFilter, setActiveFilter] = useState('')
  const [isLoading, setIsLoading] = useState(() => Boolean(token))
  const [loadError, setLoadError] = useState('')
  const [banner, setBanner] = useState({ type: '', message: '' })

  const [selectedGarment, setSelectedGarment] = useState(null)
  const [previewVariant, setPreviewVariant] = useState('original')
  const [confirmDeleteId, setConfirmDeleteId] = useState(null)
  const [busyId, setBusyId] = useState(null)

  const refreshGarments = useCallback(async () => {
    if (!token) return
    try {
      const res = await fetchGarments(token)
      setGarments(res?.data?.garments || [])
      if (res?.data?.garment_summary) {
        setSummary(res.data.garment_summary)
      }
      setLoadError('')
    } catch (error) {
      setLoadError(
        error instanceof ApiError
          ? error.message
          : 'Could not load your garments.',
      )
    } finally {
      setIsLoading(false)
    }
  }, [token])

  useEffect(() => {
    if (!token) {
      return undefined
    }

    let active = true
    fetchGarments(token)
      .then((res) => {
        if (!active) return
        setGarments(res?.data?.garments || [])
        if (res?.data?.garment_summary) {
          setSummary(res.data.garment_summary)
        }
        setLoadError('')
      })
      .catch((error) => {
        if (!active) return
        setLoadError(
          error instanceof ApiError
            ? error.message
            : 'Could not load your garments.',
        )
      })
      .finally(() => {
        if (active) setIsLoading(false)
      })

    return () => {
      active = false
    }
  }, [token])

  const handleGarmentUploaded = async () => {
    setBanner({
      type: 'success',
      message: 'Garment saved, validated, and segmented.',
    })
    await refreshGarments()
  }

  const handleInspectGarment = async (garment) => {
    setPreviewVariant('original')
    setSelectedGarment(garment)
    try {
      const res = await fetchGarmentDetail(token, garment.id)
      if (res?.data?.garment) {
        setSelectedGarment(res.data.garment)
      }
    } catch {
      // Keep list metadata if detail refresh fails transiently
    }
  }

  const handleDeleteGarment = async (garmentId) => {
    if (busyId) return
    setBusyId(garmentId)
    setBanner({ type: '', message: '' })

    try {
      await deleteGarment(token, garmentId)
      setConfirmDeleteId(null)
      if (selectedGarment?.id === garmentId) {
        setSelectedGarment(null)
      }
      setBanner({
        type: 'success',
        message: 'Garment and processed assets removed.',
      })
      await refreshGarments()
    } catch (error) {
      setBanner({
        type: 'error',
        message:
          error instanceof ApiError
            ? error.message
            : 'Unable to delete garment.',
      })
    } finally {
      setBusyId(null)
    }
  }

  const visibleGarments = activeFilter
    ? garments.filter((item) => item.category === activeFilter)
    : garments

  const activeVariantUrl = selectedGarment
    ? previewVariant === 'segmented' && selectedGarment.segmented_url
      ? selectedGarment.segmented_url
      : previewVariant === 'mask' && selectedGarment.mask_url
        ? selectedGarment.mask_url
        : selectedGarment.image_url
    : null

  return (
    <section className="min-h-[calc(100vh-12rem)] bg-surface-subtle">
      {/* Midnight Header */}
      <div className="border-b border-midnight-border bg-midnight text-white">
        <div className="mx-auto flex max-w-7xl flex-col justify-between gap-6 px-5 py-10 sm:px-8 lg:flex-row lg:items-center lg:px-12">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              <span className="text-xs font-medium tracking-wide text-emerald-300">
                Wardrobe &amp; Garment Library
              </span>
            </div>
            <h1 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              Your Saved Garments
            </h1>
            <p className="mt-2 max-w-2xl text-sm text-neutral-300">
              Upload clothing photographs across categories, review automatic
              background cutouts, and prepare pieces for virtual try-on.
            </p>
          </div>

          <div className="flex flex-wrap gap-3">
            <Link
              to="/dashboard"
              className="inline-flex items-center justify-center rounded-lg border border-midnight-border bg-midnight-card px-5 py-2.5 text-sm font-medium text-neutral-200 transition-colors duration-200 hover:border-neutral-500 hover:text-white"
            >
              Back to Dashboard
            </Link>
            <Link
              to="/profile"
              className="inline-flex items-center justify-center rounded-lg border border-midnight-border bg-midnight-card px-5 py-2.5 text-sm font-medium text-neutral-200 transition-colors duration-200 hover:border-emerald-500/40 hover:text-white"
            >
              Profile Photos
            </Link>
          </div>
        </div>
      </div>

      <div className="mx-auto max-w-7xl space-y-8 px-5 py-10 sm:px-8 lg:px-12">
        {loadError && (
          <div
            role="alert"
            className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
          >
            {loadError}
          </div>
        )}

        <div className="grid grid-cols-1 items-start gap-8 lg:grid-cols-12">
          {/* Upload Panel */}
          <div className="lg:col-span-5">
            <GarmentUploadPanel
              onUploaded={handleGarmentUploaded}
              garmentCount={summary.total_count}
              maxGarments={summary.max_garments}
            />
          </div>

          {/* Saved Garments Gallery */}
          <div className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-7 lg:col-span-7">
            <div className="flex flex-col justify-between gap-4 border-b border-border-light pb-5 sm:flex-row sm:items-center">
              <div>
                <h2 className="font-display text-lg font-semibold text-ink">
                  Garment Collection
                </h2>
                <p className="mt-1 text-sm text-muted">
                  Click Inspect on any garment to view original, cutout, and mask outputs.
                </p>
              </div>
              <span className="shrink-0 text-xs font-medium text-muted tabular-nums">
                {garments.length} item{garments.length === 1 ? '' : 's'}
              </span>
            </div>

            {/* Category Filters */}
            <div className="mt-4 flex flex-wrap gap-2">
              {FILTER_TABS.map((tab) => {
                const active = activeFilter === tab.value
                return (
                  <button
                    key={tab.label}
                    type="button"
                    onClick={() => setActiveFilter(tab.value)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors duration-200 ${
                      active
                        ? 'border-midnight bg-midnight text-white'
                        : 'border-border-light bg-surface text-muted hover:border-ink/30 hover:text-ink'
                    }`}
                  >
                    {tab.label}
                  </button>
                )
              })}
            </div>

            {banner.message && (
              <div
                className={`mt-4 rounded-lg border px-4 py-2.5 text-xs font-medium ${
                  banner.type === 'error'
                    ? 'border-red-200 bg-red-50 text-red-700'
                    : 'border-emerald-200 bg-emerald-50 text-emerald-800'
                }`}
              >
                {banner.message}
              </div>
            )}

            {isLoading ? (
              <div className="flex min-h-64 items-center justify-center text-sm text-muted">
                <span className="mr-2.5 h-4 w-4 animate-spin rounded-full border-2 border-emerald-500 border-t-transparent" />
                Loading saved garments...
              </div>
            ) : visibleGarments.length === 0 ? (
              <div className="mt-6 flex min-h-64 flex-col items-center justify-center rounded-xl border border-dashed border-border-light bg-surface-subtle/60 px-6 py-12 text-center">
                <p className="font-display text-base font-semibold text-ink">
                  {activeFilter
                    ? 'No garments in this category yet'
                    : 'Your garment library is empty'}
                </p>
                <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-muted">
                  Upload T-shirts, shirts, trousers, jeans, dresses, or jackets using the
                  upload panel to build your private try-on wardrobe.
                </p>
              </div>
            ) : (
              <div className="mt-6 grid grid-cols-1 gap-5 sm:grid-cols-2">
                {visibleGarments.map((garment) => {
                  const isConfirmingDelete = confirmDeleteId === garment.id
                  const isBusy = busyId === garment.id
                  const passed = garment.validation_status === 'passed'
                  const colors = garment.segmentation_metadata?.dominant_colors || []

                  return (
                    <article
                      key={garment.id}
                      className="flex flex-col overflow-hidden rounded-xl border border-border-light bg-surface transition-all duration-200 hover:border-ink/25"
                    >
                      <div className="relative aspect-[3/4] overflow-hidden bg-surface-subtle p-3">
                        <AuthenticatedImage
                          src={garment.thumbnail_url || garment.image_url}
                          alt={garment.name}
                          className="h-full w-full object-contain"
                        />

                        <div className="absolute top-2.5 left-2.5 flex flex-wrap gap-1.5">
                          <span className="rounded-full bg-midnight/90 px-2.5 py-0.5 text-[10px] font-semibold text-white">
                            {garment.category_label}
                          </span>
                          <span
                            className={`rounded-full px-2.5 py-0.5 text-[10px] font-semibold ${
                              passed
                                ? 'bg-emerald-500/90 text-midnight'
                                : 'bg-amber-400/95 text-midnight'
                            }`}
                          >
                            {passed ? 'Ready' : 'Quality Tips'}
                          </span>
                        </div>
                      </div>

                      <div className="flex flex-1 flex-col justify-between p-4">
                        <div>
                          <div className="flex items-start justify-between gap-2">
                            <h3 className="truncate text-sm font-semibold text-ink">
                              {garment.name}
                            </h3>
                            <span className="shrink-0 text-[11px] text-muted tabular-nums">
                              {garment.width} × {garment.height}
                            </span>
                          </div>

                          <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-muted">
                            <span>Added {formatDate(garment.created_at)}</span>
                            {colors.length > 0 && (
                              <div className="flex items-center gap-1">
                                {colors.map((hex) => (
                                  <span
                                    key={hex}
                                    title={hex}
                                    className="h-3 w-3 rounded-full border border-border-light"
                                    style={{ backgroundColor: hex }}
                                  />
                                ))}
                              </div>
                            )}
                          </div>
                        </div>

                        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-border-light pt-3">
                          <button
                            type="button"
                            onClick={() => handleInspectGarment(garment)}
                            className="rounded-md border border-border-light px-2.5 py-1.5 text-[11px] font-semibold text-ink transition-colors duration-200 hover:border-emerald-500/40 hover:text-emerald-700"
                          >
                            Inspect Details
                          </button>

                          {!isConfirmingDelete ? (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => setConfirmDeleteId(garment.id)}
                              className="ml-auto rounded-md px-2 py-1.5 text-[11px] font-medium text-muted transition-colors duration-200 hover:text-red-600"
                            >
                              Delete
                            </button>
                          ) : (
                            <div className="ml-auto flex items-center gap-1.5">
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleDeleteGarment(garment.id)}
                                className="rounded-md bg-red-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-red-700"
                              >
                                {isBusy ? '...' : 'Confirm'}
                              </button>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => setConfirmDeleteId(null)}
                                className="rounded-md px-2 py-1 text-[11px] font-medium text-muted hover:text-ink"
                              >
                                Cancel
                              </button>
                            </div>
                          )}
                        </div>
                      </div>
                    </article>
                  )
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Garment Detail & Segmentation Modal */}
      {selectedGarment && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`Details for ${selectedGarment.name}`}
          className="fixed inset-0 z-50 flex items-center justify-center bg-midnight/75 p-4 backdrop-blur-xs"
        >
          <div className="max-h-[90vh] w-full max-w-3xl overflow-y-auto rounded-2xl border border-border-light bg-surface p-6 shadow-2xl sm:p-8">
            <div className="flex items-start justify-between gap-4 border-b border-border-light pb-4">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-emerald-700">
                  {selectedGarment.category_label} · {selectedGarment.tryon_region.replace('_', ' ')}
                </p>
                <h2 className="mt-1 font-display text-2xl font-semibold text-ink">
                  {selectedGarment.name}
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setSelectedGarment(null)}
                className="rounded-lg border border-border-light px-3 py-1.5 text-xs font-semibold text-muted hover:border-ink/40 hover:text-ink"
              >
                Close
              </button>
            </div>

            <div className="mt-6 grid grid-cols-1 gap-6 md:grid-cols-12">
              <div className="md:col-span-6">
                <div className="flex gap-2">
                  {[
                    { key: 'original', label: 'Original', enabled: true },
                    {
                      key: 'segmented',
                      label: 'Cutout',
                      enabled: Boolean(selectedGarment.segmented_url),
                    },
                    {
                      key: 'mask',
                      label: 'Mask',
                      enabled: Boolean(selectedGarment.mask_url),
                    },
                  ].map((tab) => (
                    <button
                      key={tab.key}
                      type="button"
                      disabled={!tab.enabled}
                      onClick={() => setPreviewVariant(tab.key)}
                      className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors ${
                        previewVariant === tab.key
                          ? 'border-midnight bg-midnight text-white'
                          : 'border-border-light bg-surface text-muted hover:text-ink disabled:opacity-40'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                <div
                  className={`mt-3 aspect-[3/4] overflow-hidden rounded-xl border border-border-light p-3 ${
                    previewVariant === 'mask' ? 'bg-midnight' : 'bg-surface-subtle'
                  }`}
                >
                  {activeVariantUrl && (
                    <AuthenticatedImage
                      src={activeVariantUrl}
                      alt={`${selectedGarment.name} ${previewVariant}`}
                      className="h-full w-full object-contain"
                    />
                  )}
                </div>
              </div>

              <div className="space-y-4 md:col-span-6">
                <div className="rounded-xl border border-border-light bg-surface-subtle/60 p-4 text-xs">
                  <p className="font-semibold uppercase tracking-wider text-muted">
                    Image &amp; Segmentation Metadata
                  </p>
                  <dl className="mt-3 space-y-2">
                    <div className="flex justify-between">
                      <dt className="text-muted">Dimensions</dt>
                      <dd className="font-medium text-ink tabular-nums">
                        {selectedGarment.width} × {selectedGarment.height}px
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-muted">Segmentation Method</dt>
                      <dd className="font-medium text-ink">
                        {selectedGarment.segmentation_metadata?.segmentation_method || '—'}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-muted">Foreground Coverage</dt>
                      <dd className="font-medium text-ink tabular-nums">
                        {selectedGarment.segmentation_metadata
                          ? `${Math.round(selectedGarment.segmentation_metadata.foreground_coverage * 100)}%`
                          : '—'}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-muted">Processing Time</dt>
                      <dd className="font-medium text-ink tabular-nums">
                        {selectedGarment.segmentation_metadata?.processing_time_ms
                          ? `${selectedGarment.segmentation_metadata.processing_time_ms} ms`
                          : '—'}
                      </dd>
                    </div>
                  </dl>
                </div>

                {selectedGarment.validation_report && (
                  <div className="rounded-xl border border-border-light bg-surface p-4 text-xs">
                    <p className="font-semibold text-ink">
                      {selectedGarment.validation_report.summary}
                    </p>
                    {selectedGarment.validation_report.feedback?.length > 0 && (
                      <ul className="mt-2 space-y-1 text-amber-900">
                        {selectedGarment.validation_report.feedback.map((tip) => (
                          <li key={tip}>• {tip}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  )
}
