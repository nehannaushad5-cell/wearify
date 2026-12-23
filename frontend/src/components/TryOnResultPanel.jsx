import { useState } from 'react'
import AuthenticatedImage from './AuthenticatedImage'

const STATUS_BADGE_MAP = {
  queued: {
    label: 'Queued',
    cls: 'border-amber-200 bg-amber-50 text-amber-900',
  },
  processing: {
    label: 'Synthesizing Look',
    cls: 'border-teal-200 bg-teal-50 text-[#0F766E]',
  },
  completed: {
    label: 'Completed',
    cls: 'border-emerald-200 bg-emerald-50 text-emerald-900',
  },
  failed: {
    label: 'Failed',
    cls: 'border-red-200 bg-red-50 text-red-800',
  },
}

const REGION_LABELS = {
  upper_body: 'Upper Body',
  lower_body: 'Lower Body',
  dresses: 'Full Dress',
}

function formatQualityTier(job) {
  if (!job) return 'Balanced'
  const preset = job.quality_preset
  const label =
    preset === 'draft' ? 'Draft' : preset === 'detail' ? 'Detail' : 'Balanced'
  return job.num_inference_steps ? `${label} (${job.num_inference_steps} steps)` : label
}

function formatDurationMs(ms) {
  if (typeof ms !== 'number' || Number.isNaN(ms)) return null
  if (ms < 1000) return `${Math.round(ms)} ms`
  return `${(ms / 1000).toFixed(1)}s`
}

function formatTimestamp(iso) {
  if (!iso) return ''
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export default function TryOnResultPanel({
  activeJob,
  selectedPhoto,
  selectedGarment,
  isSubmitting,
  submitError,
  pollingState,
  onRetryPoll,
  onDownloadResult,
  onRecoverSession,
  isDownloading,
}) {
  const [viewMode, setViewMode] = useState('result')

  const statusMeta = activeJob
    ? STATUS_BADGE_MAP[activeJob.status] || STATUS_BADGE_MAP.queued
    : null

  const isActive =
    activeJob?.status === 'queued' || activeJob?.status === 'processing'
  const isCompleted =
    activeJob?.status === 'completed' && Boolean(activeJob?.result_url)
  const personPreviewUrl = activeJob?.person_image_url || selectedPhoto?.image_url || ''
  const garmentPreviewUrl = activeJob?.garment_image_url || selectedGarment?.image_url || ''
  const durationLabel = formatDurationMs(activeJob?.inference_time_ms)
  const timestampLabel = formatTimestamp(activeJob?.completed_at || activeJob?.created_at)

  return (
    <aside className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-7 lg:sticky lg:top-24">
      <div className="flex items-start justify-between gap-3 border-b border-border-light pb-4">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#0F766E]">
            Fitting Mirror
          </p>
          <h2 className="mt-1 font-display text-lg font-semibold text-[#0F172A]">
            {isCompleted ? 'Generated Try-On Look' : 'Preview & Synthesis Status'}
          </h2>
        </div>

        {statusMeta && (
          <span
            className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${statusMeta.cls}`}
          >
            {isActive && (
              <span className="h-2 w-2 animate-pulse rounded-full bg-[#0F766E]" />
            )}
            {statusMeta.label}
          </span>
        )}
      </div>

      {/* Submission / API / Auth Errors */}
      {submitError && (
        <div
          role="alert"
          className="mt-4 rounded-xl border border-red-200 bg-red-50/90 p-4 text-xs text-red-800"
        >
          <p className="font-semibold text-red-900">{submitError.title}</p>
          <p className="mt-1 leading-relaxed">{submitError.message}</p>
          {submitError.status === 401 && (
            <button
              type="button"
              onClick={onRecoverSession}
              className="mt-2.5 inline-flex items-center rounded-lg bg-[#0F172A] px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-slate-800"
            >
              Sign In Again
            </button>
          )}
        </div>
      )}

      {/* Polling Notice (network pause / cap reached) */}
      {pollingState?.pausedReason && isActive && (
        <div
          role="status"
          className="mt-4 flex flex-col gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900"
        >
          <p>{pollingState.pausedReason}</p>
          <button
            type="button"
            onClick={onRetryPoll}
            className="self-start rounded-lg bg-[#0F172A] px-3 py-1.5 font-semibold text-white transition-colors hover:bg-slate-800"
          >
            Check Job Status
          </button>
        </div>
      )}

      {/* Active Job Progress Bar */}
      {(isSubmitting || isActive) && (
        <div className="mt-5 rounded-xl border border-border-light bg-surface-subtle p-4">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-[#0F172A]">
              {isSubmitting
                ? 'Submitting try-on request...'
                : activeJob?.status_message || 'Processing outfit synthesis...'}
            </span>
            <span className="font-semibold text-[#0F766E] tabular-nums">
              {isSubmitting ? '0%' : `${activeJob?.progress ?? 0}%`}
            </span>
          </div>
          <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-neutral-200">
            <div
              className="h-full rounded-full bg-[#0F766E] transition-all duration-500"
              style={{
                width: `${Math.max(4, isSubmitting ? 8 : (activeJob?.progress ?? 0))}%`,
              }}
            />
          </div>
          {activeJob && (
            <div className="mt-2.5 space-y-1 text-[11px] text-muted">
              <p>
                Provider: <span className="font-medium text-[#0F172A]">{activeJob.provider}</span> · Canvas:{' '}
                <span className="tabular-nums">
                  {activeJob.width} × {activeJob.height}px
                </span>
                {activeJob.num_inference_steps ? (
                  <>
                    {' '}
                    · <span className="tabular-nums">{activeJob.num_inference_steps} steps</span>
                  </>
                ) : null}
              </p>
              {activeJob.status === 'processing' && activeJob.provider?.startsWith('local_') && (
                <p className="text-[11px] text-slate-600">
                  Local Apple MPS synthesis is running sequentially—polling stays active automatically until completion (~8–10m on 20 steps).
                </p>
              )}
            </div>
          )}
        </div>
      )}

      {/* Completed Result Mirror */}
      {isCompleted ? (
        <div className="mt-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="inline-flex rounded-lg border border-border-light bg-surface-subtle p-1">
              <button
                type="button"
                onClick={() => setViewMode('result')}
                className={`rounded-md px-3 py-1 text-xs font-semibold transition-colors ${
                  viewMode === 'result'
                    ? 'bg-[#0F172A] text-white'
                    : 'text-muted hover:text-[#0F172A]'
                }`}
              >
                Try-On Look
              </button>
              <button
                type="button"
                onClick={() => setViewMode('compare')}
                disabled={!personPreviewUrl}
                className={`rounded-md px-3 py-1 text-xs font-semibold transition-colors disabled:opacity-40 ${
                  viewMode === 'compare'
                    ? 'bg-[#0F172A] text-white'
                    : 'text-muted hover:text-[#0F172A]'
                }`}
              >
                Before / After
              </button>
            </div>

            {durationLabel && (
              <span className="text-xs text-muted tabular-nums">
                {durationLabel}
              </span>
            )}
          </div>

          {viewMode === 'compare' && personPreviewUrl ? (
            <div className="grid grid-cols-2 gap-3">
              <div className="overflow-hidden rounded-xl border border-border-light bg-surface-subtle">
                <p className="border-b border-border-light bg-surface px-3 py-1.5 text-[11px] font-medium text-muted">
                  Original
                </p>
                <div className="aspect-[3/4]">
                  <AuthenticatedImage
                    src={personPreviewUrl}
                    alt="Original personal photograph"
                    className="h-full w-full object-cover object-top"
                  />
                </div>
              </div>
              <div className="overflow-hidden rounded-xl border border-[#0F766E]/40 bg-surface-subtle">
                <p className="border-b border-border-light bg-surface px-3 py-1.5 text-[11px] font-semibold text-[#0F766E]">
                  Try-On Result
                </p>
                <div className="aspect-[3/4]">
                  <AuthenticatedImage
                    src={activeJob.result_url}
                    alt="Generated virtual try-on look"
                    className="h-full w-full object-cover object-top"
                  />
                </div>
              </div>
            </div>
          ) : (
            <div className="aspect-[3/4] w-full overflow-hidden rounded-xl border border-border-light bg-surface-subtle">
              <AuthenticatedImage
                src={activeJob.result_url}
                alt="Generated virtual try-on look"
                className="h-full w-full object-contain"
              />
            </div>
          )}

          {(personPreviewUrl || garmentPreviewUrl) && (
            <div className="grid grid-cols-2 gap-3">
              <div className="flex items-center gap-2.5 rounded-xl border border-border-light bg-surface-subtle/60 p-2">
                <div className="h-14 w-11 shrink-0 overflow-hidden rounded-md border border-border-light bg-surface">
                  {personPreviewUrl ? (
                    <AuthenticatedImage
                      src={personPreviewUrl}
                      alt="Selected person photograph"
                      className="h-full w-full object-cover object-top"
                    />
                  ) : null}
                </div>
                <div className="min-w-0 text-[11px]">
                  <p className="font-semibold text-[#0F172A]">Person Input</p>
                  <p className="truncate text-muted">Saved profile photo</p>
                </div>
              </div>

              <div className="flex items-center gap-2.5 rounded-xl border border-border-light bg-surface-subtle/60 p-2">
                <div className="h-14 w-11 shrink-0 overflow-hidden rounded-md border border-border-light bg-surface p-0.5">
                  {garmentPreviewUrl ? (
                    <AuthenticatedImage
                      src={garmentPreviewUrl}
                      alt={activeJob.garment_name || selectedGarment?.name || 'Original garment'}
                      className="h-full w-full object-contain"
                    />
                  ) : null}
                </div>
                <div className="min-w-0 text-[11px]">
                  <p className="truncate font-semibold text-[#0F172A]">
                    {activeJob.garment_name || selectedGarment?.name || 'Original Garment'}
                  </p>
                  <p className="truncate text-muted">
                    {activeJob.garment_category || selectedGarment?.category_label || 'Garment'}
                  </p>
                </div>
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border-light bg-surface-subtle/70 px-4 py-3 text-xs">
            <div className="space-y-0.5 text-muted">
              <p>
                Quality:{' '}
                <span className="font-medium text-[#0F172A]">
                  {formatQualityTier(activeJob)}
                </span>{' '}
                · Region:{' '}
                <span className="font-medium text-[#0F172A]">
                  {REGION_LABELS[activeJob.tryon_region] || activeJob.tryon_region}
                </span>
              </p>
              <p className="tabular-nums">
                Engine: {activeJob.model_name || activeJob.provider} · {activeJob.width} ×{' '}
                {activeJob.height}px
                {activeJob.garment_photo_type
                  ? ` · Garment ${activeJob.garment_photo_type}`
                  : ''}
                {timestampLabel ? ` · ${timestampLabel}` : ''}
                {activeJob.seed !== null && activeJob.seed !== undefined
                  ? ` · Seed ${activeJob.seed}`
                  : ''}
              </p>
            </div>
            <button
              type="button"
              onClick={() => onDownloadResult(activeJob)}
              disabled={isDownloading}
              className="inline-flex items-center gap-2 rounded-lg bg-[#0F766E] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isDownloading ? 'Preparing...' : 'Download PNG'}
            </button>
          </div>
        </div>
      ) : activeJob?.status === 'failed' ? (
        <div
          role="alert"
          className="mt-5 rounded-xl border border-red-200 bg-red-50 p-5 text-sm text-red-900"
        >
          <p className="font-display font-semibold">Try-On Generation Failed</p>
          <p className="mt-1.5 text-xs leading-relaxed text-red-800">
            {activeJob.error_message ||
              'The synthesis worker could not complete this request.'}
          </p>
          {activeJob.error_code && (
            <p className="mt-2 text-[11px] font-mono text-red-700">
              Code: {activeJob.error_code}
            </p>
          )}
        </div>
      ) : (
        <div className="mt-5 space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <div className="overflow-hidden rounded-xl border border-border-light bg-surface-subtle">
              <p className="border-b border-border-light bg-surface px-3 py-1.5 text-[11px] font-medium text-muted">
                Selected Model
              </p>
              <div className="aspect-[3/4]">
                {selectedPhoto ? (
                  <AuthenticatedImage
                    src={selectedPhoto.image_url}
                    alt="Selected personal photograph"
                    className="h-full w-full object-cover object-top"
                  />
                ) : (
                  <div className="flex h-full items-center justify-center px-3 text-center text-xs text-muted">
                    Choose a profile photo
                  </div>
                )}
              </div>
            </div>

            <div className="overflow-hidden rounded-xl border border-border-light bg-surface-subtle">
              <p className="border-b border-border-light bg-surface px-3 py-1.5 text-[11px] font-medium text-muted">
                Selected Garment
              </p>
              <div className="aspect-[3/4] p-2">
                {selectedGarment ? (
                  <AuthenticatedImage
                    src={selectedGarment.thumbnail_url || selectedGarment.image_url}
                    alt={selectedGarment.name}
                    className="h-full w-full object-contain"
                  />
                ) : (
                  <div className="flex h-full items-center justify-center px-3 text-center text-xs text-muted">
                    Choose a clothing item
                  </div>
                )}
              </div>
            </div>
          </div>

          <p className="text-center text-xs leading-relaxed text-muted">
            Select a full-body photograph and a ready clothing item on the left,
            then click <span className="font-semibold text-[#0F172A]">Generate Try-On Look</span>.
          </p>
        </div>
      )}
    </aside>
  )
}
