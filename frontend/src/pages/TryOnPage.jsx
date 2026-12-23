import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import AuthenticatedImage from '../components/AuthenticatedImage'
import GarmentUploadPanel from '../components/GarmentUploadPanel'
import PhotoUploadPanel from '../components/PhotoUploadPanel'
import TryOnResultPanel from '../components/TryOnResultPanel'
import { GARMENT_CATEGORY_OPTIONS } from '../constants/garments'
import { useAuth } from '../hooks/useAuth'
import {
  ApiError,
  deleteTryOnJob,
  downloadProtectedAsset,
  fetchGarments,
  fetchTryOnHistory,
  fetchTryOnJob,
  fetchUserPhotos,
  submitTryOnJob,
} from '../services/api'

const PHOTO_CATEGORY_LABELS = {
  full_body_front: 'Full-Body Front',
  side_angled: 'Side / Angled',
  upper_body: 'Upper-Body',
}

const REGION_LABELS = {
  upper_body: 'Upper Body',
  lower_body: 'Lower Body',
  dresses: 'Full Dress',
}

const REGION_OPTIONS = [
  { value: 'upper_body', label: 'Upper Body' },
  { value: 'lower_body', label: 'Lower Body' },
  { value: 'dresses', label: 'Full Dress' },
]

const QUALITY_PRESETS = [
  {
    id: 'draft',
    label: 'Draft',
    steps: 14,
    note: 'Fast preview (~6m M2)',
  },
  {
    id: 'balanced',
    label: 'Balanced',
    steps: 20,
    note: 'Official preset (~8–10m M2)',
  },
  {
    id: 'detail',
    label: 'Detail',
    steps: 28,
    note: 'Max steps (~12m+ M2)',
  },
]

function resolveQualityLabel(job) {
  const preset = job?.quality_preset
  if (preset === 'draft') return 'Draft (14 steps)'
  if (preset === 'detail') return 'Detail (28 steps)'
  if (preset === 'balanced') return 'Balanced (20 steps)'
  if (job?.num_inference_steps) {
    return `${job.num_inference_steps} steps`
  }
  return 'Balanced'
}

const GARMENT_FILTERS = [
  { value: '', label: 'All' },
  ...GARMENT_CATEGORY_OPTIONS,
]

const HISTORY_FILTERS = [
  { value: '', label: 'All' },
  { value: 'completed', label: 'Completed' },
  { value: 'processing', label: 'Processing' },
  { value: 'queued', label: 'Queued' },
  { value: 'failed', label: 'Failed' },
]

const CANVAS_PRESETS = [
  { id: '576x768', label: '576 × 768 (Balanced)', width: 576, height: 768 },
  { id: '384x512', label: '384 × 512 (Fast Draft)', width: 384, height: 512 },
  { id: '768x1024', label: '768 × 1024 (High-Res)', width: 768, height: 1024 },
]

const PROVIDER_OPTIONS = [
  { value: '', label: 'Auto (Backend Default)' },
  { value: 'local_fashn', label: 'Local FASHN v1.5 (Apple MPS)' },
  { value: 'local_catvton', label: 'Local CatVTON (Apple MPS)' },
  { value: 'mock', label: 'Mock Preview (Fast Test)' },
  { value: 'hosted', label: 'Hosted GPU (Future Cloud)' },
]

const CLIENT_PROVIDER_DEFAULTS = {
  local_fashn: { num_inference_steps: 20, guidance_scale: 1.5 },
  local_catvton: { num_inference_steps: 28, guidance_scale: 3.5 },
  mock: { num_inference_steps: 20, guidance_scale: 3.5 },
}

const GARMENT_PHOTO_TYPE_OPTIONS = [
  { value: 'auto', label: 'Auto Detect' },
  { value: 'flat-lay', label: 'Flat-Lay' },
  { value: 'model', label: 'Model-Worn' },
]

const POLL_INTERVAL_FAST_MS = 1800
const POLL_INTERVAL_STEADY_MS = 3000
const FAST_POLL_PHASE_COUNT = 15
const MAX_STALL_POLL_ATTEMPTS = 600
const MAX_CONSECUTIVE_POLL_ERRORS = 5

function formatShortDate(iso) {
  if (!iso) return '—'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return '—'
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function mapSubmitError(error) {
  if (!(error instanceof ApiError)) {
    return {
      status: 0,
      title: 'Submission Failed',
      message: 'An unexpected error occurred while submitting your try-on job.',
    }
  }
  if (error.status === 401) {
    return {
      status: 401,
      title: 'Session Expired',
      message: 'Your authentication token is missing or expired. Please sign in again.',
    }
  }
  if (error.status === 429) {
    return {
      status: 429,
      title: 'Queue Limit Reached',
      message: error.message,
    }
  }
  if (error.status === 501) {
    return {
      status: 501,
      title: 'Provider Unavailable',
      message: error.message,
    }
  }
  return {
    status: error.status,
    title: error.status === 400 ? 'Invalid Selection or Parameters' : 'Unable to Start Try-On',
    message: error.message,
  }
}

export default function TryOnPage() {
  const navigate = useNavigate()
  const { token, logout } = useAuth()

  const [photos, setPhotos] = useState([])
  const [photoSummary, setPhotoSummary] = useState({ max_photos: 12 })
  const [garments, setGarments] = useState([])
  const [garmentSummary, setGarmentSummary] = useState({ max_garments: 24 })
  const [history, setHistory] = useState([])
  const [historySummary, setHistorySummary] = useState({ allow_mock_provider: true })
  const [historyFilter, setHistoryFilter] = useState('')

  const [selectedPhotoId, setSelectedPhotoId] = useState('')
  const [selectedGarmentId, setSelectedGarmentId] = useState('')
  const [selectedRegion, setSelectedRegion] = useState('upper_body')
  const [garmentCategoryFilter, setGarmentCategoryFilter] = useState('')

  const [showPhotoUpload, setShowPhotoUpload] = useState(false)
  const [showGarmentUpload, setShowGarmentUpload] = useState(false)
  const [showAdvanced, setShowAdvanced] = useState(false)

  // Inference configuration
  const [provider, setProvider] = useState('')
  const [garmentPhotoType, setGarmentPhotoType] = useState('auto')
  const [canvasPreset, setCanvasPreset] = useState('576x768')
  const [numSteps, setNumSteps] = useState(20)
  const [guidanceScale, setGuidanceScale] = useState(1.5)
  const [seedInput, setSeedInput] = useState('')

  const [isLoadingWorkspace, setIsLoadingWorkspace] = useState(() => Boolean(token))
  const [workspaceError, setWorkspaceError] = useState('')
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState(null)

  const [activeJob, setActiveJob] = useState(null)
  const [pollTrigger, setPollTrigger] = useState(0)
  const [pollingState, setPollingState] = useState({ pausedReason: '' })
  const [isDownloading, setIsDownloading] = useState(false)
  const [confirmDeleteId, setConfirmDeleteId] = useState(null)
  const [deletingId, setDeletingId] = useState(null)
  const resultPanelRef = useRef(null)

  const scrollResultIntoView = useCallback(() => {
    window.requestAnimationFrame(() => {
      resultPanelRef.current?.scrollIntoView({
        behavior: 'smooth',
        block: 'nearest',
      })
    })
  }, [])

  const refreshHistory = useCallback(async () => {
    if (!token) return
    try {
      const res = await fetchTryOnHistory(token, { limit: 20 })
      setHistory(res?.data?.jobs || [])
    } catch {
      // Keep UI usable if background history refresh fails transiently
    }
  }, [token])

  const loadWorkspace = useCallback(async () => {
    if (!token) return
    try {
      const [photosRes, garmentsRes, historyRes] = await Promise.all([
        fetchUserPhotos(token),
        fetchGarments(token),
        fetchTryOnHistory(token, { limit: 20 }),
      ])

      const loadedPhotos = photosRes?.data?.photos || []
      const loadedGarments = garmentsRes?.data?.garments || []
      const loadedHistory = historyRes?.data?.jobs || []

      setPhotos(loadedPhotos)
      setPhotoSummary(photosRes?.data?.photo_summary || { max_photos: 12 })
      setGarments(loadedGarments)
      setGarmentSummary(garmentsRes?.data?.garment_summary || { max_garments: 24 })
      setHistory(loadedHistory)
      if (historyRes?.data?.summary) {
        setHistorySummary(historyRes.data.summary)
      }
      setWorkspaceError('')

      setSelectedPhotoId((prev) => {
        if (prev && loadedPhotos.some((p) => p.id === prev)) return prev
        const primary = loadedPhotos.find((p) => p.is_primary)
        return primary?.id || loadedPhotos[0]?.id || ''
      })

      setSelectedGarmentId((prev) => {
        if (prev && loadedGarments.some((g) => g.id === prev)) return prev
        const ready = loadedGarments.find((g) => g.processing_status === 'completed')
        return ready?.id || loadedGarments[0]?.id || ''
      })

      setActiveJob((prev) => {
        if (prev) return prev
        const inFlight = loadedHistory.find(
          (j) => j.status === 'queued' || j.status === 'processing',
        )
        return inFlight || null
      })
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) {
        logout?.()
      }
      setWorkspaceError(
        error instanceof ApiError
          ? error.message
          : 'Could not load your photos, garments, or try-on history.',
      )
    } finally {
      setIsLoadingWorkspace(false)
    }
  }, [token, logout])

  useEffect(() => {
    if (!token) return undefined
    let active = true
    Promise.all([
      fetchUserPhotos(token),
      fetchGarments(token),
      fetchTryOnHistory(token, { limit: 20 }),
    ])
      .then(([photosRes, garmentsRes, historyRes]) => {
        if (!active) return
        const loadedPhotos = photosRes?.data?.photos || []
        const loadedGarments = garmentsRes?.data?.garments || []
        const loadedHistory = historyRes?.data?.jobs || []

        setPhotos(loadedPhotos)
        setPhotoSummary(photosRes?.data?.photo_summary || { max_photos: 12 })
        setGarments(loadedGarments)
        setGarmentSummary(garmentsRes?.data?.garment_summary || { max_garments: 24 })
        setHistory(loadedHistory)
        if (historyRes?.data?.summary) {
          const summary = historyRes.data.summary
          setHistorySummary(summary)
          const eff = summary.default_provider || 'local_catvton'
          const pDefaults =
            summary.provider_defaults?.[eff] ||
            CLIENT_PROVIDER_DEFAULTS[eff] ||
            CLIENT_PROVIDER_DEFAULTS.local_catvton
          setNumSteps(pDefaults.num_inference_steps)
          setGuidanceScale(pDefaults.guidance_scale)
        }
        setWorkspaceError('')

        const primary = loadedPhotos.find((p) => p.is_primary)
        setSelectedPhotoId(primary?.id || loadedPhotos[0]?.id || '')
        const readyGarment = loadedGarments.find(
          (g) => g.processing_status === 'completed',
        )
        const initialGarment = readyGarment || loadedGarments[0] || null
        setSelectedGarmentId(initialGarment?.id || '')
        if (initialGarment?.tryon_region) {
          setSelectedRegion(initialGarment.tryon_region)
        }
        setGarmentPhotoType(initialGarment?.garment_photo_type || 'auto')

        const inFlight = loadedHistory.find(
          (j) => j.status === 'queued' || j.status === 'processing',
        )
        if (inFlight) {
          setActiveJob(inFlight)
        }
      })
      .catch((error) => {
        if (!active) return
        if (error instanceof ApiError && error.status === 401) {
          logout?.()
        }
        setWorkspaceError(
          error instanceof ApiError
            ? error.message
            : 'Unable to load Virtual Try-On Studio data.',
        )
      })
      .finally(() => {
        if (active) setIsLoadingWorkspace(false)
      })

    return () => {
      active = false
    }
  }, [token, logout])

  // Controlled polling while activeJob is queued or processing
  const activeJobId = activeJob?.id || null
  const activeJobStatus = activeJob?.status || null

  useEffect(() => {
    const isRunning =
      activeJobStatus === 'queued' || activeJobStatus === 'processing'
    if (!token || !activeJobId || !isRunning) {
      return undefined
    }

    let cancelled = false
    let timeoutId = null
    let totalPolls = 0
    let staleAttempts = 0
    let consecutiveErrors = 0
    let lastObservedSignature = ''
    const controller = new AbortController()

    const pollOnce = async () => {
      if (cancelled) return
      totalPolls += 1
      staleAttempts += 1

      if (staleAttempts > MAX_STALL_POLL_ATTEMPTS) {
        setPollingState({
          pausedReason:
            'No job progress update was received for 30 minutes. Click Check Job Status to inspect the worker.',
        })
        return
      }

      try {
        const res = await fetchTryOnJob(token, activeJobId, {
          signal: controller.signal,
        })
        if (cancelled) return

        consecutiveErrors = 0
        const updatedJob = res?.data?.job
        if (!updatedJob) {
          return
        }

        const nextSignature = `${updatedJob.status}|${updatedJob.progress}|${updatedJob.status_message || ''}|${updatedJob.updated_at || ''}`
        if (nextSignature !== lastObservedSignature) {
          lastObservedSignature = nextSignature
          staleAttempts = 0
        }

        setActiveJob(updatedJob)
        setHistory((prev) => {
          const exists = prev.some((item) => item.id === updatedJob.id)
          if (!exists) return [updatedJob, ...prev]
          return prev.map((item) => (item.id === updatedJob.id ? updatedJob : item))
        })

        if (updatedJob.status === 'queued' || updatedJob.status === 'processing') {
          const nextDelay =
            updatedJob.status === 'processing' && totalPolls >= FAST_POLL_PHASE_COUNT
              ? POLL_INTERVAL_STEADY_MS
              : POLL_INTERVAL_FAST_MS
          timeoutId = window.setTimeout(pollOnce, nextDelay)
        } else {
          setPollingState({ pausedReason: '' })
          refreshHistory()
          scrollResultIntoView()
        }
      } catch (error) {
        if (cancelled || error?.name === 'AbortError') return

        if (error instanceof ApiError && error.status === 401) {
          setSubmitError(mapSubmitError(error))
          setPollingState({
            pausedReason: 'Your session expired. Sign in again to view this job.',
          })
          return
        }

        consecutiveErrors += 1
        if (consecutiveErrors >= MAX_CONSECUTIVE_POLL_ERRORS) {
          setPollingState({
            pausedReason:
              error instanceof ApiError
                ? `${error.message} Polling paused to avoid continuous retries.`
                : 'Network error while polling job status. Click Check Job Status to retry.',
          })
          return
        }

        timeoutId = window.setTimeout(pollOnce, POLL_INTERVAL_STEADY_MS * 2)
      }
    }

    timeoutId = window.setTimeout(pollOnce, POLL_INTERVAL_FAST_MS)

    return () => {
      cancelled = true
      controller.abort()
      if (timeoutId !== null) {
        window.clearTimeout(timeoutId)
      }
    }
  }, [
    token,
    activeJobId,
    activeJobStatus,
    pollTrigger,
    refreshHistory,
    scrollResultIntoView,
  ])

  const selectedPhoto = useMemo(
    () => photos.find((p) => p.id === selectedPhotoId) || null,
    [photos, selectedPhotoId],
  )

  const selectedGarment = useMemo(
    () => garments.find((g) => g.id === selectedGarmentId) || null,
    [garments, selectedGarmentId],
  )

  const visibleGarments = useMemo(
    () =>
      garmentCategoryFilter
        ? garments.filter((g) => g.category === garmentCategoryFilter)
        : garments,
    [garments, garmentCategoryFilter],
  )

  const visibleHistory = useMemo(
    () =>
      historyFilter
        ? history.filter((item) => item.status === historyFilter)
        : history,
    [history, historyFilter],
  )

  const garmentNotReady =
    selectedGarment && selectedGarment.processing_status !== 'completed'

  const framingIncompatible = useMemo(() => {
    if (!selectedPhoto || !selectedGarment) return false
    const framing =
      selectedPhoto.preprocessing_metadata?.pose_analysis?.framing_classification
    const isUpperOnly =
      selectedPhoto.category === 'upper_body' || framing === 'upper_body'
    return (
      isUpperOnly &&
      (selectedRegion === 'lower_body' || selectedRegion === 'dresses')
    )
  }, [selectedPhoto, selectedGarment, selectedRegion])

  const availableProviders = useMemo(
    () =>
      historySummary?.allow_mock_provider === false
        ? PROVIDER_OPTIONS.filter((opt) => opt.value !== 'mock')
        : PROVIDER_OPTIONS,
    [historySummary],
  )

  const isActiveJobRunning =
    activeJob?.status === 'queued' || activeJob?.status === 'processing'

  const canSubmit =
    Boolean(selectedPhoto) &&
    Boolean(selectedGarment) &&
    !garmentNotReady &&
    !framingIncompatible &&
    !isSubmitting

  const handlePhotoUploaded = (newPhoto) => {
    setPhotos((prev) => [newPhoto, ...prev.filter((p) => p.id !== newPhoto.id)])
    setSelectedPhotoId(newPhoto.id)
    setShowPhotoUpload(false)
    setSubmitError(null)
  }

  const handleGarmentUploaded = (newGarment) => {
    setGarments((prev) => [newGarment, ...prev.filter((g) => g.id !== newGarment.id)])
    setSelectedGarmentId(newGarment.id)
    if (newGarment?.tryon_region) {
      setSelectedRegion(newGarment.tryon_region)
    }
    setGarmentPhotoType(newGarment?.garment_photo_type || 'auto')
    setShowGarmentUpload(false)
    setSubmitError(null)
  }

  const handleProviderChange = (nextProvider) => {
    setProvider(nextProvider)
    const effective =
      nextProvider || historySummary?.default_provider || 'local_catvton'
    const pDefaults =
      historySummary?.provider_defaults?.[effective] ||
      CLIENT_PROVIDER_DEFAULTS[effective]
    if (pDefaults) {
      setNumSteps(pDefaults.num_inference_steps)
      setGuidanceScale(pDefaults.guidance_scale)
    }
  }

  const handleGenerate = async () => {
    if (!canSubmit || !token) return

    setIsSubmitting(true)
    setSubmitError(null)
    setPollingState({ pausedReason: '' })

    const preset =
      CANVAS_PRESETS.find((p) => p.id === canvasPreset) || CANVAS_PRESETS[0]

    const payload = {
      photo_id: selectedPhoto.id,
      garment_id: selectedGarment.id,
      tryon_region: selectedRegion,
      width: preset.width,
      height: preset.height,
      num_inference_steps: Number(numSteps),
      guidance_scale: Number(guidanceScale),
    }

    if (provider) {
      payload.provider = provider
    }
    if (garmentPhotoType) {
      payload.garment_photo_type = garmentPhotoType
    }
    if (seedInput.trim() !== '') {
      const parsedSeed = Number.parseInt(seedInput.trim(), 10)
      if (!Number.isNaN(parsedSeed)) {
        payload.seed = parsedSeed
      }
    }

    try {
      const res = await submitTryOnJob(token, payload)
      const createdJob = res?.data?.job
      if (createdJob) {
        setActiveJob(createdJob)
        setHistory((prev) => [createdJob, ...prev.filter((j) => j.id !== createdJob.id)])
        setPollTrigger((n) => n + 1)
        scrollResultIntoView()
      }
    } catch (error) {
      setSubmitError(mapSubmitError(error))
    } finally {
      setIsSubmitting(false)
    }
  }

  const handleDownloadResult = async (job) => {
    if (!token || !job?.result_url || isDownloading) return
    setIsDownloading(true)
    try {
      await downloadProtectedAsset(
        token,
        job.result_url,
        `wearify-tryon-${job.id.slice(0, 8)}.png`,
      )
    } catch (error) {
      setSubmitError(mapSubmitError(error))
    } finally {
      setIsDownloading(false)
    }
  }

  const handleInspectHistoryJob = (job) => {
    setActiveJob(job)
    setSubmitError(null)
    setPollingState({ pausedReason: '' })
    if (job.photo_id && photos.some((p) => p.id === job.photo_id)) {
      setSelectedPhotoId(job.photo_id)
    }
    if (job.garment_id && garments.some((g) => g.id === job.garment_id)) {
      setSelectedGarmentId(job.garment_id)
    }
    if (job.tryon_region) {
      setSelectedRegion(job.tryon_region)
    }
    scrollResultIntoView()
  }

  const handleDeleteJob = async (jobId) => {
    if (!token || deletingId) return
    setDeletingId(jobId)
    try {
      await deleteTryOnJob(token, jobId)
      setConfirmDeleteId(null)
      setHistory((prev) => prev.filter((item) => item.id !== jobId))
      if (activeJob?.id === jobId) {
        setActiveJob(null)
      }
    } catch (error) {
      setSubmitError(mapSubmitError(error))
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <section className="min-h-[calc(100vh-12rem)] bg-surface-subtle">
      {/* Midnight Charcoal Studio Header */}
      <div className="border-b border-midnight-border bg-[#0F172A] text-white">
        <div className="mx-auto flex max-w-7xl flex-col justify-between gap-6 px-5 py-10 sm:px-8 lg:flex-row lg:items-center lg:px-12">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-teal-400/30 bg-[#0F766E]/25 px-3 py-1">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              <span className="text-xs font-medium tracking-wide text-teal-200">
                Wearify Virtual Fitting Studio
              </span>
            </div>
            <h1 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              See Yourself in Anything
            </h1>
            <p className="mt-2 max-w-2xl text-sm text-slate-300">
              Pair one of your saved photographs with a piece from your garment
              wardrobe and synthesize a tailored virtual try-on preview.
            </p>
          </div>

          <div className="flex flex-wrap gap-3">
            <Link
              to="/profile"
              className="inline-flex items-center justify-center rounded-lg border border-slate-700 bg-slate-800/70 px-4 py-2.5 text-sm font-medium text-slate-200 transition-colors hover:border-[#0F766E] hover:text-white"
            >
              Manage Photos
            </Link>
            <Link
              to="/garments"
              className="inline-flex items-center justify-center rounded-lg border border-slate-700 bg-slate-800/70 px-4 py-2.5 text-sm font-medium text-slate-200 transition-colors hover:border-[#0F766E] hover:text-white"
            >
              Manage Garments
            </Link>
          </div>
        </div>
      </div>

      <div className="mx-auto max-w-7xl space-y-10 px-5 py-10 sm:px-8 lg:px-12">
        {workspaceError && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-200 bg-red-50 px-5 py-3.5 text-sm text-red-800"
          >
            <span>{workspaceError}</span>
            <button
              type="button"
              onClick={loadWorkspace}
              className="rounded-lg bg-[#0F172A] px-3 py-1.5 text-xs font-semibold text-white"
            >
              Retry
            </button>
          </div>
        )}

        {isLoadingWorkspace ? (
          <div className="flex min-h-72 items-center justify-center rounded-2xl border border-border-light bg-surface text-sm text-muted">
            <span className="mr-3 h-5 w-5 animate-spin rounded-full border-2 border-[#0F766E] border-t-transparent" />
            Loading your personal studio...
          </div>
        ) : (
          <div className="grid grid-cols-1 items-start gap-8 lg:grid-cols-12">
            {/* Left Selection & Generation Column */}
            <div className="space-y-8 lg:col-span-7">
              {/* Step 1: Person Photo Selector */}
              <div className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-7">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border-light pb-4">
                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#0F766E]">
                      Step 1
                    </p>
                    <h2 className="mt-0.5 font-display text-lg font-semibold text-[#0F172A]">
                      Choose Your Photograph
                    </h2>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowPhotoUpload((prev) => !prev)}
                    className="rounded-lg border border-border-light bg-surface-subtle px-3.5 py-2 text-xs font-semibold text-[#0F172A] transition-colors hover:border-[#0F766E] hover:text-[#0F766E]"
                  >
                    {showPhotoUpload ? 'Close Uploader' : '+ Upload New Photo'}
                  </button>
                </div>

                {showPhotoUpload && (
                  <div className="mt-5">
                    <PhotoUploadPanel
                      onUploaded={handlePhotoUploaded}
                      photoCount={photos.length}
                      maxPhotos={photoSummary.max_photos ?? 12}
                    />
                  </div>
                )}

                {photos.length === 0 ? (
                  <div className="mt-5 rounded-xl border border-dashed border-border-light bg-surface-subtle px-6 py-10 text-center">
                    <p className="font-display text-sm font-semibold text-[#0F172A]">
                      No saved photographs yet
                    </p>
                    <p className="mt-1 text-xs text-muted">
                      Upload a front-facing full-body photo using the button above or in Profile.
                    </p>
                  </div>
                ) : (
                  <>
                    <div className="mt-5 grid grid-cols-2 gap-3.5 sm:grid-cols-3">
                      {photos.map((photo) => {
                        const isSelected = photo.id === selectedPhotoId
                        return (
                          <button
                            key={photo.id}
                            type="button"
                            onClick={() => {
                              setSelectedPhotoId(photo.id)
                              setSubmitError(null)
                            }}
                            aria-pressed={isSelected}
                            className={`group flex flex-col overflow-hidden rounded-xl border text-left transition-all duration-200 ${
                              isSelected
                                ? 'border-[#0F766E] ring-2 ring-[#0F766E]/25'
                                : 'border-border-light hover:border-slate-400'
                            }`}
                          >
                            <div className="relative aspect-[3/4] w-full overflow-hidden bg-surface-subtle">
                              <AuthenticatedImage
                                src={photo.image_url}
                                alt={
                                  PHOTO_CATEGORY_LABELS[photo.category] ||
                                  'Saved try-on photo'
                                }
                                className="h-full w-full object-cover object-top transition-transform duration-300 group-hover:scale-[1.02]"
                              />
                              <div className="absolute top-2 left-2 flex flex-wrap gap-1">
                                {photo.is_primary && (
                                  <span className="rounded-full bg-[#0F172A]/90 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                                    Primary
                                  </span>
                                )}
                              </div>
                              {isSelected && (
                                <span className="absolute right-2 bottom-2 rounded-full bg-[#0F766E] px-2.5 py-0.5 text-[10px] font-semibold text-white">
                                  Selected
                                </span>
                              )}
                            </div>

                            <div className="bg-surface px-3 py-2.5">
                              <p className="truncate text-xs font-semibold text-[#0F172A]">
                                {PHOTO_CATEGORY_LABELS[photo.category] || photo.category}
                              </p>
                              <p className="mt-0.5 text-[11px] text-muted tabular-nums">
                                {photo.width} × {photo.height}px
                              </p>
                            </div>
                          </button>
                        )
                      })}
                    </div>

                    {selectedPhoto && (
                      <div className="mt-5 flex flex-col gap-4 rounded-xl border border-border-light bg-surface-subtle/70 p-4 sm:flex-row sm:items-center">
                        <div className="h-24 w-18 shrink-0 overflow-hidden rounded-lg border border-border-light bg-surface">
                          <AuthenticatedImage
                            src={selectedPhoto.image_url}
                            alt="Active model selection"
                            className="h-full w-full object-cover object-top"
                          />
                        </div>
                        <div className="min-w-0 flex-1 text-xs">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-semibold text-[#0F172A]">
                              Active Photo:{' '}
                              {PHOTO_CATEGORY_LABELS[selectedPhoto.category] ||
                                selectedPhoto.category}
                            </span>
                            <span
                              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                selectedPhoto.validation_status === 'passed'
                                  ? 'bg-emerald-100 text-emerald-900'
                                  : 'bg-amber-100 text-amber-900'
                              }`}
                            >
                              {selectedPhoto.validation_status === 'passed'
                                ? 'Optimal Framing'
                                : 'Quality Tips Available'}
                            </span>
                          </div>
                          <p className="mt-1 text-muted tabular-nums">
                            Resolution: {selectedPhoto.width} × {selectedPhoto.height}px · Pose:{' '}
                            {selectedPhoto.preprocessing_metadata?.pose_analysis
                              ?.framing_classification || 'Analyzed'}
                          </p>
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>

              {/* Step 2: Garment Selector */}
              <div className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-7">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border-light pb-4">
                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#0F766E]">
                      Step 2
                    </p>
                    <h2 className="mt-0.5 font-display text-lg font-semibold text-[#0F172A]">
                      Select Clothing Item
                    </h2>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowGarmentUpload((prev) => !prev)}
                    className="rounded-lg border border-border-light bg-surface-subtle px-3.5 py-2 text-xs font-semibold text-[#0F172A] transition-colors hover:border-[#0F766E] hover:text-[#0F766E]"
                  >
                    {showGarmentUpload ? 'Close Uploader' : '+ Upload Garment'}
                  </button>
                </div>

                {showGarmentUpload && (
                  <div className="mt-5">
                    <GarmentUploadPanel
                      onUploaded={handleGarmentUploaded}
                      garmentCount={garments.length}
                      maxGarments={garmentSummary.max_garments ?? 24}
                    />
                  </div>
                )}

                <div className="mt-4 flex flex-wrap gap-2">
                  {GARMENT_FILTERS.map((tab) => {
                    const active = garmentCategoryFilter === tab.value
                    return (
                      <button
                        key={tab.label}
                        type="button"
                        onClick={() => setGarmentCategoryFilter(tab.value)}
                        className={`rounded-lg border px-3 py-1 text-xs font-medium transition-colors ${
                          active
                            ? 'border-[#0F172A] bg-[#0F172A] text-white'
                            : 'border-border-light bg-surface text-muted hover:text-[#0F172A]'
                        }`}
                      >
                        {tab.label}
                      </button>
                    )
                  })}
                </div>

                {visibleGarments.length === 0 ? (
                  <div className="mt-5 rounded-xl border border-dashed border-border-light bg-surface-subtle px-6 py-10 text-center">
                    <p className="font-display text-sm font-semibold text-[#0F172A]">
                      {garmentCategoryFilter
                        ? 'No garments in this category'
                        : 'Your wardrobe has no garments yet'}
                    </p>
                    <p className="mt-1 text-xs text-muted">
                      Upload a T-shirt, shirt, trouser, jean, dress, or jacket to start.
                    </p>
                  </div>
                ) : (
                  <>
                    <div className="mt-5 grid grid-cols-2 gap-3.5 sm:grid-cols-3">
                      {visibleGarments.map((garment) => {
                        const isSelected = garment.id === selectedGarmentId
                        const isReady = garment.processing_status === 'completed'
                        const colors = garment.segmentation_metadata?.dominant_colors || []

                        return (
                          <button
                            key={garment.id}
                            type="button"
                            disabled={!isReady}
                            onClick={() => {
                              setSelectedGarmentId(garment.id)
                              if (garment.tryon_region) {
                                setSelectedRegion(garment.tryon_region)
                              }
                              setGarmentPhotoType(garment.garment_photo_type || 'auto')
                              setSubmitError(null)
                            }}
                            aria-pressed={isSelected}
                            className={`group flex flex-col overflow-hidden rounded-xl border text-left transition-all duration-200 disabled:cursor-not-allowed disabled:opacity-55 ${
                              isSelected
                                ? 'border-[#0F766E] ring-2 ring-[#0F766E]/25'
                                : 'border-border-light hover:border-slate-400'
                            }`}
                          >
                            <div className="relative aspect-[3/4] w-full overflow-hidden bg-surface-subtle p-2.5">
                              <AuthenticatedImage
                                src={garment.thumbnail_url || garment.image_url}
                                alt={garment.name}
                                className="h-full w-full object-contain transition-transform duration-300 group-hover:scale-[1.03]"
                              />
                              <span className="absolute top-2 left-2 rounded-full bg-[#0F172A]/90 px-2 py-0.5 text-[10px] font-semibold text-white">
                                {garment.category_label}
                              </span>
                              {!isReady ? (
                                <span className="absolute right-2 bottom-2 rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-900">
                                  {garment.processing_status}
                                </span>
                              ) : (
                                isSelected && (
                                  <span className="absolute right-2 bottom-2 rounded-full bg-[#0F766E] px-2.5 py-0.5 text-[10px] font-semibold text-white">
                                    Selected
                                  </span>
                                )
                              )}
                            </div>

                            <div className="bg-surface px-3 py-2.5">
                              <p className="truncate text-xs font-semibold text-[#0F172A]">
                                {garment.name}
                              </p>
                              <div className="mt-1 flex items-center justify-between gap-2">
                                <span className="text-[11px] text-muted">
                                  {REGION_LABELS[garment.tryon_region] || garment.tryon_region}
                                </span>
                                {colors.length > 0 && (
                                  <span className="flex items-center gap-1">
                                    {colors.slice(0, 3).map((hex) => (
                                      <span
                                        key={hex}
                                        className="h-2.5 w-2.5 rounded-full border border-black/15"
                                        style={{ backgroundColor: hex }}
                                      />
                                    ))}
                                  </span>
                                )}
                              </div>
                            </div>
                          </button>
                        )
                      })}
                    </div>

                    {selectedGarment && (
                      <div className="mt-5 flex flex-col gap-4 rounded-xl border border-border-light bg-surface-subtle/70 p-4 sm:flex-row sm:items-center">
                        <div className="h-24 w-18 shrink-0 overflow-hidden rounded-lg border border-border-light bg-surface p-1.5">
                          <AuthenticatedImage
                            src={selectedGarment.segmented_url || selectedGarment.image_url}
                            alt={selectedGarment.name}
                            className="h-full w-full object-contain"
                          />
                        </div>
                        <div className="min-w-0 flex-1 text-xs">
                          <p className="truncate font-semibold text-[#0F172A]">
                            {selectedGarment.name}
                          </p>
                          <p className="mt-1 text-muted tabular-nums">
                            Category: {selectedGarment.category_label} · Region:{' '}
                            {REGION_LABELS[selectedGarment.tryon_region] ||
                              selectedGarment.tryon_region}{' '}
                            · {selectedGarment.width} × {selectedGarment.height}px
                          </p>
                          <p className="mt-1 text-[11px] text-muted">
                            Processing Status:{' '}
                            <span className="font-semibold text-[#0F766E]">
                              {selectedGarment.processing_status}
                            </span>
                          </p>
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>

              {/* Step 3: Generation Parameters & Action */}
              <div className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-7">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#0F766E]">
                      Step 3
                    </p>
                    <h2 className="mt-0.5 font-display text-lg font-semibold text-[#0F172A]">
                      Synthesize Virtual Try-On
                    </h2>
                  </div>

                  <button
                    type="button"
                    onClick={() => setShowAdvanced((prev) => !prev)}
                    className="text-xs font-semibold text-muted underline-offset-4 hover:text-[#0F172A] hover:underline"
                  >
                    {showAdvanced ? 'Hide Inference Settings' : 'Inference Settings'}
                  </button>
                </div>

                {/* Target Category & Generation Quality Selectors */}
                <div className="mt-5 grid grid-cols-1 gap-5 sm:grid-cols-2">
                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                      Garment Target Region
                    </p>
                    <div className="mt-2 grid grid-cols-3 gap-2">
                      {REGION_OPTIONS.map((opt) => {
                        const active = selectedRegion === opt.value
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            onClick={() => {
                              setSelectedRegion(opt.value)
                              setSubmitError(null)
                            }}
                            aria-pressed={active}
                            className={`rounded-lg border px-2.5 py-2 text-xs font-semibold transition-colors ${
                              active
                                ? 'border-[#0F766E] bg-[#0F766E]/10 text-[#0F766E]'
                                : 'border-border-light bg-surface-subtle text-muted hover:text-[#0F172A]'
                            }`}
                          >
                            {opt.label}
                          </button>
                        )
                      })}
                    </div>
                  </div>

                  <div>
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                      Generation Quality
                    </p>
                    <div className="mt-2 grid grid-cols-3 gap-2">
                      {QUALITY_PRESETS.map((preset) => {
                        const active = numSteps === preset.steps
                        return (
                          <button
                            key={preset.id}
                            type="button"
                            onClick={() => setNumSteps(preset.steps)}
                            aria-pressed={active}
                            className={`flex flex-col items-start rounded-lg border px-2.5 py-2 text-left transition-colors ${
                              active
                                ? 'border-[#0F172A] bg-[#0F172A] text-white'
                                : 'border-border-light bg-surface-subtle text-[#0F172A] hover:border-slate-400'
                            }`}
                          >
                            <span className="text-xs font-semibold">
                              {preset.label}
                            </span>
                            <span
                              className={`mt-0.5 text-[10px] ${
                                active ? 'text-emerald-300' : 'text-muted'
                              }`}
                            >
                              {preset.steps} steps
                            </span>
                          </button>
                        )
                      })}
                    </div>
                  </div>
                </div>

                {framingIncompatible && (
                  <div
                    role="alert"
                    className="mt-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900"
                  >
                    <p className="font-semibold">Photo &amp; Garment Mismatch</p>
                    <p className="mt-1">
                      The selected photograph captures only your upper body, while{' '}
                      <span className="font-medium">{REGION_LABELS[selectedRegion]}</span>{' '}
                      requires full-body framing. Choose a full-body photograph to try on trousers, jeans, or dresses.
                    </p>
                  </div>
                )}

                {garmentNotReady && (
                  <div
                    role="alert"
                    className="mt-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900"
                  >
                    This garment is currently <span className="font-semibold">{selectedGarment.processing_status}</span> and cannot be used until processing completes.
                  </div>
                )}

                {showAdvanced && (
                  <div className="mt-5 grid grid-cols-1 gap-4 rounded-xl border border-border-light bg-surface-subtle/60 p-4 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="tryon-provider-select"
                        className="block text-[11px] font-semibold uppercase tracking-wider text-muted"
                      >
                        Inference Engine
                      </label>
                      <select
                        id="tryon-provider-select"
                        value={provider}
                        onChange={(e) => handleProviderChange(e.target.value)}
                        className="mt-1.5 w-full rounded-lg border border-border-light bg-surface px-3 py-2 text-xs text-[#0F172A] focus:border-[#0F766E] focus:outline-none"
                      >
                        {availableProviders.map((opt) => (
                          <option key={opt.label} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label
                        htmlFor="tryon-canvas-select"
                        className="block text-[11px] font-semibold uppercase tracking-wider text-muted"
                      >
                        Output Resolution
                      </label>
                      <select
                        id="tryon-canvas-select"
                        value={canvasPreset}
                        onChange={(e) => setCanvasPreset(e.target.value)}
                        className="mt-1.5 w-full rounded-lg border border-border-light bg-surface px-3 py-2 text-xs text-[#0F172A] focus:border-[#0F766E] focus:outline-none"
                      >
                        {CANVAS_PRESETS.map((preset) => (
                          <option key={preset.id} value={preset.id}>
                            {preset.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <label
                          htmlFor="tryon-steps-input"
                          className="block text-[11px] font-semibold uppercase tracking-wider text-muted"
                        >
                          Denoising Steps ({numSteps})
                        </label>
                        <div className="flex gap-1">
                          {[
                            { steps: 14, label: '14 Draft' },
                            { steps: 20, label: '20 Balanced' },
                            { steps: 28, label: '28 Detail' },
                          ].map((opt) => (
                            <button
                              key={opt.steps}
                              type="button"
                              onClick={() => setNumSteps(opt.steps)}
                              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold transition-colors ${
                                numSteps === opt.steps
                                  ? 'bg-[#0F172A] text-white'
                                  : 'bg-surface text-muted hover:text-[#0F172A]'
                              }`}
                            >
                              {opt.label}
                            </button>
                          ))}
                        </div>
                      </div>
                      <input
                        id="tryon-steps-input"
                        type="range"
                        min={1}
                        max={60}
                        value={numSteps}
                        onChange={(e) => setNumSteps(Number(e.target.value))}
                        className="mt-2.5 w-full accent-[#0F766E]"
                      />
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <label
                          htmlFor="tryon-guidance-input"
                          className="block text-[11px] font-semibold uppercase tracking-wider text-muted"
                        >
                          Guidance
                        </label>
                        <input
                          id="tryon-guidance-input"
                          type="number"
                          min={1.0}
                          max={15.0}
                          step={0.5}
                          value={guidanceScale}
                          onChange={(e) => setGuidanceScale(Number(e.target.value))}
                          className="mt-1.5 w-full rounded-lg border border-border-light bg-surface px-3 py-1.5 text-xs text-[#0F172A] focus:border-[#0F766E] focus:outline-none"
                        />
                      </div>

                      <div>
                        <label
                          htmlFor="tryon-seed-input"
                          className="block text-[11px] font-semibold uppercase tracking-wider text-muted"
                        >
                          Seed (Optional)
                        </label>
                        <input
                          id="tryon-seed-input"
                          type="number"
                          min={0}
                          placeholder="Random"
                          value={seedInput}
                          onChange={(e) => setSeedInput(e.target.value)}
                          className="mt-1.5 w-full rounded-lg border border-border-light bg-surface px-3 py-1.5 text-xs text-[#0F172A] focus:border-[#0F766E] focus:outline-none"
                        />
                      </div>
                    </div>

                    <div className="sm:col-span-2">
                      <label
                        htmlFor="tryon-garment-photo-type"
                        className="block text-[11px] font-semibold uppercase tracking-wider text-muted"
                      >
                        Garment Input Mode (FASHN)
                      </label>
                      <div
                        id="tryon-garment-photo-type"
                        className="mt-1.5 grid grid-cols-3 gap-2"
                      >
                        {GARMENT_PHOTO_TYPE_OPTIONS.map((opt) => (
                          <button
                            key={opt.value}
                            type="button"
                            onClick={() => setGarmentPhotoType(opt.value)}
                            className={`rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                              garmentPhotoType === opt.value
                                ? 'border-[#0F172A] bg-[#0F172A] text-white'
                                : 'border-border-light bg-surface text-[#0F172A] hover:border-slate-400'
                            }`}
                          >
                            {opt.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                <div className="mt-6 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <p className="text-xs text-muted">
                    {isActiveJobRunning
                      ? 'An active try-on job is running; submitting another will queue it sequentially.'
                      : 'Jobs run asynchronously in your private workspace.'}
                  </p>
                  <button
                    type="button"
                    onClick={handleGenerate}
                    disabled={!canSubmit}
                    className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-[#0F766E] px-6 py-3 text-sm font-semibold text-white transition-colors hover:bg-[#115E59] disabled:cursor-not-allowed disabled:bg-neutral-300 disabled:text-neutral-600"
                  >
                    {isSubmitting ? 'Submitting...' : 'Generate Try-On Look'}
                  </button>
                </div>
              </div>
            </div>

            {/* Right Fitting Mirror Column */}
            <div
              ref={resultPanelRef}
              className="scroll-mt-24 lg:col-span-5 lg:sticky lg:top-24"
            >
              <TryOnResultPanel
                key={activeJob?.id || 'mirror-empty'}
                activeJob={activeJob}
                selectedPhoto={selectedPhoto}
                selectedGarment={selectedGarment}
                isSubmitting={isSubmitting}
                submitError={submitError}
                pollingState={pollingState}
                onRetryPoll={() => {
                  setPollingState({ pausedReason: '' })
                  setPollTrigger((n) => n + 1)
                }}
                onDownloadResult={handleDownloadResult}
                onRecoverSession={async () => {
                  await logout()
                  navigate('/login', { replace: true })
                }}
                isDownloading={isDownloading}
              />
            </div>
          </div>
        )}

        {/* Try-On History Gallery */}
        <div className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-7">
          <div className="flex flex-col justify-between gap-4 border-b border-border-light pb-5 sm:flex-row sm:items-center">
            <div>
              <h2 className="font-display text-lg font-semibold text-[#0F172A]">
                Recent Try-On History
              </h2>
              <p className="mt-1 text-sm text-muted">
                Review previously generated looks, monitor queued jobs, or download outputs.
              </p>
            </div>

            <div className="flex flex-wrap gap-2">
              {HISTORY_FILTERS.map((tab) => {
                const active = historyFilter === tab.value
                return (
                  <button
                    key={tab.label}
                    type="button"
                    onClick={() => setHistoryFilter(tab.value)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                      active
                        ? 'border-[#0F172A] bg-[#0F172A] text-white'
                        : 'border-border-light bg-surface text-muted hover:text-[#0F172A]'
                    }`}
                  >
                    {tab.label}
                  </button>
                )
              })}
            </div>
          </div>

          {visibleHistory.length === 0 ? (
            <div className="mt-6 rounded-xl border border-dashed border-border-light bg-surface-subtle/60 px-6 py-12 text-center">
              <p className="font-display text-sm font-semibold text-[#0F172A]">
                No try-on sessions {historyFilter ? `with status "${historyFilter}"` : 'yet'}
              </p>
              <p className="mt-1 text-xs text-muted">
                Your generated outfits and synthesis history will appear here once submitted.
              </p>
            </div>
          ) : (
            <div className="mt-6 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
              {visibleHistory.map((item) => {
                const isItemActive =
                  item.status === 'queued' || item.status === 'processing'
                const isConfirming = confirmDeleteId === item.id
                const isBusy = deletingId === item.id

                return (
                  <article
                    key={item.id}
                    className={`flex flex-col overflow-hidden rounded-xl border bg-surface transition-all ${
                      activeJob?.id === item.id
                        ? 'border-[#0F766E] ring-1 ring-[#0F766E]/30'
                        : 'border-border-light'
                    }`}
                  >
                    <div className="relative aspect-[3/4] overflow-hidden bg-surface-subtle">
                      {item.status === 'completed' && item.result_url ? (
                        <AuthenticatedImage
                          src={item.result_url}
                          alt="Completed virtual try-on result"
                          className="h-full w-full object-cover object-top"
                        />
                      ) : (
                        <div className="flex h-full flex-col items-center justify-center px-4 text-center text-xs text-muted">
                          {isItemActive ? (
                            <>
                              <span className="mb-2 h-5 w-5 animate-spin rounded-full border-2 border-[#0F766E] border-t-transparent" />
                              <span className="font-semibold text-[#0F172A]">
                                {item.progress ?? 0}%
                              </span>
                            </>
                          ) : (
                            <span className="font-medium text-red-700">
                              {item.error_code || 'Failed'}
                            </span>
                          )}
                        </div>
                      )}

                      <span
                        className={`absolute top-2.5 left-2.5 rounded-full px-2.5 py-0.5 text-[10px] font-semibold capitalize ${
                          item.status === 'completed'
                            ? 'bg-emerald-500/90 text-[#0F172A]'
                            : item.status === 'failed'
                              ? 'bg-red-100 text-red-900'
                              : 'bg-[#0F172A]/90 text-white'
                        }`}
                      >
                        {item.status}
                      </span>
                    </div>

                    <div className="flex flex-1 flex-col justify-between p-4 text-xs">
                      <div>
                        {(item.person_image_url || item.garment_image_url) && (
                          <div className="mb-3 flex items-center gap-2 rounded-lg border border-border-light bg-surface-subtle/70 p-1.5">
                            {item.person_image_url && (
                              <div
                                className="h-10 w-8 shrink-0 overflow-hidden rounded border border-border-light bg-surface"
                                title="Original person photograph"
                              >
                                <AuthenticatedImage
                                  src={item.person_image_url}
                                  alt="Original person input"
                                  className="h-full w-full object-cover object-top"
                                />
                              </div>
                            )}
                            <span className="text-[10px] font-semibold text-muted">+</span>
                            {item.garment_image_url && (
                              <div
                                className="h-10 w-8 shrink-0 overflow-hidden rounded border border-border-light bg-surface p-0.5"
                                title={item.garment_name || 'Original garment image'}
                              >
                                <AuthenticatedImage
                                  src={item.garment_image_url}
                                  alt={item.garment_name || 'Original garment input'}
                                  className="h-full w-full object-contain"
                                />
                              </div>
                            )}
                            <span className="ml-auto truncate text-[10px] text-muted">
                              Inputs
                            </span>
                          </div>
                        )}
                        <div className="flex items-center justify-between gap-2">
                          <p className="truncate font-semibold text-[#0F172A]">
                            {item.garment_name ||
                              REGION_LABELS[item.tryon_region] ||
                              item.tryon_region}
                          </p>
                          <span className="shrink-0 font-mono text-[10px] text-muted">
                            #{item.id.slice(0, 6)}
                          </span>
                        </div>
                        <p className="mt-1 text-[11px] text-muted">
                          {REGION_LABELS[item.tryon_region] || item.tryon_region} ·{' '}
                          {resolveQualityLabel(item)}
                        </p>
                        <p className="mt-1 text-[11px] text-muted tabular-nums">
                          {formatShortDate(item.created_at)} · {item.width} × {item.height}
                        </p>
                      </div>

                      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-border-light pt-3">
                        <div className="flex items-center gap-3">
                          <button
                            type="button"
                            onClick={() => handleInspectHistoryJob(item)}
                            className="font-semibold text-[#0F766E] hover:text-[#115E59]"
                          >
                            View in Studio
                          </button>
                          {item.status === 'completed' && item.result_url && (
                            <button
                              type="button"
                              onClick={() => handleDownloadResult(item)}
                              disabled={isDownloading}
                              className="font-medium text-[#0F172A] hover:text-[#0F766E] disabled:opacity-50"
                            >
                              Download
                            </button>
                          )}
                        </div>

                        {!isItemActive && (
                          isConfirming ? (
                            <div className="flex items-center gap-2">
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleDeleteJob(item.id)}
                                className="font-semibold text-red-700 hover:underline disabled:opacity-50"
                              >
                                {isBusy ? '...' : 'Confirm'}
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="text-muted hover:text-[#0F172A]"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(item.id)}
                              className="text-muted hover:text-red-700"
                            >
                              Delete
                            </button>
                          )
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
    </section>
  )
}
