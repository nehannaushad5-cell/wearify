import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import AuthenticatedImage from '../components/AuthenticatedImage'
import { useAuth } from '../hooks/useAuth'
import { fetchGarments, fetchProfile, fetchTryOnHistory } from '../services/api'

export default function DashboardPage() {
  const { user, token, updateUser } = useAuth()
  const [photoSummary, setPhotoSummary] = useState(null)
  const [garmentSummary, setGarmentSummary] = useState(null)
  const [recentJobs, setRecentJobs] = useState([])
  const [isLoadingSummary, setIsLoadingSummary] = useState(() => Boolean(token))

  useEffect(() => {
    if (!token) {
      return undefined
    }

    let active = true
    Promise.all([
      fetchProfile(token),
      fetchGarments(token),
      fetchTryOnHistory(token, { limit: 3 }),
    ])
      .then(([profileRes, garmentRes, historyRes]) => {
        if (!active) return
        if (profileRes?.data?.user) {
          updateUser(profileRes.data.user)
        }
        if (profileRes?.data?.photo_summary) {
          setPhotoSummary(profileRes.data.photo_summary)
        }
        if (garmentRes?.data?.garment_summary) {
          setGarmentSummary(garmentRes.data.garment_summary)
        }
        if (historyRes?.data?.jobs) {
          setRecentJobs(historyRes.data.jobs)
        }
      })
      .catch(() => {
        // Keep dashboard resilient if profile summary call encounters transient error
      })
      .finally(() => {
        if (active) setIsLoadingSummary(false)
      })

    return () => {
      active = false
    }
  }, [token, updateUser])

  const primaryPhoto = photoSummary?.primary_photo || null
  const counts = photoSummary?.counts_by_category || {}

  return (
    <section className="min-h-[calc(100vh-12rem)] bg-surface-subtle">
      {/* Header banner */}
      <div className="border-b border-midnight-border bg-midnight text-white">
        <div className="mx-auto flex max-w-7xl flex-col justify-between gap-6 px-5 py-12 sm:px-8 lg:flex-row lg:items-center lg:px-12">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              <span className="text-xs font-medium tracking-wide text-emerald-300">
                Wearify Member Workspace
              </span>
            </div>

            <h1 className="mt-4 font-display text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              Welcome back, {user?.username}
            </h1>
            <p className="mt-2 text-sm text-neutral-300">
              Signed in as <span className="font-medium text-white">{user?.email}</span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <Link
              to="/profile"
              className="inline-flex items-center justify-center rounded-lg border border-midnight-border bg-midnight-card px-5 py-3 text-sm font-medium text-neutral-200 transition-colors duration-200 hover:border-emerald-500/40 hover:text-white"
            >
              Manage Profile &amp; Photos
            </Link>
            <Link
              to="/garments"
              className="inline-flex items-center justify-center rounded-lg border border-midnight-border bg-midnight-card px-5 py-3 text-sm font-medium text-neutral-200 transition-colors duration-200 hover:border-emerald-500/40 hover:text-white"
            >
              Manage Garments
            </Link>
            <Link
              to="/try-on"
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-500 px-6 py-3 text-sm font-semibold text-midnight transition-colors duration-200 hover:bg-emerald-400"
            >
              <span>Start Virtual Try-On</span>
              <span aria-hidden="true">→</span>
            </Link>
          </div>
        </div>
      </div>

      {/* Main dashboard cards */}
      <div className="mx-auto max-w-7xl px-5 py-12 sm:px-8 lg:px-12">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Primary Profile Photo Card */}
          <article className="rounded-2xl border border-border-light bg-surface p-7 shadow-xs lg:col-span-5">
            <div className="flex items-center justify-between gap-3">
              <h2 className="font-display text-lg font-semibold text-ink">
                Primary Try-On Photo
              </h2>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                  primaryPhoto
                    ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                    : 'border-border-light bg-surface-subtle text-muted'
                }`}
              >
                {primaryPhoto ? 'Ready' : 'Not set'}
              </span>
            </div>

            <p className="mt-2 text-sm text-muted">
              Your primary full-body photograph is used automatically as your base look for virtual try-on.
            </p>

            {isLoadingSummary ? (
              <div className="mt-6 flex aspect-[3/4] max-h-80 w-full items-center justify-center rounded-xl border border-border-light bg-surface-subtle">
                <span className="h-5 w-5 animate-spin rounded-full border-2 border-emerald-500 border-t-transparent" />
              </div>
            ) : primaryPhoto ? (
              <div className="mt-6 space-y-4">
                <div className="relative aspect-[3/4] max-h-80 w-full overflow-hidden rounded-xl border border-emerald-500/40 bg-surface-subtle">
                  <AuthenticatedImage
                    src={primaryPhoto.image_url}
                    alt="Primary full-body try-on photograph"
                    className="h-full w-full object-cover object-top"
                  />
                  <span className="absolute top-3 left-3 inline-flex items-center gap-1.5 rounded-full bg-midnight/90 px-2.5 py-1 text-[11px] font-medium text-emerald-300">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                    Primary Full-Body
                  </span>
                </div>
                <div className="flex items-center justify-between gap-3">
                  <span className="text-xs text-muted tabular-nums">
                    {primaryPhoto.width} × {primaryPhoto.height}px
                  </span>
                  <Link
                    to="/profile"
                    className="text-xs font-semibold text-ink underline decoration-emerald-500/60 underline-offset-4 hover:text-emerald-700"
                  >
                    Manage Saved Photos →
                  </Link>
                </div>
              </div>
            ) : (
              <div className="mt-6 flex aspect-[3/4] max-h-80 w-full flex-col items-center justify-center rounded-xl border border-dashed border-border-light bg-surface-subtle px-6 text-center">
                <span className="flex h-12 w-12 items-center justify-center rounded-full border border-emerald-500/25 bg-emerald-500/10 text-emerald-700">
                  <svg className="h-6 w-6" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6">
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      d="M15.75 6a3.75 3.75 0 11-7.5 0 3.75 3.75 0 017.5 0zM4.5 20.118a7.5 7.5 0 0115 0A17.933 17.933 0 0112 21.75c-2.676 0-5.216-.584-7.5-1.632z"
                    />
                  </svg>
                </span>
                <p className="mt-4 text-sm font-medium text-ink">
                  No primary full-body photo yet
                </p>
                <p className="mt-1.5 max-w-xs text-xs leading-relaxed text-muted">
                  Upload a well-lit front-facing photo in your profile to get ready for AI virtual try-on.
                </p>
                <Link
                  to="/profile"
                  className="mt-5 inline-flex items-center justify-center rounded-lg bg-midnight px-4 py-2 text-xs font-semibold text-white transition-colors duration-200 hover:bg-neutral-800"
                >
                  Upload Photo
                </Link>
              </div>
            )}
          </article>

          {/* Saved Photos Summary & Recent Try-On Activity */}
          <article className="flex flex-col justify-between gap-6 rounded-2xl border border-border-light bg-surface p-7 shadow-xs lg:col-span-7">
            <div>
              <div className="flex items-center justify-between gap-3">
                <h2 className="font-display text-lg font-semibold text-ink">
                  Photo Library &amp; Recent Activity
                </h2>
                <Link
                  to="/profile"
                  className="text-xs font-semibold text-emerald-700 hover:text-emerald-800"
                >
                  Open Photo Gallery →
                </Link>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-xl border border-border-light bg-surface-subtle/60 p-3.5">
                  <p className="text-[11px] font-medium text-muted">Full-Body Front</p>
                  <p className="mt-1 font-display text-xl font-semibold text-ink tabular-nums">
                    {counts.full_body_front ?? 0}
                  </p>
                </div>
                <div className="rounded-xl border border-border-light bg-surface-subtle/60 p-3.5">
                  <p className="text-[11px] font-medium text-muted">Side / Angled</p>
                  <p className="mt-1 font-display text-xl font-semibold text-ink tabular-nums">
                    {counts.side_angled ?? 0}
                  </p>
                </div>
                <div className="rounded-xl border border-border-light bg-surface-subtle/60 p-3.5">
                  <p className="text-[11px] font-medium text-muted">Upper-Body</p>
                  <p className="mt-1 font-display text-xl font-semibold text-ink tabular-nums">
                    {counts.upper_body ?? 0}
                  </p>
                </div>
                <Link
                  to="/garments"
                  className="rounded-xl border border-emerald-500/30 bg-emerald-500/8 p-3.5 transition-colors hover:border-emerald-500/60"
                >
                  <p className="text-[11px] font-medium text-emerald-800">Saved Garments</p>
                  <p className="mt-1 font-display text-xl font-semibold text-ink tabular-nums">
                    {garmentSummary?.total_count ?? 0}
                  </p>
                </Link>
              </div>

              {recentJobs.length > 0 ? (
                <div className="mt-6 space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="font-display text-sm font-semibold text-ink">
                      Recent Try-On Sessions
                    </h3>
                    <Link
                      to="/try-on"
                      className="text-xs font-semibold text-[#0F766E] hover:text-[#115E59]"
                    >
                      Open Studio →
                    </Link>
                  </div>
                  <div className="grid grid-cols-3 gap-3">
                    {recentJobs.map((job) => (
                      <Link
                        key={job.id}
                        to="/try-on"
                        className="group overflow-hidden rounded-xl border border-border-light bg-surface-subtle transition-colors hover:border-[#0F766E]"
                      >
                        <div className="aspect-[3/4] overflow-hidden bg-surface-subtle">
                          {job.status === 'completed' && job.result_url ? (
                            <AuthenticatedImage
                              src={job.result_url}
                              alt="Recent virtual try-on"
                              className="h-full w-full object-cover object-top"
                            />
                          ) : (
                            <div className="flex h-full items-center justify-center px-2 text-center text-[11px] font-medium capitalize text-muted">
                              {job.status}
                            </div>
                          )}
                        </div>
                      </Link>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="mt-6 flex min-h-56 flex-col items-center justify-center rounded-xl border border-border-light bg-surface-subtle/60 px-6 py-10 text-center">
                  <span className="flex h-12 w-12 items-center justify-center rounded-xl border border-border-light bg-surface text-ink">
                    <svg className="h-6 w-6" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6">
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        d="M9.813 15.904L9 18.75l-.813-2.846a4.5 4.5 0 00-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 003.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 003.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 00-3.09 3.09z"
                      />
                    </svg>
                  </span>
                  <h3 className="mt-4 font-display text-base font-semibold text-ink">
                    No virtual try-on sessions yet
                  </h3>
                  <p className="mt-1.5 max-w-md text-xs leading-relaxed text-muted">
                    Select a saved full-body photograph and garment in the Try-On Studio to synthesize your first look.
                  </p>
                  <Link
                    to="/try-on"
                    className="mt-5 inline-flex items-center justify-center gap-2 rounded-lg bg-[#0F766E] px-4 py-2 text-xs font-semibold text-white transition-colors duration-200 hover:bg-[#115E59]"
                  >
                    <span>Open Try-On Studio</span>
                    <span aria-hidden="true">→</span>
                  </Link>
                </div>
              )}
            </div>
          </article>
        </div>
      </div>
    </section>
  )
}
