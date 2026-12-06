import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import AuthenticatedImage from '../components/AuthenticatedImage'
import PhotoUploadPanel from '../components/PhotoUploadPanel'
import ValidationReportCard from '../components/ValidationReportCard'
import { useAuth } from '../hooks/useAuth'
import {
  ApiError,
  deleteAvatar,
  deleteUserPhoto,
  fetchProfile,
  fetchUserPhotos,
  setPrimaryPhoto,
  updateProfile,
  uploadAvatar,
} from '../services/api'

const CATEGORY_LABELS = {
  full_body_front: 'Full-Body Front',
  side_angled: 'Side / Angled',
  upper_body: 'Upper-Body',
}

const FILTER_TABS = [
  { value: '', label: 'All' },
  { value: 'full_body_front', label: 'Full-Body Front' },
  { value: 'side_angled', label: 'Side / Angled' },
  { value: 'upper_body', label: 'Upper-Body' },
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

function getInitials(name) {
  if (!name) return 'W'
  return name
    .trim()
    .split(/\s+/)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() || '')
    .join('')
}

export default function ProfilePage() {
  const { user, token, updateUser } = useAuth()
  const avatarInputRef = useRef(null)

  const [photos, setPhotos] = useState([])
  const [photoSummary, setPhotoSummary] = useState({
    total_count: 0,
    max_photos: 12,
    counts_by_category: {},
    primary_photo: null,
  })
  const [activeFilter, setActiveFilter] = useState('')
  const [isLoading, setIsLoading] = useState(true)
  const [loadError, setLoadError] = useState('')

  // Profile editing state
  const [isEditingProfile, setIsEditingProfile] = useState(false)
  const [profileForm, setProfileForm] = useState({
    username: user?.username || '',
    email: user?.email || '',
    bio: user?.bio || '',
  })
  const [profileErrors, setProfileErrors] = useState({})
  const [profileFeedback, setProfileFeedback] = useState({ type: '', message: '' })
  const [isSavingProfile, setIsSavingProfile] = useState(false)

  // Avatar state
  const [isUpdatingAvatar, setIsUpdatingAvatar] = useState(false)
  const [avatarMessage, setAvatarMessage] = useState({ type: '', message: '' })

  // Photo gallery interaction state
  const [expandedReportId, setExpandedReportId] = useState(null)
  const [confirmDeleteId, setConfirmDeleteId] = useState(null)
  const [busyPhotoId, setBusyPhotoId] = useState(null)
  const [galleryBanner, setGalleryBanner] = useState({ type: '', message: '' })

  const refreshWorkspace = useCallback(async () => {
    if (!token) return
    try {
      const [profileRes, photosRes] = await Promise.all([
        fetchProfile(token),
        fetchUserPhotos(token),
      ])
      const loadedUser = profileRes?.data?.user
      if (loadedUser) {
        updateUser(loadedUser)
        setProfileForm({
          username: loadedUser.username || '',
          email: loadedUser.email || '',
          bio: loadedUser.bio || '',
        })
      }
      if (profileRes?.data?.photo_summary) {
        setPhotoSummary(profileRes.data.photo_summary)
      }
      setPhotos(photosRes?.data?.photos || [])
      setLoadError('')
    } catch (error) {
      setLoadError(
        error instanceof ApiError
          ? error.message
          : 'Could not load profile and photographs.',
      )
    } finally {
      setIsLoading(false)
    }
  }, [token, updateUser])

  useEffect(() => {
    if (!token) {
      return undefined
    }

    let active = true
    Promise.all([fetchProfile(token), fetchUserPhotos(token)])
      .then(([profileRes, photosRes]) => {
        if (!active) return
        const loadedUser = profileRes?.data?.user
        if (loadedUser) {
          updateUser(loadedUser)
          setProfileForm({
            username: loadedUser.username || '',
            email: loadedUser.email || '',
            bio: loadedUser.bio || '',
          })
        }
        if (profileRes?.data?.photo_summary) {
          setPhotoSummary(profileRes.data.photo_summary)
        }
        setPhotos(photosRes?.data?.photos || [])
        setLoadError('')
      })
      .catch((error) => {
        if (!active) return
        setLoadError(
          error instanceof ApiError
            ? error.message
            : 'Could not load profile and photographs.',
        )
      })
      .finally(() => {
        if (active) setIsLoading(false)
      })

    return () => {
      active = false
    }
  }, [token, updateUser])

  const handleSaveProfile = async (event) => {
    event.preventDefault()
    if (isSavingProfile) return

    const trimmedUsername = profileForm.username.trim()
    const trimmedEmail = profileForm.email.trim()
    const errors = {}

    if (trimmedUsername.length < 2 || trimmedUsername.length > 50) {
      errors.username = 'Username must be between 2 and 50 characters.'
    }
    if (!trimmedEmail || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmedEmail)) {
      errors.email = 'Enter a valid email address.'
    }
    if (profileForm.bio.trim().length > 280) {
      errors.bio = 'Bio must not exceed 280 characters.'
    }

    if (Object.keys(errors).length > 0) {
      setProfileErrors(errors)
      return
    }

    setIsSavingProfile(true)
    setProfileErrors({})
    setProfileFeedback({ type: '', message: '' })

    try {
      const res = await updateProfile(token, {
        username: trimmedUsername,
        email: trimmedEmail,
        bio: profileForm.bio.trim() || null,
      })
      if (res?.data?.user) {
        updateUser(res.data.user)
      }
      setIsEditingProfile(false)
      setProfileFeedback({
        type: 'success',
        message: 'Profile details updated.',
      })
    } catch (error) {
      if (error instanceof ApiError) {
        if (error.details) setProfileErrors(error.details)
        setProfileFeedback({ type: 'error', message: error.message })
      } else {
        setProfileFeedback({
          type: 'error',
          message: 'Unable to update profile right now.',
        })
      }
    } finally {
      setIsSavingProfile(false)
    }
  }

  const handleAvatarSelected = async (event) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return

    setIsUpdatingAvatar(true)
    setAvatarMessage({ type: '', message: '' })
    try {
      const res = await uploadAvatar(token, file)
      if (res?.data?.user) {
        updateUser(res.data.user)
      }
      setAvatarMessage({
        type: 'success',
        message: 'Profile picture updated.',
      })
    } catch (error) {
      setAvatarMessage({
        type: 'error',
        message:
          error instanceof ApiError
            ? error.message
            : 'Unable to update profile picture.',
      })
    } finally {
      setIsUpdatingAvatar(false)
    }
  }

  const handleRemoveAvatar = async () => {
    if (isUpdatingAvatar) return
    setIsUpdatingAvatar(true)
    setAvatarMessage({ type: '', message: '' })
    try {
      const res = await deleteAvatar(token)
      if (res?.data?.user) {
        updateUser(res.data.user)
      }
      setAvatarMessage({
        type: 'success',
        message: 'Profile picture removed.',
      })
    } catch (error) {
      setAvatarMessage({
        type: 'error',
        message:
          error instanceof ApiError
            ? error.message
            : 'Unable to remove profile picture.',
      })
    } finally {
      setIsUpdatingAvatar(false)
    }
  }

  const handlePhotoUploaded = async () => {
    setGalleryBanner({
      type: 'success',
      message: 'Photograph uploaded and saved to your library.',
    })
    await refreshWorkspace()
  }

  const handleSetPrimary = async (photoId) => {
    if (busyPhotoId) return
    setBusyPhotoId(photoId)
    setGalleryBanner({ type: '', message: '' })
    try {
      await setPrimaryPhoto(token, photoId)
      setPhotos((prev) =>
        prev.map((item) => ({ ...item, is_primary: item.id === photoId })),
      )
      setGalleryBanner({
        type: 'success',
        message: 'Primary full-body photograph updated.',
      })
      const profileRes = await fetchProfile(token)
      if (profileRes?.data?.photo_summary) {
        setPhotoSummary(profileRes.data.photo_summary)
      }
    } catch (error) {
      setGalleryBanner({
        type: 'error',
        message:
          error instanceof ApiError
            ? error.message
            : 'Unable to set primary photograph.',
      })
    } finally {
      setBusyPhotoId(null)
    }
  }

  const handleDeletePhoto = async (photoId) => {
    if (busyPhotoId) return
    setBusyPhotoId(photoId)
    setGalleryBanner({ type: '', message: '' })
    try {
      await deleteUserPhoto(token, photoId)
      setConfirmDeleteId(null)
      setGalleryBanner({
        type: 'success',
        message: 'Photograph deleted.',
      })
      await refreshWorkspace()
    } catch (error) {
      setGalleryBanner({
        type: 'error',
        message:
          error instanceof ApiError
            ? error.message
            : 'Unable to delete photograph.',
      })
    } finally {
      setBusyPhotoId(null)
    }
  }

  const visiblePhotos = activeFilter
    ? photos.filter((photo) => photo.category === activeFilter)
    : photos

  return (
    <section className="min-h-[calc(100vh-12rem)] bg-surface-subtle">
      {/* Header */}
      <div className="border-b border-midnight-border bg-midnight text-white">
        <div className="mx-auto flex max-w-7xl flex-col justify-between gap-6 px-5 py-10 sm:px-8 lg:flex-row lg:items-center lg:px-12">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              <span className="text-xs font-medium tracking-wide text-emerald-300">
                Profile &amp; Photo Studio
              </span>
            </div>
            <h1 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white sm:text-4xl">
              Your Profile &amp; Saved Photographs
            </h1>
            <p className="mt-2 max-w-2xl text-sm text-neutral-300">
              Manage your personal details, upload full-body or upper-body photographs,
              and select your primary reference image for virtual try-on.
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
              to="/try-on"
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-500 px-5 py-2.5 text-sm font-semibold text-midnight transition-colors duration-200 hover:bg-emerald-400"
            >
              <span>Start Virtual Try-On</span>
              <span aria-hidden="true">→</span>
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

        {/* Profile Information Card */}
        <article className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-8">
          <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-start">
            <div className="flex flex-col gap-5 sm:flex-row sm:items-center">
              <div className="relative h-24 w-24 shrink-0 overflow-hidden rounded-2xl border border-border-light bg-midnight text-white">
                {user?.profile_image_url ? (
                  <AuthenticatedImage
                    src={user.profile_image_url}
                    alt={`${user.username} profile picture`}
                    className="h-full w-full object-cover"
                    fallback={
                      <div className="flex h-full w-full items-center justify-center font-display text-2xl font-semibold">
                        {getInitials(user?.username)}
                      </div>
                    }
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center font-display text-2xl font-semibold text-emerald-400">
                    {getInitials(user?.username)}
                  </div>
                )}
              </div>

              <div>
                <div className="flex flex-wrap items-center gap-3">
                  <h2 className="font-display text-2xl font-semibold text-ink">
                    {user?.username}
                  </h2>
                  <span className="rounded-full border border-border-light bg-surface-subtle px-2.5 py-0.5 text-xs font-medium text-muted">
                    Member since {formatDate(user?.created_at)}
                  </span>
                </div>
                <p className="mt-1 text-sm text-muted">{user?.email}</p>
                <p className="mt-2 max-w-xl text-sm text-ink/85">
                  {user?.bio || 'Add a short style or fit preference note to your profile.'}
                </p>

                <div className="mt-4 flex flex-wrap items-center gap-2.5">
                  <input
                    ref={avatarInputRef}
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    onChange={handleAvatarSelected}
                    className="sr-only"
                  />
                  <button
                    type="button"
                    disabled={isUpdatingAvatar}
                    onClick={() => avatarInputRef.current?.click()}
                    className="rounded-lg border border-border-light bg-surface px-3.5 py-1.5 text-xs font-semibold text-ink transition-colors duration-200 hover:border-emerald-500/40 hover:text-emerald-700 disabled:opacity-50"
                  >
                    {isUpdatingAvatar
                      ? 'Updating...'
                      : user?.profile_image_url
                        ? 'Change Profile Picture'
                        : 'Upload Profile Picture'}
                  </button>

                  {user?.profile_image_url && (
                    <button
                      type="button"
                      disabled={isUpdatingAvatar}
                      onClick={handleRemoveAvatar}
                      className="rounded-lg px-3 py-1.5 text-xs font-medium text-muted transition-colors duration-200 hover:text-red-600 disabled:opacity-50"
                    >
                      Remove Picture
                    </button>
                  )}
                </div>

                {avatarMessage.message && (
                  <p
                    className={`mt-2 text-xs font-medium ${
                      avatarMessage.type === 'error'
                        ? 'text-red-600'
                        : 'text-emerald-700'
                    }`}
                  >
                    {avatarMessage.message}
                  </p>
                )}
              </div>
            </div>

            <div className="shrink-0">
              <button
                type="button"
                onClick={() => {
                  setIsEditingProfile((prev) => !prev)
                  setProfileErrors({})
                  setProfileFeedback({ type: '', message: '' })
                  setProfileForm({
                    username: user?.username || '',
                    email: user?.email || '',
                    bio: user?.bio || '',
                  })
                }}
                className="rounded-lg border border-border-light bg-surface-subtle px-4 py-2 text-xs font-semibold text-ink transition-colors duration-200 hover:border-ink/30"
              >
                {isEditingProfile ? 'Cancel Editing' : 'Edit Profile Info'}
              </button>
            </div>
          </div>

          {profileFeedback.message && !isEditingProfile && (
            <div
              className={`mt-4 rounded-lg border px-4 py-2.5 text-xs font-medium ${
                profileFeedback.type === 'error'
                  ? 'border-red-200 bg-red-50 text-red-700'
                  : 'border-emerald-200 bg-emerald-50 text-emerald-800'
              }`}
            >
              {profileFeedback.message}
            </div>
          )}

          {isEditingProfile && (
            <form
              onSubmit={handleSaveProfile}
              noValidate
              className="mt-6 grid grid-cols-1 gap-4 border-t border-border-light pt-6 sm:grid-cols-2"
            >
              <div>
                <label
                  htmlFor="profile-username"
                  className="block text-xs font-semibold uppercase tracking-wider text-muted"
                >
                  Username
                </label>
                <input
                  id="profile-username"
                  type="text"
                  value={profileForm.username}
                  disabled={isSavingProfile}
                  onChange={(event) =>
                    setProfileForm((prev) => ({ ...prev, username: event.target.value }))
                  }
                  className="mt-1.5 block w-full rounded-lg border border-border-light bg-surface px-3.5 py-2 text-sm text-ink focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
                />
                {profileErrors.username && (
                  <p className="mt-1 text-xs font-medium text-red-600">
                    {profileErrors.username}
                  </p>
                )}
              </div>

              <div>
                <label
                  htmlFor="profile-email"
                  className="block text-xs font-semibold uppercase tracking-wider text-muted"
                >
                  Email
                </label>
                <input
                  id="profile-email"
                  type="email"
                  value={profileForm.email}
                  disabled={isSavingProfile}
                  onChange={(event) =>
                    setProfileForm((prev) => ({ ...prev, email: event.target.value }))
                  }
                  className="mt-1.5 block w-full rounded-lg border border-border-light bg-surface px-3.5 py-2 text-sm text-ink focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
                />
                {profileErrors.email && (
                  <p className="mt-1 text-xs font-medium text-red-600">
                    {profileErrors.email}
                  </p>
                )}
              </div>

              <div className="sm:col-span-2">
                <label
                  htmlFor="profile-bio"
                  className="block text-xs font-semibold uppercase tracking-wider text-muted"
                >
                  Style Note / Bio (Optional)
                </label>
                <textarea
                  id="profile-bio"
                  rows={2}
                  value={profileForm.bio}
                  disabled={isSavingProfile}
                  onChange={(event) =>
                    setProfileForm((prev) => ({ ...prev, bio: event.target.value }))
                  }
                  placeholder="Preferred silhouettes, typical sizes, or styling notes..."
                  className="mt-1.5 block w-full rounded-lg border border-border-light bg-surface px-3.5 py-2 text-sm text-ink focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
                />
                {profileErrors.bio && (
                  <p className="mt-1 text-xs font-medium text-red-600">
                    {profileErrors.bio}
                  </p>
                )}
              </div>

              {profileFeedback.type === 'error' && (
                <div className="sm:col-span-2 rounded-lg border border-red-200 bg-red-50 px-4 py-2.5 text-xs font-medium text-red-700">
                  {profileFeedback.message}
                </div>
              )}

              <div className="flex items-center gap-3 sm:col-span-2">
                <button
                  type="submit"
                  disabled={isSavingProfile}
                  className="inline-flex items-center justify-center rounded-lg bg-midnight px-5 py-2.5 text-xs font-semibold text-white transition-colors duration-200 hover:bg-neutral-800 disabled:opacity-60"
                >
                  {isSavingProfile ? 'Saving...' : 'Save Changes'}
                </button>
              </div>
            </form>
          )}
        </article>

        {/* Upload + Gallery Split */}
        <div className="grid grid-cols-1 items-start gap-8 lg:grid-cols-12">
          <div className="lg:col-span-5">
            <PhotoUploadPanel
              onUploaded={handlePhotoUploaded}
              photoCount={photoSummary.total_count}
              maxPhotos={photoSummary.max_photos}
            />
          </div>

          <div className="rounded-2xl border border-border-light bg-surface p-6 shadow-xs sm:p-7 lg:col-span-7">
            <div className="flex flex-col justify-between gap-4 border-b border-border-light pb-5 sm:flex-row sm:items-center">
              <div>
                <h2 className="font-display text-lg font-semibold text-ink">
                  Saved Photographs
                </h2>
                <p className="mt-1 text-sm text-muted">
                  Select one primary full-body photograph to power virtual try-on previews.
                </p>
              </div>
            </div>

            {/* Category filter tabs */}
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

            {galleryBanner.message && (
              <div
                className={`mt-4 rounded-lg border px-4 py-2.5 text-xs font-medium ${
                  galleryBanner.type === 'error'
                    ? 'border-red-200 bg-red-50 text-red-700'
                    : 'border-emerald-200 bg-emerald-50 text-emerald-800'
                }`}
              >
                {galleryBanner.message}
              </div>
            )}

            {isLoading ? (
              <div className="flex min-h-64 items-center justify-center text-sm text-muted">
                <span className="mr-2.5 h-4 w-4 animate-spin rounded-full border-2 border-emerald-500 border-t-transparent" />
                Loading saved photographs...
              </div>
            ) : visiblePhotos.length === 0 ? (
              <div className="mt-6 flex min-h-64 flex-col items-center justify-center rounded-xl border border-dashed border-border-light bg-surface-subtle/60 px-6 py-12 text-center">
                <p className="font-display text-base font-semibold text-ink">
                  {activeFilter
                    ? `No ${CATEGORY_LABELS[activeFilter]} photographs saved`
                    : 'No photographs uploaded yet'}
                </p>
                <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-muted">
                  Upload a full-body front-facing, side/angled, or upper-body photograph
                  using the panel on the left to prepare your profile for AI virtual try-on.
                </p>
              </div>
            ) : (
              <div className="mt-6 grid grid-cols-1 gap-5 sm:grid-cols-2">
                {visiblePhotos.map((photo) => {
                  const isExpanded = expandedReportId === photo.id
                  const isConfirmingDelete = confirmDeleteId === photo.id
                  const isBusy = busyPhotoId === photo.id
                  const passed = photo.validation_status === 'passed'

                  return (
                    <article
                      key={photo.id}
                      className={`flex flex-col overflow-hidden rounded-xl border bg-surface transition-all duration-200 ${
                        photo.is_primary
                          ? 'border-emerald-500 ring-1 ring-emerald-500/25'
                          : 'border-border-light'
                      }`}
                    >
                      <div className="relative aspect-[3/4] overflow-hidden bg-surface-subtle">
                        <AuthenticatedImage
                          src={photo.image_url}
                          alt={`${CATEGORY_LABELS[photo.category] || photo.category} photograph`}
                          className="h-full w-full object-cover object-top"
                        />

                        <div className="absolute top-2.5 left-2.5 flex flex-wrap gap-1.5">
                          {photo.is_primary && (
                            <span className="inline-flex items-center gap-1 rounded-full bg-midnight/90 px-2.5 py-0.5 text-[10px] font-semibold text-emerald-300">
                              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                              Primary
                            </span>
                          )}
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
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-ink">
                              {CATEGORY_LABELS[photo.category] || photo.category}
                            </span>
                            <span className="text-[11px] text-muted tabular-nums">
                              {photo.width} × {photo.height}
                            </span>
                          </div>
                          <p className="mt-1 text-[11px] text-muted">
                            Uploaded {formatDate(photo.created_at)}
                          </p>
                        </div>

                        <div className="mt-4 space-y-2.5 border-t border-border-light pt-3">
                          <div className="flex flex-wrap items-center gap-2">
                            {photo.category === 'full_body_front' && !photo.is_primary && (
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleSetPrimary(photo.id)}
                                className="rounded-md bg-midnight px-2.5 py-1.5 text-[11px] font-semibold text-white transition-colors duration-200 hover:bg-neutral-800 disabled:opacity-50"
                              >
                                {isBusy ? 'Updating...' : 'Set as Primary'}
                              </button>
                            )}

                            <button
                              type="button"
                              onClick={() =>
                                setExpandedReportId(isExpanded ? null : photo.id)
                              }
                              className="rounded-md border border-border-light px-2.5 py-1.5 text-[11px] font-medium text-ink transition-colors duration-200 hover:border-ink/40"
                            >
                              {isExpanded ? 'Hide Report' : 'Quality Report'}
                            </button>

                            {!isConfirmingDelete ? (
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => setConfirmDeleteId(photo.id)}
                                className="ml-auto rounded-md px-2 py-1.5 text-[11px] font-medium text-muted transition-colors duration-200 hover:text-red-600"
                              >
                                Delete
                              </button>
                            ) : (
                              <div className="ml-auto flex items-center gap-1.5">
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => handleDeletePhoto(photo.id)}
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

                          {isExpanded && (
                            <ValidationReportCard
                              report={photo.validation_report}
                              compact={false}
                            />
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
    </section>
  )
}
