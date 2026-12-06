import { useEffect, useRef, useState } from 'react'
import { Link, Navigate, useNavigate } from 'react-router-dom'
import PasswordInput from '../components/PasswordInput'
import { useAuth } from '../hooks/useAuth'
import { ApiError } from '../services/api'

const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/

function validateForm({ username, email, password, confirmPassword }) {
  const errors = {}
  const trimmedUsername = username.trim()
  const trimmedEmail = email.trim()

  if (!trimmedUsername) {
    errors.username = 'Username is required.'
  } else if (trimmedUsername.length < 2 || trimmedUsername.length > 50) {
    errors.username = 'Username must be between 2 and 50 characters.'
  }

  if (!trimmedEmail) {
    errors.email = 'Email is required.'
  } else if (trimmedEmail.length > 255 || !EMAIL_REGEX.test(trimmedEmail)) {
    errors.email = 'Enter a valid email address.'
  }

  if (!password) {
    errors.password = 'Password is required.'
  } else if (password.length < 8) {
    errors.password = 'Password must be at least 8 characters.'
  } else if (new TextEncoder().encode(password).length > 72) {
    errors.password = 'Password must not exceed 72 UTF-8 bytes.'
  }

  if (!confirmPassword) {
    errors.confirmPassword = 'Confirm your password.'
  } else if (confirmPassword !== password) {
    errors.confirmPassword = 'Passwords do not match.'
  }

  return errors
}

export default function RegisterPage() {
  const navigate = useNavigate()
  const { isAuthenticated, isInitializing, register } = useAuth()

  const [formValues, setFormValues] = useState({
    username: '',
    email: '',
    password: '',
    confirmPassword: '',
  })
  const [fieldErrors, setFieldErrors] = useState({})
  const [formError, setFormError] = useState('')
  const [successMessage, setSuccessMessage] = useState('')
  const [isSubmitting, setIsSubmitting] = useState(false)
  const redirectTimerRef = useRef(null)

  useEffect(() => {
    return () => {
      if (redirectTimerRef.current) {
        window.clearTimeout(redirectTimerRef.current)
      }
    }
  }, [])

  if (isInitializing) {
    return (
      <section className="flex min-h-[calc(100vh-12rem)] items-center justify-center bg-surface-subtle px-5 py-16">
        <div className="flex items-center gap-3 text-sm font-medium text-muted">
          <span className="h-4 w-4 animate-spin rounded-full border-2 border-emerald-500 border-t-transparent" />
          <span>Checking session...</span>
        </div>
      </section>
    )
  }

  if (isAuthenticated && !successMessage) {
    return <Navigate to="/dashboard" replace />
  }

  const handleChange = (event) => {
    const { name, value } = event.target
    setFormValues((prev) => ({ ...prev, [name]: value }))
    setFieldErrors((prev) => ({ ...prev, [name]: undefined }))
    if (formError) {
      setFormError('')
    }
  }

  const handleSubmit = async (event) => {
    event.preventDefault()
    if (isSubmitting || successMessage) return

    const validationErrors = validateForm(formValues)
    if (Object.keys(validationErrors).length > 0) {
      setFieldErrors(validationErrors)
      return
    }

    setIsSubmitting(true)
    setFormError('')
    setFieldErrors({})

    try {
      await register({
        username: formValues.username.trim(),
        email: formValues.email.trim(),
        password: formValues.password,
      })

      setSuccessMessage('Account created! Redirecting to your dashboard...')
      redirectTimerRef.current = window.setTimeout(() => {
        navigate('/dashboard', { replace: true })
      }, 450)
    } catch (error) {
      if (error instanceof ApiError) {
        if (error.details && typeof error.details === 'object') {
          setFieldErrors(error.details)
        }
        setFormError(error.message)
      } else {
        setFormError('Unable to create your account right now. Please try again.')
      }
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <section className="min-h-[calc(100vh-12rem)] bg-surface-subtle px-5 py-14 sm:px-8 sm:py-20">
      <div className="mx-auto max-w-md">
        <div className="rounded-2xl border border-border-light bg-surface p-7 shadow-sm sm:p-9">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/25 bg-emerald-500/8 px-3 py-1">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
            <span className="text-xs font-medium tracking-wide text-emerald-700">
              Get Started
            </span>
          </div>

          <h1 className="mt-4 font-display text-2xl font-semibold tracking-tight text-ink sm:text-3xl">
            Create your Wearify account
          </h1>
          <p className="mt-2 text-sm text-muted">
            Register to save your personal profile photo and start trying on outfits with AI.
          </p>

          {formError && (
            <div
              role="alert"
              className="mt-6 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
            >
              {formError}
            </div>
          )}

          {successMessage && (
            <div
              role="status"
              className="mt-6 flex items-center gap-2.5 rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm font-medium text-emerald-800"
            >
              <span className="h-2 w-2 shrink-0 rounded-full bg-emerald-500" />
              <span>{successMessage}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} noValidate className="mt-6 space-y-5">
            <div>
              <label htmlFor="register-username" className="block text-sm font-medium text-ink">
                Username
              </label>
              <input
                id="register-username"
                name="username"
                type="text"
                value={formValues.username}
                onChange={handleChange}
                placeholder="Alex Rivera"
                autoComplete="username"
                disabled={isSubmitting || Boolean(successMessage)}
                aria-invalid={Boolean(fieldErrors.username)}
                aria-describedby={
                  fieldErrors.username ? 'register-username-error' : undefined
                }
                className={`mt-1.5 block w-full rounded-lg border bg-surface px-3.5 py-2.5 text-sm text-ink placeholder:text-neutral-400 transition-colors duration-200 focus:outline-none focus:ring-2 disabled:cursor-not-allowed disabled:bg-surface-subtle disabled:opacity-70 ${
                  fieldErrors.username
                    ? 'border-red-500 focus:border-red-500 focus:ring-red-500/20'
                    : 'border-border-light focus:border-emerald-500 focus:ring-emerald-500/20'
                }`}
              />
              {fieldErrors.username && (
                <p
                  id="register-username-error"
                  className="mt-1.5 text-xs font-medium text-red-600"
                >
                  {fieldErrors.username}
                </p>
              )}
            </div>

            <div>
              <label htmlFor="register-email" className="block text-sm font-medium text-ink">
                Email
              </label>
              <input
                id="register-email"
                name="email"
                type="email"
                value={formValues.email}
                onChange={handleChange}
                placeholder="you@example.com"
                autoComplete="email"
                disabled={isSubmitting || Boolean(successMessage)}
                aria-invalid={Boolean(fieldErrors.email)}
                aria-describedby={fieldErrors.email ? 'register-email-error' : undefined}
                className={`mt-1.5 block w-full rounded-lg border bg-surface px-3.5 py-2.5 text-sm text-ink placeholder:text-neutral-400 transition-colors duration-200 focus:outline-none focus:ring-2 disabled:cursor-not-allowed disabled:bg-surface-subtle disabled:opacity-70 ${
                  fieldErrors.email
                    ? 'border-red-500 focus:border-red-500 focus:ring-red-500/20'
                    : 'border-border-light focus:border-emerald-500 focus:ring-emerald-500/20'
                }`}
              />
              {fieldErrors.email && (
                <p id="register-email-error" className="mt-1.5 text-xs font-medium text-red-600">
                  {fieldErrors.email}
                </p>
              )}
            </div>

            <PasswordInput
              id="register-password"
              name="password"
              label="Password"
              value={formValues.password}
              onChange={handleChange}
              autoComplete="new-password"
              disabled={isSubmitting || Boolean(successMessage)}
              error={fieldErrors.password}
              hint="Use at least 8 characters."
            />

            <PasswordInput
              id="register-confirm-password"
              name="confirmPassword"
              label="Confirm Password"
              value={formValues.confirmPassword}
              onChange={handleChange}
              autoComplete="new-password"
              disabled={isSubmitting || Boolean(successMessage)}
              error={fieldErrors.confirmPassword}
            />

            <button
              type="submit"
              disabled={isSubmitting || Boolean(successMessage)}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-emerald-500 px-5 py-3 text-sm font-semibold text-midnight transition-colors duration-200 hover:bg-emerald-400 focus:outline-none focus:ring-2 focus:ring-emerald-500/40 disabled:cursor-not-allowed disabled:opacity-65"
            >
              {isSubmitting ? (
                <>
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-midnight border-t-transparent" />
                  <span>Creating account...</span>
                </>
              ) : (
                <span>Create Account</span>
              )}
            </button>
          </form>

          <p className="mt-6 border-t border-border-light pt-5 text-center text-sm text-muted">
            Already have an account?{' '}
            <Link
              to="/login"
              className="font-semibold text-ink underline decoration-emerald-500/60 underline-offset-4 transition-colors duration-200 hover:text-emerald-700"
            >
              Sign in
            </Link>
          </p>
        </div>
      </div>
    </section>
  )
}
