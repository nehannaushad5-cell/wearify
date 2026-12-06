import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'

const NAV_LINKS = [
  { label: 'Home', to: '/' },
  { label: 'How It Works', to: '/#how-it-works' },
  { label: 'Features', to: '/#features' },
]

export default function Navbar() {
  const navigate = useNavigate()
  const { isAuthenticated, isInitializing, logout } = useAuth()
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [isLoggingOut, setIsLoggingOut] = useState(false)

  const closeMobileMenu = () => setMobileMenuOpen(false)

  const handleLogout = async () => {
    if (isLoggingOut) return
    setIsLoggingOut(true)
    try {
      await logout()
      closeMobileMenu()
      navigate('/login', { replace: true })
    } finally {
      setIsLoggingOut(false)
    }
  }

  return (
    <header className="sticky top-0 z-40 border-b border-midnight-border bg-midnight/95 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-5 sm:px-8 lg:px-12">
        <Link
          to="/"
          onClick={closeMobileMenu}
          className="inline-flex items-center gap-2.5 text-white transition-opacity duration-200 hover:opacity-85"
        >
          <span
            aria-hidden="true"
            className="flex h-7 w-7 items-center justify-center rounded-lg border border-emerald-500/40 bg-emerald-500/10 text-emerald-400"
          >
            <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M12 4.5a2 2 0 012 2c0 .8-.5 1.4-1.2 1.8L12 8.8l8 4.4a1 1 0 01.5.9v.4a1.5 1.5 0 01-1.5 1.5H5a1.5 1.5 0 01-1.5-1.5v-.4a1 1 0 01.5-.9l8-4.4"
              />
            </svg>
          </span>
          <span className="font-display text-lg font-semibold tracking-tight text-white">
            Wearify
          </span>
        </Link>

        <nav aria-label="Primary navigation" className="hidden items-center gap-8 md:flex">
          {NAV_LINKS.map((item) => (
            <Link
              key={item.label}
              to={item.to}
              className="text-sm font-medium text-neutral-300 transition-colors duration-200 hover:text-white"
            >
              {item.label}
            </Link>
          ))}
        </nav>

        <div className="hidden items-center gap-5 md:flex">
          {isInitializing ? (
            <div className="h-9 w-36" aria-hidden="true" />
          ) : isAuthenticated ? (
            <>
              <Link
                to="/dashboard"
                className="text-sm font-medium text-neutral-200 transition-colors duration-200 hover:text-emerald-400"
              >
                Dashboard
              </Link>
              <Link
                to="/profile"
                className="text-sm font-medium text-neutral-200 transition-colors duration-200 hover:text-emerald-400"
              >
                Profile
              </Link>
              <Link
                to="/garments"
                className="text-sm font-medium text-neutral-200 transition-colors duration-200 hover:text-emerald-400"
              >
                Garments
              </Link>
              <Link
                to="/try-on"
                className="text-sm font-medium text-emerald-300 transition-colors duration-200 hover:text-emerald-200"
              >
                Try-On Studio
              </Link>
              <button
                type="button"
                onClick={handleLogout}
                disabled={isLoggingOut}
                className="inline-flex items-center justify-center rounded-lg border border-midnight-border bg-midnight-card px-4 py-2 text-sm font-medium text-neutral-200 transition-colors duration-200 hover:border-emerald-500/40 hover:text-white disabled:cursor-not-allowed disabled:opacity-60"
              >
                {isLoggingOut ? 'Logging out...' : 'Logout'}
              </button>
            </>
          ) : (
            <>
              <Link
                to="/login"
                className="text-sm font-medium text-neutral-300 transition-colors duration-200 hover:text-white"
              >
                Login
              </Link>
              <Link
                to="/register"
                className="inline-flex items-center justify-center rounded-lg bg-emerald-500 px-4 py-2 text-sm font-semibold text-midnight transition-colors duration-200 hover:bg-emerald-400"
              >
                Get Started
              </Link>
            </>
          )}
        </div>

        <button
          type="button"
          onClick={() => setMobileMenuOpen((prev) => !prev)}
          aria-expanded={mobileMenuOpen}
          aria-label="Toggle navigation menu"
          className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-midnight-border text-neutral-200 transition-colors duration-200 hover:border-neutral-600 hover:text-white md:hidden"
        >
          {mobileMenuOpen ? (
            <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
              <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
            </svg>
          ) : (
            <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
              <path strokeLinecap="round" strokeLinejoin="round" d="M4 7h16M4 12h16M4 17h16" />
            </svg>
          )}
        </button>
      </div>

      {mobileMenuOpen && (
        <div className="border-t border-midnight-border bg-midnight px-5 py-5 md:hidden">
          <nav aria-label="Mobile navigation" className="flex flex-col gap-3.5">
            {NAV_LINKS.map((item) => (
              <Link
                key={item.label}
                to={item.to}
                onClick={closeMobileMenu}
                className="text-sm font-medium text-neutral-200 transition-colors duration-200 hover:text-white"
              >
                {item.label}
              </Link>
            ))}

            {!isInitializing && (
              <div className="mt-2 flex flex-col gap-3 border-t border-midnight-border pt-4">
                {isAuthenticated ? (
                  <>
                    <Link
                      to="/dashboard"
                      onClick={closeMobileMenu}
                      className="text-sm font-medium text-neutral-200 transition-colors duration-200 hover:text-emerald-400"
                    >
                      Dashboard
                    </Link>
                    <Link
                      to="/profile"
                      onClick={closeMobileMenu}
                      className="text-sm font-medium text-neutral-200 transition-colors duration-200 hover:text-emerald-400"
                    >
                      Profile
                    </Link>
                    <Link
                      to="/garments"
                      onClick={closeMobileMenu}
                      className="text-sm font-medium text-neutral-200 transition-colors duration-200 hover:text-emerald-400"
                    >
                      Garments
                    </Link>
                    <Link
                      to="/try-on"
                      onClick={closeMobileMenu}
                      className="text-sm font-medium text-emerald-300 transition-colors duration-200 hover:text-emerald-200"
                    >
                      Try-On Studio
                    </Link>
                    <button
                      type="button"
                      onClick={handleLogout}
                      disabled={isLoggingOut}
                      className="inline-flex items-center justify-center rounded-lg border border-midnight-border bg-midnight-card px-4 py-2.5 text-sm font-medium text-neutral-200 transition-colors duration-200 hover:border-emerald-500/40 hover:text-white disabled:cursor-not-allowed disabled:opacity-60"
                    >
                      {isLoggingOut ? 'Logging out...' : 'Logout'}
                    </button>
                  </>
                ) : (
                  <>
                    <Link
                      to="/login"
                      onClick={closeMobileMenu}
                      className="text-sm font-medium text-neutral-300 transition-colors duration-200 hover:text-white"
                    >
                      Login
                    </Link>
                    <Link
                      to="/register"
                      onClick={closeMobileMenu}
                      className="inline-flex items-center justify-center rounded-lg bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-midnight transition-colors duration-200 hover:bg-emerald-400"
                    >
                      Get Started
                    </Link>
                  </>
                )}
              </div>
            )}
          </nav>
        </div>
      )}
    </header>
  )
}
