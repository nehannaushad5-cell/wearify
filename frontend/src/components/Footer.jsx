import { Link } from 'react-router-dom'
import { useAuth } from '../hooks/useAuth'

export default function Footer() {
  const { isAuthenticated } = useAuth()

  const footerLinks = [
    { label: 'Home', to: '/' },
    { label: 'How It Works', to: '/#how-it-works' },
    { label: 'Features', to: '/#features' },
    isAuthenticated
      ? { label: 'Dashboard', to: '/dashboard' }
      : { label: 'Login', to: '/login' },
    ...(isAuthenticated
      ? [
          { label: 'Profile', to: '/profile' },
          { label: 'Garments', to: '/garments' },
          { label: 'Try-On Studio', to: '/try-on' },
        ]
      : []),
    { label: 'Privacy Policy', to: '/privacy' },
    { label: 'Terms', to: '/terms' },
  ]

  return (
    <footer className="border-t border-midnight-border bg-midnight text-neutral-400">
      <div className="mx-auto max-w-7xl px-5 py-12 sm:px-8 lg:px-12">
        <div className="flex flex-col items-start justify-between gap-8 md:flex-row md:items-center">
          <div>
            <Link
              to="/"
              className="inline-flex items-center gap-2 font-display text-lg font-semibold tracking-tight text-white"
            >
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              Wearify
            </Link>
            <p className="mt-2 text-sm text-neutral-400">
              AI-powered virtual clothing try-on platform.
            </p>
          </div>

          <nav aria-label="Footer navigation" className="flex flex-wrap gap-x-7 gap-y-3">
            {footerLinks.map((item) => (
              <Link
                key={item.label}
                to={item.to}
                className="text-sm text-neutral-400 transition-colors duration-200 hover:text-white"
              >
                {item.label}
              </Link>
            ))}
          </nav>
        </div>

        <div className="mt-10 flex flex-col items-start justify-between gap-3 border-t border-midnight-border pt-6 text-xs text-neutral-500 sm:flex-row sm:items-center">
          <p>© {new Date().getFullYear()} Wearify. All rights reserved.</p>
          <p>Virtual Try-On Powered by AI</p>
        </div>
      </div>
    </footer>
  )
}
