import { Link } from 'react-router-dom'

export default function NotFoundPage() {
  return (
    <section className="mx-auto max-w-4xl px-5 py-24 sm:px-8 lg:px-12 lg:py-32">
      <p className="text-xs font-semibold uppercase tracking-widest text-emerald-700">
        404
      </p>
      <h1 className="mt-3 font-display text-3xl font-semibold tracking-tight text-ink sm:text-5xl">
        Page not found.
      </h1>
      <p className="mt-4 max-w-md text-base leading-relaxed text-muted">
        The page you requested could not be found. Return to the Wearify home
        page to learn how AI virtual try-on works.
      </p>
      <div className="mt-8">
        <Link
          to="/"
          className="inline-flex items-center justify-center rounded-lg bg-midnight px-6 py-3 text-sm font-semibold text-white transition-colors duration-200 hover:bg-neutral-800"
        >
          Return Home
        </Link>
      </div>
    </section>
  )
}
