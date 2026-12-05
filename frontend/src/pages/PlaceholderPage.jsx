import { Link } from 'react-router-dom'

export default function PlaceholderPage({ eyebrow, title, description }) {
  return (
    <section className="mx-auto max-w-4xl px-5 py-20 sm:px-8 lg:px-12 lg:py-28">
      <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/25 bg-emerald-500/8 px-3 py-1">
        <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
        <span className="text-xs font-medium tracking-wide text-emerald-700">
          {eyebrow}
        </span>
      </div>

      <h1 className="mt-4 font-display text-3xl font-semibold tracking-tight text-ink sm:text-5xl">
        {title}
      </h1>
      <p className="mt-4 max-w-2xl text-base leading-relaxed text-muted">
        {description}
      </p>

      <div className="mt-10 flex flex-wrap gap-4">
        <Link
          to="/"
          className="inline-flex items-center justify-center rounded-lg bg-midnight px-6 py-3 text-sm font-semibold text-white transition-colors duration-200 hover:bg-neutral-800"
        >
          Back to Home
        </Link>
        <Link
          to="/#how-it-works"
          className="inline-flex items-center justify-center rounded-lg border border-border-light px-6 py-3 text-sm font-medium text-ink transition-colors duration-200 hover:border-ink/30"
        >
          Discover How It Works
        </Link>
      </div>
    </section>
  )
}
