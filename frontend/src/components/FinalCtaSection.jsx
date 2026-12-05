import { Link } from 'react-router-dom'

export default function FinalCtaSection() {
  return (
    <section className="border-t border-midnight-border bg-midnight text-white">
      <div className="mx-auto max-w-7xl px-5 py-20 sm:px-8 lg:px-12 lg:py-28">
        <div className="mx-auto max-w-3xl text-center">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-1">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
            <span className="text-xs font-medium tracking-wide text-emerald-300">
              AI Virtual Try-On
            </span>
          </div>

          <h2 className="mt-5 font-display text-3xl font-semibold tracking-tight text-white sm:text-5xl">
            Your Next Look Starts Here.
          </h2>
          <p className="mx-auto mt-4 max-w-xl text-sm leading-relaxed text-neutral-300 sm:text-base">
            Save your personal full-body photograph once, upload any garment
            image, and let Wearify show you how it wears before you commit.
          </p>

          <div className="mt-9 flex justify-center">
            <Link
              to="/try-on"
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-500 px-8 py-3.5 text-sm font-semibold text-midnight transition-colors duration-200 hover:bg-emerald-400"
            >
              <span>Start Virtual Try-On</span>
              <span aria-hidden="true">→</span>
            </Link>
          </div>
        </div>
      </div>
    </section>
  )
}
