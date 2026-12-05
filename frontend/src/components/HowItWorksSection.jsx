const STEPS = [
  {
    number: '01',
    title: 'Upload Your Photo',
    description:
      'Sign in and save one clear full-body photograph to your Wearify profile. It stays ready across every try-on session.',
    icon: (
      <svg className="h-5 w-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
        <path strokeLinecap="round" strokeLinejoin="round" d="M12 16V4m0 0l-4 4m4-4l4 4M4 17v1a2 2 0 002 2h12a2 2 0 002-2v-1" />
      </svg>
    ),
  },
  {
    number: '02',
    title: 'Choose Your Outfit',
    description:
      'Upload a photo of any clothing item you want to preview—jackets, shirts, dresses, or knitwear from anywhere.',
    icon: (
      <svg className="h-5 w-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          d="M16 4l4 3-2 4-2-1v10H8V10l-2 1-2-4 4-3c1 1.3 2.3 2 4 2s3-.7 4-2z"
        />
      </svg>
    ),
  },
  {
    number: '03',
    title: 'Let AI Transform Your Look',
    description:
      'Our AI virtual try-on engine combines your saved photograph and garment image to render a realistic result of you wearing it.',
    icon: (
      <svg className="h-5 w-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          d="M12 3l1.8 4.2L18 9l-4.2 1.8L12 15l-1.8-4.2L6 9l4.2-1.8L12 3zM18.5 16l.8 1.7 1.7.8-1.7.8-.8 1.7-.8-1.7-1.7-.8 1.7-.8.8-1.7z"
        />
      </svg>
    ),
  },
]

export default function HowItWorksSection() {
  return (
    <section id="how-it-works" className="border-t border-border-light bg-surface">
      <div className="mx-auto max-w-7xl px-5 py-20 sm:px-8 lg:px-12 lg:py-28">
        <div className="max-w-2xl">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/25 bg-emerald-500/8 px-3 py-1">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
            <span className="text-xs font-medium tracking-wide text-emerald-700">
              How It Works
            </span>
          </div>
          <h2 className="mt-4 font-display text-3xl font-semibold tracking-tight text-ink sm:text-4xl">
            Three simple steps from saved photo to virtual try-on.
          </h2>
          <p className="mt-3 text-base leading-relaxed text-muted">
            Built around your own image—no virtual avatars or guesswork required.
          </p>
        </div>

        <div className="mt-12 grid grid-cols-1 gap-6 md:grid-cols-3">
          {STEPS.map((step) => (
            <article
              key={step.number}
              className="group flex flex-col justify-between rounded-2xl border border-border-light bg-surface-subtle/60 p-7 transition-all duration-300 hover:-translate-y-0.5 hover:border-emerald-500/40 hover:bg-surface hover:shadow-sm lg:p-8"
            >
              <div>
                <div className="flex items-center justify-between">
                  <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-500/25 bg-emerald-500/10 text-emerald-700 transition-colors duration-300 group-hover:bg-emerald-500 group-hover:text-midnight">
                    {step.icon}
                  </span>
                  <span className="font-display text-sm font-semibold tracking-wider text-muted">
                    {step.number}
                  </span>
                </div>

                <h3 className="mt-7 font-display text-lg font-semibold tracking-tight text-ink">
                  {step.title}
                </h3>
                <p className="mt-2.5 text-sm leading-relaxed text-muted">
                  {step.description}
                </p>
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  )
}
