import { useState } from 'react'
import { Link } from 'react-router-dom'
import garmentPhoto from '../assets/demo/garment-photo.jpg'
import profilePhoto from '../assets/demo/profile-photo.jpg'
import tryonResultPhoto from '../assets/demo/tryon-result.jpg'

export default function HeroSection() {
  const [showOriginalInPreview, setShowOriginalInPreview] = useState(false)

  return (
    <section className="relative overflow-hidden bg-midnight text-white">
      <div className="mx-auto max-w-7xl px-5 py-16 sm:px-8 sm:py-20 lg:px-12 lg:py-24">
        <div className="grid grid-cols-1 items-center gap-12 lg:grid-cols-12 lg:gap-10">
          {/* Left editorial copy */}
          <div className="lg:col-span-5">
            <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-1">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              <span className="text-xs font-medium tracking-wide text-emerald-300">
                AI Virtual Clothing Try-On
              </span>
            </div>

            <h1 className="mt-6 font-display text-4xl font-semibold leading-[1.08] tracking-tight text-white sm:text-5xl lg:text-[3.4rem]">
              See Yourself in Anything.
            </h1>

            <p className="mt-5 max-w-lg text-base leading-relaxed text-neutral-300 sm:text-lg">
              Your wardrobe, reimagined with AI. Upload your photo, choose any
              outfit, and see how it looks on you.
            </p>

            <div className="mt-8 flex flex-col gap-3.5 sm:flex-row sm:items-center">
              <Link
                to="/try-on"
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-500 px-7 py-3.5 text-sm font-semibold text-midnight transition-colors duration-200 hover:bg-emerald-400"
              >
                <span>Try It Now</span>
                <span aria-hidden="true">→</span>
              </Link>
              <Link
                to="/#how-it-works"
                className="inline-flex items-center justify-center rounded-lg border border-midnight-border bg-midnight-card px-7 py-3.5 text-sm font-medium text-neutral-200 transition-colors duration-200 hover:border-neutral-500 hover:text-white"
              >
                Discover How It Works
              </Link>
            </div>

            <div className="mt-10 grid grid-cols-3 gap-4 border-t border-midnight-border pt-6">
              <div>
                <p className="font-display text-sm font-semibold text-white">
                  Save Once
                </p>
                <p className="mt-0.5 text-xs text-neutral-400">
                  Reuse your profile photo
                </p>
              </div>
              <div>
                <p className="font-display text-sm font-semibold text-white">
                  Any Outfit
                </p>
                <p className="mt-0.5 text-xs text-neutral-400">
                  Upload any clothing image
                </p>
              </div>
              <div>
                <p className="font-display text-sm font-semibold text-emerald-400">
                  AI Synthesis
                </p>
                <p className="mt-0.5 text-xs text-neutral-400">
                  Photorealistic fit preview
                </p>
              </div>
            </div>
          </div>

          {/* Right visual demonstration of AI virtual try-on */}
          <div className="lg:col-span-7">
            <div className="rounded-2xl border border-midnight-border bg-midnight-card p-4 shadow-2xl sm:p-5">
              {/* Showcase header bar */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-midnight-border pb-3.5">
                <div className="flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full bg-emerald-400" />
                  <span className="text-xs font-medium text-neutral-200">
                    Virtual Try-On Workflow
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() => setShowOriginalInPreview((prev) => !prev)}
                  className="inline-flex items-center gap-1.5 rounded-md border border-midnight-border bg-midnight px-2.5 py-1 text-[11px] font-medium text-neutral-300 transition-colors duration-200 hover:border-emerald-500/40 hover:text-white"
                >
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                  <span>
                    {showOriginalInPreview ? 'Show AI Result' : 'Compare Original'}
                  </span>
                </button>
              </div>

              {/* 3-stage pipeline display */}
              <div className="mt-4 grid grid-cols-2 items-center gap-3 sm:grid-cols-12 sm:gap-3.5">
                {/* Input 1: Saved Profile Photo */}
                <div className="col-span-1 sm:col-span-3">
                  <div className="overflow-hidden rounded-xl border border-midnight-border bg-midnight">
                    <div className="aspect-[3/4] overflow-hidden">
                      <img
                        src={profilePhoto}
                        alt="Saved personal full-body profile photograph"
                        className="h-full w-full object-cover object-top transition-transform duration-500 hover:scale-[1.03]"
                      />
                    </div>
                    <div className="border-t border-midnight-border px-2.5 py-2">
                      <p className="text-[10px] font-semibold uppercase tracking-wider text-neutral-400">
                        01 · Profile
                      </p>
                      <p className="truncate text-xs font-medium text-neutral-100">
                        Saved Photo
                      </p>
                    </div>
                  </div>
                </div>

                {/* Plus connector on desktop */}
                <div className="hidden items-center justify-center sm:col-span-1 sm:flex">
                  <span className="flex h-7 w-7 items-center justify-center rounded-full border border-midnight-border bg-midnight text-xs font-medium text-neutral-300">
                    +
                  </span>
                </div>

                {/* Input 2: Uploaded Clothing Item */}
                <div className="col-span-1 sm:col-span-3">
                  <div className="overflow-hidden rounded-xl border border-midnight-border bg-midnight">
                    <div className="aspect-[3/4] overflow-hidden">
                      <img
                        src={garmentPhoto}
                        alt="Uploaded clothing item photograph"
                        className="h-full w-full object-cover object-center transition-transform duration-500 hover:scale-[1.03]"
                      />
                    </div>
                    <div className="border-t border-midnight-border px-2.5 py-2">
                      <p className="text-[10px] font-semibold uppercase tracking-wider text-neutral-400">
                        02 · Outfit
                      </p>
                      <p className="truncate text-xs font-medium text-neutral-100">
                        Clothing Photo
                      </p>
                    </div>
                  </div>
                </div>

                {/* Arrow connector */}
                <div className="col-span-2 flex items-center justify-center py-1 sm:col-span-1 sm:py-0">
                  <span className="inline-flex h-7 items-center justify-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/12 px-3 text-xs font-semibold text-emerald-400 sm:w-7 sm:px-0">
                    <span className="sm:hidden">AI Try-On ↓</span>
                    <span className="hidden sm:inline">→</span>
                  </span>
                </div>

                {/* Output: AI Generated Try-On Result */}
                <div className="col-span-2 mx-auto w-full max-w-[260px] sm:col-span-4 sm:max-w-none">
                  <div className="overflow-hidden rounded-xl border border-emerald-500/50 bg-midnight ring-1 ring-emerald-500/20">
                    <div className="relative aspect-[3/4] overflow-hidden">
                      <img
                        src={showOriginalInPreview ? profilePhoto : tryonResultPhoto}
                        alt={
                          showOriginalInPreview
                            ? 'Original saved profile photograph before virtual try-on'
                            : 'AI-generated virtual try-on result showing the user wearing the uploaded garment'
                        }
                        className="h-full w-full object-cover object-top transition-opacity duration-300"
                      />
                      <span className="absolute top-2.5 left-2.5 inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-midnight/85 px-2.5 py-0.5 text-[10px] font-medium text-emerald-300 backdrop-blur-xs">
                        <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                        {showOriginalInPreview ? 'Original Photo' : 'AI Try-On Result'}
                      </span>
                    </div>
                    <div className="flex items-center justify-between border-t border-midnight-border px-3 py-2.5">
                      <div>
                        <p className="text-[10px] font-semibold uppercase tracking-wider text-emerald-400">
                          03 · Output
                        </p>
                        <p className="text-xs font-medium text-white">
                          Generated Look
                        </p>
                      </div>
                      <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                        Ready
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
