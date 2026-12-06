function CheckBadge({ ok, label, detail }) {
  return (
    <div className="flex items-start justify-between gap-3 rounded-lg border border-border-light bg-surface px-3 py-2 text-xs">
      <div className="flex items-center gap-2">
        <span
          className={`h-2 w-2 shrink-0 rounded-full ${
            ok ? 'bg-emerald-500' : 'bg-amber-500'
          }`}
        />
        <span className="font-medium text-ink">{label}</span>
      </div>
      <span className="text-right text-muted">{detail}</span>
    </div>
  )
}

export default function ValidationReportCard({ report, compact = false }) {
  if (!report) return null

  const basic = report.basic_checks || {}
  const cv = report.human_body_analysis || {}
  const feedback = Array.isArray(report.feedback) ? report.feedback : []
  const passed = report.status === 'passed'

  return (
    <div
      className={`rounded-xl border p-4 ${
        passed
          ? 'border-emerald-200 bg-emerald-50/40'
          : 'border-amber-200 bg-amber-50/50'
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
              passed
                ? 'bg-emerald-500/15 text-emerald-800'
                : 'bg-amber-500/20 text-amber-900'
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                passed ? 'bg-emerald-500' : 'bg-amber-500'
              }`}
            />
            {passed ? 'Ready for Virtual Try-On' : 'Saved with Quality Tips'}
          </span>
        </div>

        {basic.width && basic.height && (
          <span className="text-[11px] font-medium text-muted tabular-nums">
            {basic.width} × {basic.height}px
          </span>
        )}
      </div>

      {report.summary && (
        <p className="mt-2.5 text-xs leading-relaxed text-ink">{report.summary}</p>
      )}

      {feedback.length > 0 && (
        <ul className="mt-3 space-y-1.5">
          {feedback.map((tip) => (
            <li
              key={tip}
              className="flex items-start gap-2 text-xs leading-relaxed text-amber-900"
            >
              <span aria-hidden="true" className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500" />
              <span>{tip}</span>
            </li>
          ))}
        </ul>
      )}

      {!compact && (
        <div className="mt-4 space-y-3 border-t border-border-light/80 pt-3">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-wider text-muted">
              Basic Image Quality Checks
            </p>
            <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
              <CheckBadge
                ok={Boolean(basic.meets_min_resolution)}
                label="Resolution"
                detail={`${basic.width || 0}×${basic.height || 0} (rec ${basic.recommended_min_width || 768}×${basic.recommended_min_height || 1024})`}
              />
              <CheckBadge
                ok={Boolean(basic.is_portrait && basic.is_tryon_aspect_ratio)}
                label="Aspect Ratio"
                detail={
                  basic.is_portrait
                    ? `Portrait (${basic.aspect_ratio})`
                    : `Non-portrait (${basic.aspect_ratio})`
                }
              />
              <CheckBadge
                ok={!basic.is_blurry}
                label="Sharpness"
                detail={
                  basic.is_blurry
                    ? `Soft (${basic.sharpness_variance})`
                    : `Sharp (${basic.sharpness_variance})`
                }
              />
              <CheckBadge
                ok={!basic.is_too_dark && !basic.is_overexposed}
                label="Lighting"
                detail={
                  basic.is_too_dark
                    ? 'Too dark'
                    : basic.is_overexposed
                      ? 'Overexposed'
                      : `Balanced (${Math.round(basic.mean_brightness || 0)}/255)`
                }
              />
            </div>
          </div>

          {cv.analysis_method && cv.analysis_method !== 'skipped_for_avatar' && (
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-muted">
                {cv.analysis_method === 'mediapipe_pose_landmarker'
                  ? 'AI Body & Pose Analysis (MediaPipe)'
                  : 'Subject Screening (Classical OpenCV Heuristics)'}
              </p>
              <div className="mt-2 rounded-lg border border-border-light bg-surface px-3 py-2.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-medium text-ink">
                    Human subject:{' '}
                    {cv.human_detected ? 'Detected' : 'Not detected'}
                  </span>
                  <span className="text-muted">
                    Framing: {(cv.full_body_visibility || 'unknown').replaceAll('_', ' ')}
                  </span>
                </div>
                {cv.landmark_visibility && (
                  <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-muted tabular-nums">
                    <span>
                      Landmarks: {cv.landmark_visibility.visible_count}/
                      {cv.landmark_visibility.total_required} visible
                    </span>
                    {cv.bounding_geometry && (
                      <span>
                        Body span: {Math.round(cv.bounding_geometry.vertical_coverage * 100)}% frame height
                      </span>
                    )}
                  </div>
                )}
                {cv.note && <p className="mt-1 text-[11px] text-muted">{cv.note}</p>}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
