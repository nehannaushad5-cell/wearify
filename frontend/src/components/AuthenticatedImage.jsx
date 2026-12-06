import { useEffect, useState } from 'react'
import { useAuth } from '../hooks/useAuth'
import { fetchProtectedImageBlobUrl } from '../services/api'

export default function AuthenticatedImage({
  src,
  alt,
  className = '',
  fallback = null,
}) {
  const { token } = useAuth()
  const [imageState, setImageState] = useState({
    key: '',
    objectUrl: null,
    error: false,
  })

  const requestKey = src && token ? `${token}:${src}` : ''

  useEffect(() => {
    if (!requestKey) {
      return undefined
    }

    let revoked = false
    let activeBlobUrl = null
    const controller = new AbortController()

    fetchProtectedImageBlobUrl(src, token, { signal: controller.signal })
      .then((blobUrl) => {
        if (revoked) {
          URL.revokeObjectURL(blobUrl)
          return
        }
        activeBlobUrl = blobUrl
        setImageState({ key: requestKey, objectUrl: blobUrl, error: false })
      })
      .catch((error) => {
        if (error?.name === 'AbortError' || revoked) return
        setImageState({ key: requestKey, objectUrl: null, error: true })
      })

    return () => {
      revoked = true
      controller.abort()
      if (activeBlobUrl) {
        URL.revokeObjectURL(activeBlobUrl)
      }
    }
  }, [requestKey, src, token])

  if (!requestKey) {
    return (
      fallback || (
        <div
          className={`flex items-center justify-center bg-surface-subtle text-xs text-muted ${className}`}
        >
          Image unavailable
        </div>
      )
    )
  }

  const isCurrent = imageState.key === requestKey

  if (isCurrent && imageState.objectUrl && !imageState.error) {
    return <img src={imageState.objectUrl} alt={alt} className={className} />
  }

  if (!isCurrent) {
    return (
      <div
        aria-label="Loading image"
        className={`flex items-center justify-center bg-surface-subtle ${className}`}
      >
        <span className="h-5 w-5 animate-spin rounded-full border-2 border-emerald-500 border-t-transparent" />
      </div>
    )
  }

  return (
    fallback || (
      <div
        className={`flex items-center justify-center bg-surface-subtle text-xs text-muted ${className}`}
      >
        Image unavailable
      </div>
    )
  )
}
