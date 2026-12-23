const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '/api').replace(
  /\/+$/,
  '',
)

export class ApiError extends Error {
  constructor(message, { status = 500, code = 'request_failed', details = null } = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.details = details
  }
}

export function resolveApiUrl(path) {
  if (!path) return ''
  if (path.startsWith('http://') || path.startsWith('https://')) {
    return path
  }
  const normalizedPath = path.startsWith('/') ? path : `/${path}`
  if (normalizedPath.startsWith('/api/')) {
    return `${API_BASE_URL}${normalizedPath.slice(4)}`
  }
  if (normalizedPath === '/api') {
    return API_BASE_URL
  }
  return `${API_BASE_URL}${normalizedPath}`
}

/**
 * Perform a JSON request against the Wearify Flask backend API.
 * @param {string} path - Endpoint path relative to API_BASE_URL (e.g. '/auth/login')
 * @param {RequestInit & { token?: string | null }} [options]
 */
export async function apiRequest(path, { token, headers, ...options } = {}) {
  const isFormData =
    typeof FormData !== 'undefined' && options.body instanceof FormData

  const requestHeaders = {
    ...(isFormData ? {} : { 'Content-Type': 'application/json' }),
    ...headers,
  }

  if (token) {
    requestHeaders.Authorization = `Bearer ${token}`
  }

  let response
  try {
    response = await fetch(resolveApiUrl(path), {
      headers: requestHeaders,
      ...options,
    })
  } catch (error) {
    if (error?.name === 'AbortError') {
      throw error
    }
    throw new ApiError(
      'Unable to reach the Wearify server. Please check that the backend is running.',
      { status: 0, code: 'network_error' },
    )
  }

  let payload
  try {
    payload = await response.json()
  } catch {
    payload = null
  }

  if (!response.ok) {
    const errorBody = payload?.error || {}
    throw new ApiError(
      errorBody.message || `Request failed with status ${response.status}.`,
      {
        status: response.status,
        code: errorBody.code || 'request_failed',
        details: errorBody.details || null,
      },
    )
  }

  return payload
}

/**
 * Upload multipart FormData with real upload progress notifications via XMLHttpRequest.
 */
export function uploadMultipartWithProgress(
  path,
  { formData, token, onProgress } = {},
) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', resolveApiUrl(path))

    if (token) {
      xhr.setRequestHeader('Authorization', `Bearer ${token}`)
    }

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && typeof onProgress === 'function') {
        const percent = Math.min(
          100,
          Math.max(0, Math.round((event.loaded / event.total) * 100)),
        )
        onProgress(percent)
      }
    }

    xhr.onload = () => {
      let payload
      try {
        payload = xhr.responseText ? JSON.parse(xhr.responseText) : null
      } catch {
        payload = null
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        if (typeof onProgress === 'function') {
          onProgress(100)
        }
        resolve(payload)
        return
      }

      const errorBody = payload?.error || {}
      reject(
        new ApiError(
          errorBody.message || `Upload failed with status ${xhr.status}.`,
          {
            status: xhr.status,
            code: errorBody.code || 'upload_failed',
            details: errorBody.details || null,
          },
        ),
      )
    }

    xhr.onerror = () => {
      reject(
        new ApiError(
          'Network error while uploading image. Please verify the backend is running.',
          { status: 0, code: 'network_error' },
        ),
      )
    }

    xhr.onabort = () => {
      reject(new ApiError('Upload was cancelled.', { status: 0, code: 'aborted' }))
    }

    xhr.send(formData)
  })
}

export async function fetchProtectedImageBlobUrl(path, token, { signal } = {}) {
  const response = await fetch(resolveApiUrl(path), {
    method: 'GET',
    headers: token ? { Authorization: `Bearer ${token}` } : {},
    signal,
  })

  if (!response.ok) {
    throw new ApiError(`Unable to load image (${response.status}).`, {
      status: response.status,
      code: 'image_fetch_failed',
    })
  }

  const blob = await response.blob()
  return URL.createObjectURL(blob)
}

export function checkHealth() {
  return apiRequest('/health')
}

export function registerAccount({ username, email, password }) {
  return apiRequest('/auth/register', {
    method: 'POST',
    body: JSON.stringify({ username, email, password }),
  })
}

export function loginAccount({ email, password }) {
  return apiRequest('/auth/login', {
    method: 'POST',
    body: JSON.stringify({ email, password }),
  })
}

export function logoutAccount(token) {
  return apiRequest('/auth/logout', {
    method: 'POST',
    token,
  })
}

export function fetchCurrentUser(token) {
  return apiRequest('/auth/me', {
    method: 'GET',
    token,
  })
}

export function fetchProfile(token) {
  return apiRequest('/profile', {
    method: 'GET',
    token,
  })
}

export function updateProfile(token, updates) {
  return apiRequest('/profile', {
    method: 'PATCH',
    token,
    body: JSON.stringify(updates),
  })
}

export function uploadAvatar(token, file, onProgress) {
  const formData = new FormData()
  formData.append('image', file)
  return uploadMultipartWithProgress('/profile/avatar', {
    formData,
    token,
    onProgress,
  })
}

export function deleteAvatar(token) {
  return apiRequest('/profile/avatar', {
    method: 'DELETE',
    token,
  })
}

export function fetchUserPhotos(token, category = '') {
  const query = category ? `?category=${encodeURIComponent(category)}` : ''
  return apiRequest(`/profile/photos${query}`, {
    method: 'GET',
    token,
  })
}

export function uploadUserPhoto(
  token,
  { file, category, setAsPrimary = false, onProgress },
) {
  const formData = new FormData()
  formData.append('image', file)
  formData.append('category', category)
  if (setAsPrimary) {
    formData.append('set_as_primary', 'true')
  }
  return uploadMultipartWithProgress('/profile/photos', {
    formData,
    token,
    onProgress,
  })
}

export function setPrimaryPhoto(token, photoId) {
  return apiRequest(`/profile/photos/${encodeURIComponent(photoId)}/primary`, {
    method: 'PATCH',
    token,
  })
}

export function deleteUserPhoto(token, photoId) {
  return apiRequest(`/profile/photos/${encodeURIComponent(photoId)}`, {
    method: 'DELETE',
    token,
  })
}

export function fetchGarments(token, category = '') {
  const query = category ? `?category=${encodeURIComponent(category)}` : ''
  return apiRequest(`/garments${query}`, {
    method: 'GET',
    token,
  })
}

export function fetchGarmentDetail(token, garmentId) {
  return apiRequest(`/garments/${encodeURIComponent(garmentId)}`, {
    method: 'GET',
    token,
  })
}

export function uploadGarment(
  token,
  {
    file,
    category,
    name = '',
    garmentPhotoType = 'auto',
    processAsync = false,
    onProgress,
  },
) {
  const formData = new FormData()
  formData.append('image', file)
  formData.append('category', category)
  if (name.trim()) {
    formData.append('name', name.trim())
  }
  if (garmentPhotoType) {
    formData.append('garment_photo_type', garmentPhotoType)
  }
  if (processAsync) {
    formData.append('process_async', 'true')
  }
  return uploadMultipartWithProgress('/garments', {
    formData,
    token,
    onProgress,
  })
}

export function deleteGarment(token, garmentId) {
  return apiRequest(`/garments/${encodeURIComponent(garmentId)}`, {
    method: 'DELETE',
    token,
  })
}

export function submitTryOnJob(token, payload) {
  return apiRequest('/tryon', {
    method: 'POST',
    token,
    body: JSON.stringify(payload),
  })
}

export function fetchTryOnJob(token, jobId, { signal } = {}) {
  return apiRequest(`/tryon/${encodeURIComponent(jobId)}`, {
    method: 'GET',
    token,
    signal,
  })
}

export function fetchTryOnHistory(token, { status = '', limit = 20, signal } = {}) {
  const params = new URLSearchParams()
  if (status) {
    params.set('status', status)
  }
  if (limit) {
    params.set('limit', String(limit))
  }
  const query = params.toString()
  return apiRequest(`/tryon/history${query ? `?${query}` : ''}`, {
    method: 'GET',
    token,
    signal,
  })
}

export function deleteTryOnJob(token, jobId) {
  return apiRequest(`/tryon/${encodeURIComponent(jobId)}`, {
    method: 'DELETE',
    token,
  })
}

export async function downloadProtectedAsset(token, path, filename = 'wearify-tryon.png') {
  const response = await fetch(resolveApiUrl(path), {
    method: 'GET',
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  })

  if (!response.ok) {
    throw new ApiError(`Unable to download image (${response.status}).`, {
      status: response.status,
      code: 'download_failed',
    })
  }

  const blob = await response.blob()
  const objectUrl = URL.createObjectURL(blob)
  try {
    const anchor = document.createElement('a')
    anchor.href = objectUrl
    anchor.download = filename
    document.body.appendChild(anchor)
    anchor.click()
    anchor.remove()
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000)
  }
}
