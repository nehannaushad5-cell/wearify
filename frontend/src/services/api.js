const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api'

/**
 * Perform a JSON request against the Flask backend API.
 * @param {string} path - Endpoint path relative to API_BASE_URL (e.g. '/health')
 * @param {RequestInit} [options]
 */
export async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
    ...options,
  })

  if (!response.ok) {
    const errorText = await response.text()
    throw new Error(errorText || `Request failed with status ${response.status}`)
  }

  return response.json()
}

export function checkHealth() {
  return apiRequest('/health')
}
