import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  fetchCurrentUser,
  loginAccount,
  logoutAccount,
  registerAccount,
} from '../services/api'
import { AuthContext } from './auth-context'

const TOKEN_STORAGE_KEY = 'wearify_access_token'

function readStoredToken() {
  try {
    return window.localStorage.getItem(TOKEN_STORAGE_KEY)
  } catch {
    return null
  }
}

function writeStoredToken(token) {
  try {
    if (token) {
      window.localStorage.setItem(TOKEN_STORAGE_KEY, token)
    } else {
      window.localStorage.removeItem(TOKEN_STORAGE_KEY)
    }
  } catch {
    // Ignore storage write errors in restricted browser contexts
  }
}

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() => readStoredToken())
  const [user, setUser] = useState(null)
  const [isInitializing, setIsInitializing] = useState(() => Boolean(readStoredToken()))

  const clearSession = useCallback(() => {
    writeStoredToken(null)
    setToken(null)
    setUser(null)
  }, [])

  useEffect(() => {
    let isMounted = true

    async function hydrateSession() {
      const storedToken = readStoredToken()
      if (!storedToken) {
        if (isMounted) {
          setIsInitializing(false)
        }
        return
      }

      try {
        const response = await fetchCurrentUser(storedToken)
        if (isMounted) {
          setToken(storedToken)
          setUser(response?.data?.user ?? null)
        }
      } catch {
        if (isMounted) {
          clearSession()
        }
      } finally {
        if (isMounted) {
          setIsInitializing(false)
        }
      }
    }

    hydrateSession()
    return () => {
      isMounted = false
    }
  }, [clearSession])

  const login = useCallback(async ({ email, password }) => {
    const response = await loginAccount({ email, password })
    const nextToken = response?.data?.access_token
    const nextUser = response?.data?.user

    if (!nextToken || !nextUser) {
      throw new Error('Unexpected authentication response from server.')
    }

    writeStoredToken(nextToken)
    setToken(nextToken)
    setUser(nextUser)
    return response
  }, [])

  const register = useCallback(async ({ username, email, password }) => {
    const response = await registerAccount({ username, email, password })
    const nextToken = response?.data?.access_token
    const nextUser = response?.data?.user

    if (!nextToken || !nextUser) {
      throw new Error('Unexpected registration response from server.')
    }

    writeStoredToken(nextToken)
    setToken(nextToken)
    setUser(nextUser)
    return response
  }, [])

  const logout = useCallback(async () => {
    const activeToken = token || readStoredToken()
    try {
      if (activeToken) {
        await logoutAccount(activeToken)
      }
    } catch {
      // Clear local session even if token already expired or was revoked
    } finally {
      clearSession()
    }
  }, [token, clearSession])

  const updateUser = useCallback((nextUser) => {
    if (nextUser) {
      setUser(nextUser)
    }
  }, [])

  const value = useMemo(
    () => ({
      user,
      token,
      isAuthenticated: Boolean(user && token),
      isInitializing,
      login,
      register,
      logout,
      updateUser,
    }),
    [user, token, isInitializing, login, register, logout, updateUser],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
