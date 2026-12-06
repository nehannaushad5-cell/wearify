import { BrowserRouter, Route, Routes } from 'react-router-dom'
import ProtectedRoute from '../components/ProtectedRoute'
import MainLayout from '../layouts/MainLayout'
import DashboardPage from '../pages/DashboardPage'
import GarmentsPage from '../pages/GarmentsPage'
import HomePage from '../pages/HomePage'
import LoginPage from '../pages/LoginPage'
import NotFoundPage from '../pages/NotFoundPage'
import PlaceholderPage from '../pages/PlaceholderPage'
import ProfilePage from '../pages/ProfilePage'
import RegisterPage from '../pages/RegisterPage'
import TryOnPage from '../pages/TryOnPage'

export default function AppRouter() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<MainLayout />}>
          <Route path="/" element={<HomePage />} />
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />

          <Route element={<ProtectedRoute />}>
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/profile" element={<ProfilePage />} />
            <Route path="/garments" element={<GarmentsPage />} />
            <Route path="/try-on" element={<TryOnPage />} />
          </Route>

          <Route
            path="/privacy"
            element={
              <PlaceholderPage
                eyebrow="Privacy"
                title="Privacy Policy"
                description="Your saved profile photographs and uploaded clothing images are stored privately and used solely to generate your virtual try-on previews."
              />
            }
          />
          <Route
            path="/terms"
            element={
              <PlaceholderPage
                eyebrow="Legal"
                title="Terms of Service"
                description="Wearify provides AI-generated virtual try-on previews for personal wardrobe visualization."
              />
            }
          />
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
