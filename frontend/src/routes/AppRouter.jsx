import { BrowserRouter, Route, Routes } from 'react-router-dom'
import MainLayout from '../layouts/MainLayout'
import HomePage from '../pages/HomePage'
import NotFoundPage from '../pages/NotFoundPage'
import PlaceholderPage from '../pages/PlaceholderPage'

export default function AppRouter() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<MainLayout />}>
          <Route path="/" element={<HomePage />} />
          <Route
            path="/try-on"
            element={
              <PlaceholderPage
                eyebrow="Virtual Try-On Studio"
                title="AI Try-On Workspace coming next."
                description="This workspace will connect to the Flask API and FASHN VTON v1.5 virtual try-on engine so you can save your full-body profile photograph, upload any garment image, and generate realistic results."
              />
            }
          />
          <Route
            path="/login"
            element={
              <PlaceholderPage
                eyebrow="Account Access"
                title="Sign in is arriving with Supabase Auth."
                description="User registration, login, and saved personal photo profiles will be connected in the upcoming authentication and backend phase."
              />
            }
          />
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
