import { Link, Route, Routes, useParams } from 'react-router-dom'
import { Layout } from './components/Layout'
import { EmptyState, Button } from './components/ui'
import { DashboardPage } from './pages/DashboardPage'
import { IntegrationsPage } from './pages/IntegrationsPage'
import { NewProjectPage } from './pages/NewProjectPage'
import { ProjectDetailPage } from './pages/ProjectDetailPage'
import { SettingsPage } from './pages/SettingsPage'

/** Remount per project so no state (pending uploads, filters) carries across projects. */
function KeyedProjectDetail() {
  const { projectId } = useParams()
  return <ProjectDetailPage key={projectId} />
}
import { ProjectsPage } from './pages/ProjectsPage'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<DashboardPage />} />
        <Route path="projects" element={<ProjectsPage />} />
        <Route path="projects/new" element={<NewProjectPage />} />
        <Route path="projects/:projectId" element={<KeyedProjectDetail />} />
        <Route path="integrations" element={<IntegrationsPage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route
          path="*"
          element={
            <EmptyState
              title="Page not found"
              action={
                <Link to="/">
                  <Button variant="secondary">Back to dashboard</Button>
                </Link>
              }
            />
          }
        />
      </Route>
    </Routes>
  )
}
