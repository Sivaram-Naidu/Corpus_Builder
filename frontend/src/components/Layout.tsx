import { NavLink, Outlet } from 'react-router-dom'
import { Blocks, FolderOpen, FolderPlus, Layers, LayoutDashboard, Settings } from 'lucide-react'
import { cx } from './ui'

const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/projects', label: 'Projects', icon: FolderOpen, end: true },
  { to: '/projects/new', label: 'New Project', icon: FolderPlus, end: true },
  { to: '/integrations', label: 'Integrations', icon: Blocks, end: true },
  { to: '/settings', label: 'Settings', icon: Settings, end: true },
]

export function Layout() {
  return (
    <div className="flex min-h-screen">
      <aside className="fixed inset-y-0 left-0 hidden w-60 flex-col border-r border-slate-200 bg-white md:flex">
        <div className="flex items-center gap-2.5 px-5 py-5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white">
            <Layers className="h-4.5 w-4.5" />
          </div>
          <div>
            <div className="text-sm font-semibold text-slate-900">CorpusForge</div>
            <div className="text-[11px] text-slate-500">LLM dataset preparation</div>
          </div>
        </div>
        <nav className="flex-1 space-y-0.5 px-3">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                cx(
                  'flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors',
                  isActive ? 'bg-indigo-50 text-indigo-700' : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900',
                )
              }
            >
              <Icon className="h-4 w-4" />
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="border-t border-slate-100 px-5 py-4 text-[11px] leading-relaxed text-slate-400">
          Phase 8 · Docling · IBM DPK · HF Datasets · Synthetic Data Kit · MLX LM &amp; Unsloth kits
        </div>
      </aside>

      <header className="fixed inset-x-0 top-0 z-10 flex items-center gap-4 border-b border-slate-200 bg-white px-4 py-3 md:hidden">
        <Layers className="h-5 w-5 text-indigo-600" />
        {NAV.map(({ to, label, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) => cx('text-sm', isActive ? 'font-semibold text-indigo-700' : 'text-slate-600')}
          >
            {label}
          </NavLink>
        ))}
      </header>

      <main className="min-w-0 flex-1 px-4 pb-12 pt-20 md:ml-60 md:px-8 md:pt-8">
        <div className="mx-auto max-w-7xl">
          <Outlet />
        </div>
      </main>
    </div>
  )
}
