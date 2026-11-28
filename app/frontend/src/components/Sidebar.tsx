import { useState } from 'react'
import type { Conversation } from '../types'
import {
  NewChatIcon,
  OpenAILogo,
  SearchIcon,
  SidebarIcon,
  TrashIcon,
} from './Icons'

interface SidebarProps {
  open: boolean
  conversations: Conversation[]
  activeId: string | null
  onToggle: () => void
  onNewChat: () => void
  onSelect: (id: string) => void
  onDelete: (id: string) => void
}

export default function Sidebar({
  open,
  conversations,
  activeId,
  onToggle,
  onNewChat,
  onSelect,
  onDelete,
}: SidebarProps) {
  const [query, setQuery] = useState('')
  const [searchOpen, setSearchOpen] = useState(false)
  const filtered = conversations.filter((c) =>
    c.title.toLowerCase().includes(query.trim().toLowerCase()),
  )

  return (
    <aside
      className={`flex h-full flex-col bg-sidebar text-text-primary transition-[width] duration-200 ease-in-out ${
        open ? 'w-[260px]' : 'w-0'
      } overflow-hidden`}
    >
      <div className="flex w-[260px] flex-col h-full">
        <div className="flex items-center justify-between px-3 py-2.5">
          <button
            onClick={onToggle}
            title="Close sidebar"
            className="rounded-lg p-1.5 text-text-secondary transition-colors hover:bg-sidebar-hover hover:text-text-primary"
          >
            <SidebarIcon />
          </button>
          <span className="text-text-secondary">
            <OpenAILogo className="h-7 w-7" />
          </span>
        </div>

        <div className="px-3 pb-1">
          <button
            onClick={onNewChat}
            title="New chat"
            className="flex w-full items-center gap-2.5 rounded-lg px-2 py-2 text-sm transition-colors hover:bg-sidebar-hover"
          >
            <span className="text-text-primary">
              <NewChatIcon />
            </span>
            New chat
          </button>
          {searchOpen ? (
            <div className="mt-0.5 flex items-center gap-2 rounded-lg bg-white/5 px-2">
              <span className="text-text-secondary">
                <SearchIcon className="h-4 w-4" />
              </span>
              <input
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onBlur={() => {
                  if (!query.trim()) setSearchOpen(false)
                }}
                placeholder="Search chats"
                className="w-full bg-transparent py-2 text-sm text-text-primary outline-none placeholder:text-text-secondary/70"
              />
            </div>
          ) : (
            <button
              onClick={() => setSearchOpen(true)}
              className="mt-0.5 flex w-full items-center gap-2.5 rounded-lg px-2 py-2 text-sm transition-colors hover:bg-sidebar-hover"
            >
              <SearchIcon />
              Search chats
            </button>
          )}
        </div>

        <nav className="mt-3 flex-1 space-y-0.5 overflow-y-auto px-3 pb-2">
          {filtered.length > 0 && (
            <p className="px-2 pb-1 pt-2 text-xs font-medium text-text-secondary/70">
              Chats
            </p>
          )}
          {filtered.map((c) => (
            <div
              key={c.id}
              onClick={() => onSelect(c.id)}
              className={`group flex cursor-pointer items-center rounded-lg pr-1 text-sm ${
                c.id === activeId
                  ? 'bg-sidebar-hover'
                  : 'hover:bg-sidebar-hover/60'
              }`}
            >
              <span className="flex-1 truncate px-2 py-2">{c.title}</span>
              <button
                title="Delete chat"
                onClick={(e) => {
                  e.stopPropagation()
                  onDelete(c.id)
                }}
                className="ml-1 hidden rounded-md p-1.5 text-text-secondary hover:bg-white/10 hover:text-text-primary group-hover:block"
              >
                <TrashIcon />
              </button>
            </div>
          ))}
          {filtered.length === 0 && (
            <p className="px-2 pt-4 text-xs text-text-secondary/60">
              No chats found.
            </p>
          )}
        </nav>

        <div className="border-t border-white/5 p-3">
          <button className="flex w-full items-center gap-2.5 rounded-lg px-2 py-2 text-sm transition-colors hover:bg-sidebar-hover">
            <span className="flex h-6 w-6 items-center justify-center rounded-full bg-gradient-to-br from-emerald-400 to-sky-500 text-[11px] font-semibold text-black/80">
              P
            </span>
            Pragadeesh
          </button>
        </div>
      </div>
    </aside>
  )
}
