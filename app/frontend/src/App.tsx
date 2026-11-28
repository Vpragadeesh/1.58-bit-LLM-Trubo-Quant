import { useCallback, useEffect, useRef, useState } from 'react'
import Sidebar from './components/Sidebar'
import ChatMessage from './components/ChatMessage'
import Composer from './components/Composer'
import Welcome from './components/Welcome'
import { NewChatIcon, SidebarIcon } from './components/Icons'
import { streamChat } from './api'
import type { Conversation, Message } from './types'

const STORAGE_KEY = 'chatgpt-clone-conversations'

const uid = () =>
  `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`

function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [conversations, setConversations] =
    useState<Conversation[]>(loadConversations)
  const [activeId, setActiveId] = useState<string | null>(null)
  const [streaming, setStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const stickToBottomRef = useRef(true)

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations))
  }, [conversations])

  const activeConversation = conversations.find((c) => c.id === activeId)
  const messages = activeConversation?.messages ?? []

  const onScroll = () => {
    const el = scrollRef.current
    if (!el) return
    stickToBottomRef.current =
      el.scrollHeight - el.scrollTop - el.clientHeight < 80
  }

  useEffect(() => {
    if (stickToBottomRef.current && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  })

  const updateConversation = useCallback(
    (id: string, updater: (c: Conversation) => Conversation) => {
      setConversations((prev) =>
        prev.map((c) => (c.id === id ? updater(c) : c)),
      )
    },
    [],
  )

  const runStream = useCallback(
    (convId: string, history: Message[]) => {
      const controller = new AbortController()
      abortRef.current = controller
      setStreaming(true)
      setError(null)
      stickToBottomRef.current = true

      streamChat(
        history.map(({ role, content }) => ({ role, content })),
        controller.signal,
        {
          onToken: (token) => {
            updateConversation(convId, (c) => {
              const msgs = [...c.messages]
              const last = msgs[msgs.length - 1]
              if (last && last.role === 'assistant')
                msgs[msgs.length - 1] = { ...last, content: last.content + token }
              else
                msgs.push({ id: uid(), role: 'assistant', content: token })
              return { ...c, messages: msgs }
            })
          },
          onDone: () => setStreaming(false),
          onError: (msg) => {
            setError(msg)
            setStreaming(false)
          },
        },
      )
    },
    [updateConversation],
  )

  const handleSend = (text: string) => {
    let convId = activeId
    let userMsg: Message = { id: uid(), role: 'user', content: text }
    let history: Message[]

    if (!convId || !conversations.some((c) => c.id === convId)) {
      convId = uid()
      const conv: Conversation = {
        id: convId,
        title: text.slice(0, 42) + (text.length > 42 ? '…' : ''),
        messages: [userMsg],
        createdAt: Date.now(),
      }
      history = [...conv.messages]
      setConversations((prev) => [conv, ...prev])
      setActiveId(convId)
    } else {
      history = [
        ...(conversations.find((c) => c.id === convId)?.messages ?? []),
        userMsg,
      ]
      updateConversation(convId, (c) => ({
        ...c,
        messages: [...c.messages, userMsg],
      }))
    }
    runStream(convId, history)
  }

  const handleStop = () => {
    abortRef.current?.abort()
    setStreaming(false)
  }

  const handleRegenerate = () => {
    if (!activeId || streaming) return
    const conv = conversations.find((c) => c.id === activeId)
    if (!conv) return
    let msgs = [...conv.messages]
    while (msgs.length > 0 && msgs[msgs.length - 1].role === 'assistant')
      msgs.pop()
    if (msgs.length === 0) return
    updateConversation(activeId, (c) => ({ ...c, messages: msgs }))
    runStream(activeId, msgs)
  }

  const handleNewChat = () => {
    handleStop()
    setActiveId(null)
  }

  const handleDelete = (id: string) => {
    setConversations((prev) => prev.filter((c) => c.id !== id))
    if (activeId === id) {
      handleStop()
      setActiveId(null)
    }
  }

  const hasMessages = messages.length > 0

  return (
    <div className="flex h-full bg-main text-text-primary">
      <Sidebar
        open={sidebarOpen}
        conversations={conversations}
        activeId={activeId}
        onToggle={() => setSidebarOpen(false)}
        onNewChat={handleNewChat}
        onSelect={(id) => {
          handleStop()
          setActiveId(id)
        }}
        onDelete={handleDelete}
      />

      <main className="relative flex min-w-0 flex-1 flex-col">
        <header className="absolute inset-x-0 top-0 z-10 flex items-center justify-between px-3 py-2.5">
          <div className="flex items-center gap-1">
            {!sidebarOpen && (
              <>
                <button
                  onClick={() => setSidebarOpen(true)}
                  title="Open sidebar"
                  className="rounded-lg p-2 text-text-secondary transition-colors hover:bg-white/10 hover:text-text-primary"
                >
                  <SidebarIcon />
                </button>
                <button
                  onClick={handleNewChat}
                  title="New chat"
                  className="rounded-lg p-2 text-text-secondary transition-colors hover:bg-white/10 hover:text-text-primary"
                >
                  <NewChatIcon />
                </button>
              </>
            )}
            <div className="flex items-center gap-1 rounded-xl px-3 py-1.5 text-[16px] font-medium text-text-primary">
              ChatGPT <span className="text-text-secondary">1.58</span>
            </div>
          </div>
          <button
            title="Profile"
            className="mr-1 flex h-8 w-8 items-center justify-center rounded-full bg-gradient-to-br from-emerald-400 to-sky-500 text-xs font-semibold text-black/80 transition-opacity hover:opacity-85"
          >
            P
          </button>
        </header>

        {hasMessages ? (
          <>
            <div
              ref={scrollRef}
              onScroll={onScroll}
              className="flex-1 overflow-y-auto pt-14"
            >
              <div className="mx-auto max-w-3xl pb-4">
                {messages.map((m, i) => (
                  <ChatMessage
                    key={m.id}
                    message={m}
                    streaming={
                      streaming &&
                      i === messages.length - 1 &&
                      m.role === 'assistant'
                    }
                    onRegenerate={
                      i === messages.length - 1 && m.role === 'assistant'
                        ? handleRegenerate
                        : undefined
                    }
                  />
                ))}
              </div>
            </div>
            <div className="px-3 pb-3">
              <div className="mx-auto max-w-3xl">
                {error && (
                  <p className="mb-2 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-2 text-sm text-red-300">
                    {error}
                  </p>
                )}
                <Composer
                  onSend={handleSend}
                  onStop={handleStop}
                  streaming={streaming}
                  autoFocus
                />
              </div>
            </div>
          </>
        ) : (
          <div className="flex flex-1 flex-col items-center justify-center px-4">
            <div className="w-full max-w-3xl">
              <Welcome />
              {error && (
                <p className="mb-2 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-2 text-center text-sm text-red-300">
                  {error}
                </p>
              )}
              <Composer
                onSend={handleSend}
                onStop={handleStop}
                streaming={streaming}
                autoFocus
              />
            </div>
          </div>
        )}
      </main>
    </div>
  )
}
