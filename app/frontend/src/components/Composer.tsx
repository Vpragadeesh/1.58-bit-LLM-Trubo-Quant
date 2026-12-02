import { useEffect, useRef, useState } from 'react'
import { AttachIcon, MicIcon, SendIcon, StopIcon } from './Icons'

interface ComposerProps {
  onSend: (text: string) => void
  onStop: () => void
  streaming: boolean
  autoFocus?: boolean
  placeholder?: string
}

export default function Composer({
  onSend,
  onStop,
  streaming,
  autoFocus = false,
  placeholder = 'Ask anything',
}: ComposerProps) {
  const [text, setText] = useState('')
  const ref = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    if (autoFocus) ref.current?.focus()
  }, [autoFocus])

  useEffect(() => {
    if (!streaming && ref.current && document.activeElement === ref.current)
      ref.current.focus()
  }, [streaming])

  const submit = () => {
    const trimmed = text.trim()
    if (!trimmed || streaming) return
    onSend(trimmed)
    setText('')
  }

  return (
    <div className="w-full">
      <div className="flex items-end gap-2 rounded-[28px] bg-composer px-4 py-3 shadow-[0_2px_12px_rgba(0,0,0,0.35)] ring-1 ring-white/5 transition-shadow focus-within:shadow-[0_4px_20px_rgba(0,0,0,0.45)]">
        <button
          title="Attach files"
          className="mb-0.5 rounded-full p-1.5 text-text-secondary transition-colors hover:bg-white/10 hover:text-text-primary"
        >
          <AttachIcon />
        </button>
        <textarea
          ref={ref}
          rows={1}
          value={text}
          placeholder={placeholder}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
          className="max-h-[200px] min-h-[24px] flex-1 resize-none bg-transparent py-1 text-[16px] leading-relaxed text-text-primary outline-none placeholder:text-text-secondary/80"
        />
        <button
          title="Dictate"
          className="mb-0.5 rounded-full p-1.5 text-text-secondary transition-colors hover:bg-white/10 hover:text-text-primary"
        >
          <MicIcon />
        </button>
        {streaming ? (
          <button
            onClick={onStop}
            title="Stop generating"
            className="mb-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-text-primary text-black transition-transform hover:scale-105"
          >
            <StopIcon />
          </button>
        ) : (
          <button
            onClick={submit}
            disabled={!text.trim()}
            title="Send"
            className="mb-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-all enabled:bg-text-primary enabled:text-black enabled:hover:scale-105 disabled:cursor-not-allowed disabled:bg-white/10 disabled:text-text-secondary/50"
          >
            <SendIcon />
          </button>
        )}
      </div>
      <p className="pt-2 pb-1 text-center text-xs text-text-secondary/60">
        Ternary Bonsai can make mistakes. Check important info.
      </p>
    </div>
  )
}
