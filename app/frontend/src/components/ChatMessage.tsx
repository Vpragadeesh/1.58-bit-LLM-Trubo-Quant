import { useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeHighlight from 'rehype-highlight'
import type { Message } from '../types'
import {
  BonsaiLogo,
  CheckIcon,
  CopyIcon,
  RefreshIcon,
  ThumbDownIcon,
  ThumbUpIcon,
} from './Icons'

type PreProps = React.ClassAttributes<HTMLPreElement> &
  React.HTMLAttributes<HTMLPreElement> & { children?: React.ReactNode }

function extractText(node: React.ReactNode): string {
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(extractText).join('')
  if (node && typeof node === 'object' && 'props' in node) {
    return extractText(
      (node as { props: { children?: React.ReactNode } }).props.children,
    )
  }
  return ''
}

function detectLanguage(children: React.ReactNode): string {
  if (children && typeof children === 'object' && 'props' in children) {
    const className =
      (children as { props: { className?: string } }).props.className ?? ''
    const match = /language-(\w+)/.exec(className)
    if (match) return match[1]
  }
  return 'code'
}

function CodeBlock({ children }: PreProps) {
  const [copied, setCopied] = useState(false)

  const handleCopy = () => {
    navigator.clipboard.writeText(extractText(children)).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    })
  }

  return (
    <div className="my-4 overflow-hidden rounded-2xl border border-border-chat/60 bg-[#0d0d0d]">
      <div className="flex items-center justify-between bg-[#2f2f2f] px-4 py-2 text-xs text-text-secondary">
        <span>{detectLanguage(children)}</span>
        <button
          onClick={handleCopy}
          className="flex items-center gap-1.5 rounded px-1 py-0.5 transition-colors hover:text-text-primary"
        >
          {copied ? <CheckIcon /> : <CopyIcon />}
          {copied ? 'Copied!' : 'Copy code'}
        </button>
      </div>
      <pre>{children}</pre>
    </div>
  )
}

interface ChatMessageProps {
  message: Message
  streaming?: boolean
  onRegenerate?: () => void
}

export default function ChatMessage({
  message,
  streaming = false,
  onRegenerate,
}: ChatMessageProps) {
  const [copied, setCopied] = useState(false)
  const [feedback, setFeedback] = useState<'up' | 'down' | null>(null)

  if (message.role === 'user') {
    return (
      <div className="message-enter flex justify-end px-4 py-3">
        <div className="max-w-[70%] whitespace-pre-wrap rounded-3xl bg-bubble-user px-5 py-2.5 text-[15px] leading-relaxed text-text-primary">
          {message.content}
        </div>
      </div>
    )
  }

  const actionBtn =
    'rounded-lg p-1.5 text-text-secondary transition-colors hover:bg-white/10 hover:text-text-primary'

  return (
    <div className="message-enter group flex gap-4 px-4 py-3">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-border-chat/70 bg-main">
        <BonsaiLogo className="h-4 w-4" />
      </div>
      <div className="min-w-0 flex-1 pt-0.5">
        <div className="markdown-body text-[15px] text-text-primary">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            rehypePlugins={[rehypeHighlight]}
            components={{ pre: CodeBlock }}
          >
            {message.content}
          </ReactMarkdown>
          {streaming && <span className="typing-caret" />}
        </div>
        {!streaming && (
          <div className="mt-1.5 flex items-center gap-0.5 opacity-0 transition-opacity group-hover:opacity-100">
            <button
              title="Copy"
              onClick={() => {
                navigator.clipboard.writeText(message.content)
                setCopied(true)
                setTimeout(() => setCopied(false), 1500)
              }}
              className={actionBtn}
            >
              {copied ? <CheckIcon /> : <CopyIcon />}
            </button>
            <button
              title="Good response"
              onClick={() => setFeedback(feedback === 'up' ? null : 'up')}
              className={`${actionBtn} ${
                feedback === 'up' ? 'text-text-primary' : ''
              }`}
            >
              <ThumbUpIcon />
            </button>
            <button
              title="Bad response"
              onClick={() => setFeedback(feedback === 'down' ? null : 'down')}
              className={`${actionBtn} ${
                feedback === 'down' ? 'text-text-primary' : ''
              }`}
            >
              <ThumbDownIcon />
            </button>
            {onRegenerate && (
              <button
                title="Regenerate"
                onClick={onRegenerate}
                className={actionBtn}
              >
                <RefreshIcon />
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
