import type { Message } from './types'

export interface StreamCallbacks {
  onToken: (token: string) => void
  onDone: (info?: { evalCount?: number }) => void
  onError: (message: string) => void
}

export async function streamChat(
  messages: Pick<Message, 'role' | 'content'>[],
  signal: AbortSignal,
  callbacks: StreamCallbacks,
): Promise<void> {
  let res: Response
  try {
    res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages }),
      signal,
    })
  } catch (err) {
    if ((err as Error).name === 'AbortError') return
    callbacks.onError(
      'Could not reach the server. Make sure the backend is running.',
    )
    return
  }

  if (!res.ok || !res.body) {
    let detail = `Request failed (${res.status})`
    try {
      const data = await res.json()
      if (data?.detail) detail = String(data.detail)
    } catch {
      /* ignore */
    }
    callbacks.onError(detail)
    return
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      let sep: number
      while ((sep = buffer.indexOf('\n\n')) !== -1) {
        const rawEvent = buffer.slice(0, sep)
        buffer = buffer.slice(sep + 2)
        const dataLines = rawEvent
          .split('\n')
          .filter((l) => l.startsWith('data:'))
          .map((l) => l.slice(5).trim())
        if (dataLines.length === 0) continue
        let parsed: Record<string, unknown>
        try {
          parsed = JSON.parse(dataLines.join('\n'))
        } catch {
          continue
        }
        if (typeof parsed.token === 'string') callbacks.onToken(parsed.token)
        if (parsed.done === true) {
          callbacks.onDone({
            evalCount:
              typeof parsed.eval_count === 'number'
                ? parsed.eval_count
                : undefined,
          })
          return
        }
      }
    }
    callbacks.onDone()
  } catch (err) {
    if ((err as Error).name !== 'AbortError') {
      callbacks.onError((err as Error).message)
    }
  }
}
