import { BonsaiLogo } from './Icons'

export default function Welcome() {
  return (
    <div className="flex flex-col items-center pb-8 pt-6 text-center">
      <div className="flex h-12 w-12 items-center justify-center rounded-full border border-border-chat/60 shadow-sm">
        <BonsaiLogo className="h-7 w-7" />
      </div>
      <h1 className="mt-5 text-[28px] font-normal tracking-tight text-text-primary">
        What can I help with?
      </h1>
    </div>
  )
}
