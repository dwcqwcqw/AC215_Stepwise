import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

export const cn = (...inputs: ClassValue[]) => twMerge(clsx(inputs));

export function MIcon({ name, size = 16, className = '' }: { name: string; size?: number; className?: string }) {
  return <span aria-hidden="true" className={cn('material-symbols-rounded', className)} style={{
    fontSize: size, fontVariationSettings: `"FILL" 0, "wght" 400, "GRAD" 0, "opsz" ${size}`,
  }}>{name}</span>;
}

function FadeUp({ children, delay = 0, className }: { children: ReactNode; delay?: number; className?: string }) {
  const reduced = useReducedMotion();
  return <motion.div className={className} initial={{ opacity: 0, y: reduced ? 0 : 24 }}
    whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.3 }}
    transition={{ duration: reduced ? 0 : 0.6, delay: reduced ? 0 : delay, ease: [0.22, 1, 0.36, 1] }}>
    {children}
  </motion.div>;
}

function SpotlightBorder({ children, className, radius, size, intensity }: {
  children: ReactNode; className?: string; radius: 'full' | 'xl' | '2xl' | '3xl'; size: number; intensity: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    function move(event: MouseEvent) {
      const node = ref.current;
      if (!node) return;
      const bounds = node.getBoundingClientRect();
      node.style.setProperty('--spot-x', `${event.clientX - bounds.left}px`);
      node.style.setProperty('--spot-y', `${event.clientY - bounds.top}px`);
    }
    window.addEventListener('mousemove', move, { passive: true });
    return () => window.removeEventListener('mousemove', move);
  }, []);
  const radii = { full: 'rounded-full', xl: 'rounded-xl', '2xl': 'rounded-2xl', '3xl': 'rounded-3xl' };
  const overlay: CSSProperties = {
    background: `radial-gradient(${size}px circle at var(--spot-x,-200px) var(--spot-y,-200px), rgba(255,255,255,${intensity}), rgba(255,255,255,0) 60%)`,
    padding: '1px',
    WebkitMask: 'linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0)',
    WebkitMaskComposite: 'xor',
    maskComposite: 'exclude',
  };
  return <div ref={ref} className={cn('relative', radii[radius], className)}>
    {children}<span aria-hidden="true" className="pointer-events-none absolute inset-0 z-10 rounded-[inherit]" style={overlay} />
  </div>;
}

const assets = 'https://miptxtnhvjrkpmnjgdhk.supabase.co/storage/v1/object/public/training-assets/landing';
const cloud = 'https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P';
const playIcon = `${assets}/play_icon.svg`;
const cover = (index: number) => `${assets}/module-cover-${index + 1}.png`;
const image = (file: string) => `https://images.higgs.ai/?default=1&output=webp&url=${encodeURIComponent(`${cloud}/${file}`)}&w=1280&q=85`;
const tabs = [
  { label: 'Your Draft', icon: 'edit_note', image: image('hf_20260521_222821_06fd2e74-16a5-4e7f-90ed-14e6760e7edb.png'), caption: 'Start with an IELTS Task 2 question and write in your own voice.' },
  { label: 'Feedback', icon: 'fact_check', image: image('hf_20260521_222901_b133c5f0-191c-4285-a018-a68fd9c9f5ac.png'), caption: 'See your four band estimates and revise with examples from your draft.' },
  { label: 'Your Goals', icon: 'track_changes', image: image('hf_20260521_225713_3226e3ad-3364-42b1-99bd-ed82005c0524.png'), caption: 'Choose a target band and decide which ideas to carry into the reference essay.' },
  { label: 'Model Essay', icon: 'auto_awesome', image: image('hf_20260521_222832_223716d0-9b6c-4c48-98a6-a5e3c02e2962.png'), caption: 'Compare a model essay with its commentary and jump from marked text to feedback.' },
];

const cardStyle = 'min-w-0 overflow-hidden rounded-xl border border-white/10 bg-white/[0.04]';
const criterionCards = [
  ['Overall feedback', 'One priority for your next draft'], ['Task Response', 'Address the whole question'],
  ['Coherence and Cohesion', 'Organize and connect ideas'], ['Lexical Resource', 'Choose precise vocabulary'],
  ['Grammatical Range and Accuracy', 'Use varied, accurate sentences'], ['Revision examples', 'Compare original and suggested wording'],
];
const goalCards = [
  ['Target band', 'Set the level to work toward'], ['Your position', 'Keep your stance or explore a new one'],
  ['Ideas and examples', 'Decide what the reference essay should develop'], ['Task 2 question', 'Keep the original writing task in view'],
  ['IELTS descriptors', 'Use the four official criteria as guidance'], ['Reference essay', 'See how your ideas could be developed'],
];
const modelCards = ['Model essay', 'Overall feedback', 'Task Response', 'Coherence and Cohesion', 'Lexical Resource', 'Grammar'];

function DraftMock() {
  return <div className="grid h-full grid-cols-[3fr_2fr] gap-3">
    <div className={cardStyle}>
      <div className="relative aspect-[16/9] overflow-hidden"><img src={tabs[0].image} alt="" className="h-full w-full object-cover" />
        <img src={playIcon} alt="" className="absolute inset-0 m-auto h-11 w-11" />
      </div>
      <div className="p-3"><p className="text-[13px] font-medium text-white">Write your IELTS Task 2 essay</p><p className="mt-1 text-[11px] text-white/60">Your question · Your ideas</p></div>
    </div>
    <div className="flex min-w-0 flex-col gap-3">
      {['Add the essay question', 'Write or paste your draft', 'Review your writing'].map((title, index) =>
        <div key={title} className={cn(cardStyle, 'flex items-center gap-2.5 p-2.5')}>
          <img src={tabs[index + 1].image} alt="" className="h-10 w-16 shrink-0 rounded object-cover" />
          <div><p className="text-[12px] font-medium leading-snug text-white">{title}</p><p className="mt-1 text-[10px] text-white/50">Step {index + 1}</p></div>
        </div>)}
    </div>
  </div>;
}

function CoverImage({ index, icon }: { index: number; icon: string }) {
  const fallback = tabs[index % tabs.length].image;
  return <div className="relative min-h-0 flex-1 overflow-hidden bg-black/50">
    <img src={cover(index)} alt="" className="absolute inset-0 h-full w-full scale-105 object-cover opacity-45 blur-[4px]"
      onError={event => {
        if (event.currentTarget.getAttribute('src') !== fallback) event.currentTarget.src = fallback;
      }} />
    <div className="absolute inset-0 grid place-items-center bg-gradient-to-t from-black/65 to-transparent">
      <span className="grid h-10 w-10 place-items-center rounded-lg border border-white/20 bg-black/50 text-white/90"><MIcon name={icon} size={22} /></span>
    </div>
  </div>;
}

function FeedbackMock() {
  return <div className="grid h-full grid-cols-2 grid-rows-3 gap-2.5">
    {criterionCards.map(([title, meta], index) => <div key={title} className={cn(cardStyle, 'flex flex-col')}>
      <CoverImage index={index} icon={['summarize', 'fact_check', 'segment', 'spellcheck', 'edit', 'compare_arrows'][index]} />
      <div className="px-2.5 py-1.5"><p className="truncate text-[13px] font-medium text-white">{title}</p><p className="truncate text-[10px] text-white/50">{meta}</p></div>
    </div>)}
  </div>;
}

function GoalsMock() {
  return <div className="grid h-full grid-cols-3 grid-rows-2 gap-2.5">
    {goalCards.map(([title, meta], index) => <div key={title} className={cn(cardStyle, 'flex flex-col')}>
      <div className="flex gap-1 bg-white/5 px-2 py-1.5" aria-hidden="true">{[0, 1, 2].map(dot => <i key={dot} className="h-1.5 w-1.5 rounded-full bg-white/25" />)}</div>
      <CoverImage index={index} icon={['track_changes', 'chat', 'lightbulb', 'assignment', 'menu_book', 'auto_awesome'][index]} />
      <div className="px-2.5 py-2"><p className="truncate text-[13px] font-medium text-white">{title}</p><p className="mt-1 truncate text-[10px] text-white/60">{meta}</p></div>
    </div>)}
  </div>;
}

function VideoTile({ index, active }: { index: number; active: boolean }) {
  const video = useRef<HTMLVideoElement>(null);
  const reduced = useReducedMotion();
  useEffect(() => {
    if (!video.current) return;
    if (active && !reduced) void video.current.play().catch(() => {});
    else video.current.pause();
  }, [active, reduced]);
  const poster = tabs[index % tabs.length].image;
  return <div className={cn(cardStyle, 'relative')}>
    <img src={poster} alt="" className="absolute inset-0 h-full w-full object-cover" />
    <video ref={video} muted loop playsInline preload="none" poster={poster}
      src={`${cloud}/hf_20260521_014404_bg${index + 1}.mp4`}
      className="absolute inset-0 h-full w-full object-cover" onError={event => { event.currentTarget.hidden = true; }} />
    <div className="absolute inset-x-0 bottom-0 flex items-center justify-between bg-black/65 px-2.5 py-2">
      <p className="text-[12px] font-medium text-white">{modelCards[index]}</p><img src={playIcon} alt="" className="h-4 w-4" />
    </div>
  </div>;
}

function ModelMock({ active }: { active: boolean }) {
  return <div className="grid h-full grid-cols-3 grid-rows-2 gap-2.5">
    {modelCards.map((title, index) => <VideoTile key={title} index={index} active={active} />)}
  </div>;
}

const navigation = [{ label: 'Workspace', icon: 'grid_view' }, ...tabs, { label: 'Research', icon: 'monitoring' }];

function TabDashboardMock({ index, active, onOpen }: { index: number; active: boolean; onOpen: () => void }) {
  const wrapper = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState(0);
  useEffect(() => {
    if (!wrapper.current) return;
    const observer = new ResizeObserver(([entry]) => setScale(Math.min(entry.contentRect.width / 900, entry.contentRect.height / 562)));
    observer.observe(wrapper.current);
    return () => observer.disconnect();
  }, []);
  const tab = tabs[index];
  return <div className="relative flex h-full w-full items-center justify-center overflow-hidden" ref={wrapper}>
    <div className="flex h-[562px] w-[900px] shrink-0 overflow-hidden rounded-2xl bg-white/[0.04] shadow-2xl backdrop-blur-xl"
      style={{ transform: `scale(${scale})`, transformOrigin: 'center center' }}>
      <div className="flex w-[210px] shrink-0 flex-col gap-1 p-3">
        <div className="mb-3 flex items-center justify-between px-2 py-2">
          <div className="flex items-center gap-2"><span className="flex h-6 w-6 items-center justify-center rounded-md" style={{ background: 'linear-gradient(135deg, rgb(158,103,250), rgb(254,106,187) 50%, rgb(255,156,101))' }}><MIcon name="edit_note" size={14} className="text-white" /></span><span className="text-[13px] font-semibold text-white">Stepwise</span></div>
          <MIcon name="search" size={14} className="text-white/40" />
        </div>
        <div className="flex flex-col gap-0.5">{navigation.map(item => <div key={item.label}
          className={cn('flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-[12px] transition-colors', item.label === tab.label ? 'bg-white/[0.08] text-white' : 'text-white/55 hover:text-white/80')}
          data-preview-active={item.label === tab.label || undefined}><MIcon name={item.icon} size={14} />{item.label}</div>)}</div>
      </div>
      <div className="flex min-w-0 flex-1 flex-col p-3"><div className="flex h-full w-full flex-col overflow-hidden rounded-2xl bg-black/20">
        <div className="flex items-center justify-between px-4 py-3">
          <div className="flex items-center gap-2"><span className="flex h-7 w-7 items-center justify-center rounded-md bg-[rgb(59,130,246)] text-white"><MIcon name="add" /></span><p className="text-base font-semibold text-white">{tab.label}</p></div>
          <div className="flex items-center gap-2.5"><MIcon name="notifications" className="text-white/60" />
            <button type="button" tabIndex={active ? 0 : -1} className="rounded-full bg-[rgb(59,130,246)] px-2.5 py-1 text-[11px] font-medium text-white" onClick={onOpen}>Start writing</button>
            <span className="h-7 w-7 rounded-full bg-cover bg-center ring-1 ring-white/10" style={{ backgroundImage: 'url(https://i.pravatar.cc/64?img=12)' }} />
          </div>
        </div>
        <div className="flex-1 overflow-hidden px-4 pb-4">{index === 0 ? <DraftMock /> : index === 1 ? <FeedbackMock /> : index === 2 ? <GoalsMock /> : <ModelMock active={active} />}</div>
      </div></div>
    </div>
  </div>;
}

export function CoreFeaturesSection({ onOpen }: { onOpen: () => void }) {
  const [active, setActive] = useState(0);
  const pausedRef = useRef(false);
  const reduced = useReducedMotion();
  useEffect(() => {
    if (reduced) return;
    const timer = window.setInterval(() => {
      if (!pausedRef.current) setActive(index => (index + 1) % tabs.length);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [reduced]);
  function select(index: number) {
    pausedRef.current = true;
    setActive((index + tabs.length) % tabs.length);
  }
  function open() {
    pausedRef.current = true;
    onOpen();
  }
  return <section aria-labelledby="showcase-title" className="relative w-full bg-background py-12 sm:py-16">
    <div className="mx-auto max-w-[1180px] px-4 sm:px-6">
      <div className="mb-14 flex flex-col gap-10 md:flex-row md:items-end md:justify-between">
        <div className="max-w-2xl">
          <FadeUp><span className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-landing-surface px-3 py-1 text-xs text-foreground/80 backdrop-blur"><span className="h-1.5 w-1.5 rounded-full bg-foreground/70" />IELTS Writing Task 2</span></FadeUp>
          <FadeUp delay={0.1} className="mt-4"><h1 id="showcase-title" className="text-3xl font-normal leading-[1.05] tracking-[-0.02em] text-foreground sm:text-4xl">One place to practise IELTS writing.<br className="hidden sm:block" /><span className="text-foreground/55"> From your first draft to a stronger essay.</span></h1></FadeUp>
        </div>
        <FadeUp delay={0.2} className="max-w-sm md:pt-2"><p className="text-sm leading-relaxed text-foreground/65 sm:text-base">Write your essay, see feedback against the four IELTS criteria, then compare a reference essay shaped around your ideas.</p></FadeUp>
      </div>
      <SpotlightBorder radius="full" size={360} intensity={0.5} className="mx-auto mb-6 hidden w-full p-1 sm:block">
        <div className="grid grid-cols-2 gap-1 rounded-full p-1 sm:grid-cols-4" role="group" aria-label="Preview writing steps">
          {tabs.map((tab, index) => <button key={tab.label} type="button" aria-pressed={index === active} onClick={() => select(index)}
            className={cn('rounded-full border px-4 py-2.5 text-sm transition-colors duration-300', index === active ? 'border-white/15 bg-white/[0.06] text-foreground' : 'border-transparent text-foreground/55 hover:text-foreground/80')}>{tab.label}</button>)}
        </div>
      </SpotlightBorder>
      <SpotlightBorder radius="2xl" size={600} intensity={0.5} className="relative mx-auto w-full p-2 sm:p-3">
        <div className="relative overflow-hidden rounded-2xl border border-white/10" style={{ backgroundColor: '#0e0e0e' }}>
          <div className="relative aspect-[16/10] w-full">
            {tabs.map((tab, index) => <img key={tab.label} src={tab.image} alt="" loading="eager" decoding="async"
              className={cn('absolute inset-0 h-full w-full object-cover transition-opacity duration-[400ms] motion-reduce:transition-none', index === active ? 'opacity-100' : 'opacity-0')} />)}
            {tabs.map((tab, index) => <div key={tab.label} aria-hidden={index !== active} className={cn('absolute inset-1 flex items-center justify-center p-[3%] transition-opacity duration-300 motion-reduce:transition-none sm:p-[4%]', index === active ? 'opacity-100' : 'pointer-events-none opacity-0')}>
              <TabDashboardMock index={index} active={index === active} onOpen={open} />
            </div>)}
          </div>
        </div>
      </SpotlightBorder>
      <SpotlightBorder radius="full" size={360} intensity={0.5} className="mx-auto mt-6 w-full p-1">
        <div className="flex items-center justify-between gap-4 rounded-full px-3 py-2">
          <button type="button" aria-label="Previous writing step" className="showcase-arrow" onClick={() => select(active - 1)}><MIcon name="arrow_back" /></button>
          <div className="min-h-[1.5rem] flex-1 overflow-hidden text-center">
            <AnimatePresence mode="wait" initial={false}><motion.p key={tabs[active].label} className="px-2 text-sm text-foreground/75"
              initial={{ opacity: 0, y: reduced ? 0 : 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: reduced ? 0 : -6 }} transition={{ duration: reduced ? 0 : 0.25 }}>
              <span className="font-medium text-foreground sm:hidden">{tabs[active].label} · </span><span className="hidden sm:inline">{tabs[active].caption} </span>
              <button type="button" className="font-medium text-white underline decoration-white/40 underline-offset-4 hover:decoration-white" onClick={open}>Start writing <span aria-hidden="true">↗</span></button>
            </motion.p></AnimatePresence>
          </div>
          <button type="button" aria-label="Next writing step" className="showcase-arrow" onClick={() => select(active + 1)}><MIcon name="arrow_forward" /></button>
        </div>
      </SpotlightBorder>
    </div>
  </section>;
}
