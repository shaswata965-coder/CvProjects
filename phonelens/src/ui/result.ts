import { displayName } from '../lib/classifier';
import type { ScanView, ScoreEvent } from '../lib/scanner';
import type { SourceView } from '../lib/source';
import type { ScanState } from '../lib/types';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const STATE_LABEL: Record<ScanState, string> = {
  idle: 'Waiting',
  searching: 'Searching',
  analysing: 'Analysing',
  screen: 'Turn it over',
  identified: 'Identified',
};

export function hint(state: ScanState, mode: 'auto' | 'center') {
  switch (state) {
    case 'searching':
      return mode === 'auto' ? 'Looking for a phone — hold one up, back towards the camera' : 'Place the phone inside the square';
    case 'analysing':
      return 'Hold steady…';
    case 'screen':
      return 'That’s the screen side — flip the phone to show its back';
    default:
      return '';
  }
}

const conf = (p: number) => `${Math.round(p * 100)}% ${p >= 0.6 ? 'sure' : p >= 0.3 ? 'likely' : 'best guess'}`;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

/** The maker / model / year card under the live view, plus the camera hint and state chip. */
export class ResultCard {
  private card = $('camera-card');
  private result = $('result');

  constructor(
    private scanner: ScanView,
    private source: SourceView,
    /** Shown while there is no picture yet. */
    private idleMessage = 'Start the camera to begin.',
  ) {}

  setIdleMessage(msg: string) {
    this.idleMessage = msg;
    this.render(this.scanner.lastScore);
  }

  private field(id: string, value: string, p: number | null, sub: string) {
    const el = $(id);
    el.querySelector('strong')!.textContent = value;
    (el.querySelector('.meter i') as HTMLElement).style.width = `${Math.round((p ?? 0) * 100)}%`;
    el.querySelector('em')!.textContent = sub;
  }

  render(e: ScoreEvent | null) {
    const { scanner, source } = this;
    const state = scanner.state;
    this.result.dataset.state = state;
    this.card.dataset.state = state;
    $('state-chip').textContent = STATE_LABEL[state];
    const h = hint(state, scanner.mode);
    $('cam-hint').textContent = h;
    $('cam-hint').classList.toggle('show', !!h && source.ready && !scanner.paused);

    const id = e?.id;
    if (!id || state === 'searching' || state === 'idle') {
      $('result-msg').textContent = source.ready ? hint(state, scanner.mode) || 'Looking…' : this.idleMessage;
      if (!id) {
        this.field('f-brand', '—', 0, '—');
        this.field('f-model', '—', 0, '—');
        this.field('f-year', '—', 0, '—');
        $('alts').innerHTML = '';
      }
    } else {
      this.field('f-brand', id.brand, id.pBrand, conf(id.pBrand));
      this.field('f-model', id.cls.model, id.pModel, conf(id.pModel) + (id.source === 'trained' ? ' · trained' : ''));
      this.field('f-year', id.year ?? '—', id.pYear, conf(id.pYear));
      $('result-msg').textContent =
        state === 'identified'
          ? id.source === 'trained'
            ? `Recognised by your trained classifier: ${displayName(id.cls)}.`
            : `Looks like the ${displayName(id.cls)}.`
          : state === 'screen'
            ? 'Screens all look alike — the back tells phones apart.'
            : 'Gathering evidence over a few frames…';
      $('alts').innerHTML = id.alternatives.length
        ? `<span>Also possible</span>${id.alternatives
            .map((a) => `<em>${esc(a.cls.model)}<small>${Math.round(a.p * 100)}%</small></em>`)
            .join('')}`
        : '';
    }
    this.result.dataset.source = id?.source ?? '';
  }
}
