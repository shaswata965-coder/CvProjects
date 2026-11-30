import type { ShareHost } from './host';
import { pairingServer } from './peer';
import { formatCode, parseCode, watchUrl } from './protocol';
import { qrSvg } from './qr';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const ago = (t: number) => {
  const s = Math.round((Date.now() - t) / 1000);
  return s < 60 ? 'just now' : s < 3600 ? `${Math.floor(s / 60)} min` : `${Math.floor(s / 3600)} h`;
};

/** The phone's "Share live" button, badge and dialog. */
export class ShareDialog {
  private dialog = $('share') as HTMLDialogElement;
  private shownCode: string | null = null;
  private timer = 0;

  constructor(
    private host: ShareHost,
    private toast: (msg: string) => void,
  ) {
    document.querySelectorAll('.sh-server').forEach((el) => (el.textContent = pairingServer()));
    $('btn-share').addEventListener('click', () => this.open());
    $('share-badge').addEventListener('click', () => this.open());
    $('sh-start').addEventListener('click', () => void host.start());
    $('sh-stop').addEventListener('click', () => {
      host.stop();
      this.dialog.close();
      this.toast('Sharing stopped');
    });
    $('sh-rotate').addEventListener('click', () => {
      if (host.watching && !confirm('Disconnect every screen and make a new code? The old link stops working.')) return;
      void host.rotate();
    });
    $('sh-copy').addEventListener('click', () => void this.copy());
    const native = $('sh-native');
    native.hidden = typeof navigator.share !== 'function';
    native.addEventListener('click', () => {
      if (!host.code) return;
      navigator.share({ title: 'PhoneLens live', text: `Watch my PhoneLens scan live (code ${formatCode(host.code)})`, url: watchUrl(host.code) }).catch(() => {});
    });
    $('sh-viewers').addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-remove]');
      if (btn) host.remove(btn.dataset.remove!);
    });
    this.dialog.addEventListener('close', () => clearInterval(this.timer));
    this.render();
  }

  open() {
    this.render();
    if (!this.dialog.open) this.dialog.showModal();
    clearInterval(this.timer);
    this.timer = window.setInterval(() => this.renderViewers(), 15_000);
  }

  private async copy() {
    if (!this.host.code) return;
    const url = watchUrl(this.host.code);
    try {
      await navigator.clipboard.writeText(url);
      this.toast('Link copied');
    } catch {
      prompt('Copy this link:', url);
    }
  }

  /** Call whenever the host's state changes. */
  render() {
    const h = this.host;
    const n = h.watching;
    // top bar + camera badge
    const btn = $('btn-share');
    btn.dataset.state = h.state === 'off' ? 'off' : n ? 'live' : 'on';
    $('share-label').textContent = h.state === 'off' ? 'Share live' : n ? `Sharing · ${n}` : 'Sharing';
    btn.title = h.state === 'off' ? 'Show this scan live on another screen' : 'Sharing: show the code, see who is watching, or stop';
    // camera tool: a shortcut to the dialog, with the number of screens watching
    const badge = $('share-badge');
    badge.hidden = h.state === 'off';
    badge.dataset.live = String(n > 0);
    const count = badge.querySelector('b')!;
    count.textContent = String(n);
    count.hidden = !n;
    badge.setAttribute('aria-label', n ? `Live on ${n} screen${n > 1 ? 's' : ''}` : 'Sharing, no screen watching yet');
    // "frames never leave this device" no longer holds while sharing
    $('pill-private').hidden = h.state !== 'off';

    // dialog
    this.dialog.dataset.state = h.state === 'off' ? 'intro' : 'live';
    if (h.code !== this.shownCode) {
      this.shownCode = h.code;
      if (h.code) {
        const url = watchUrl(h.code);
        $('sh-qr').innerHTML = qrSvg(url, `QR code: ${url}`);
        const link = $('sh-link') as HTMLAnchorElement;
        link.href = url;
        link.textContent = url.replace(/^https?:\/\//, '');
        $('sh-code').textContent = formatCode(h.code);
      }
    }
    const status = $('sh-status');
    const [tone, text] =
      h.state === 'ready'
        ? n
          ? ['live', `Live on ${n} screen${n > 1 ? 's' : ''}.`]
          : ['ready', 'Ready. Waiting for a screen to connect…']
        : h.state === 'connecting'
          ? ['wait', h.error ?? 'Connecting to the pairing server…']
          : ['wait', ''];
    status.dataset.tone = h.error && h.state !== 'ready' ? 'error' : tone;
    status.textContent = h.state === 'ready' && h.error ? `${text} ${h.error}` : text;

    // can screens on other networks reach this phone when a direct path is blocked?
    const relay = $('sh-relay');
    const [rTone, rText] =
      h.state === 'off'
        ? ['wait', '']
        : h.relayCheck === 'ok'
          ? ['ok', `Relay ready (${h.relay}): screens on any network can connect.`]
          : h.relayCheck === 'checking'
            ? ['wait', `Checking the relay server (${h.relay})…`]
            : h.relayCheck === 'unreachable'
              ? ['warn', `This phone can’t reach the relay server (${h.relay}). Screens on networks that block a direct connection won’t connect.`]
              : h.relayCheck === 'broken'
                ? ['warn', `A relay server (${h.relay}) is set up but not working: ${h.relayError}`]
                : ['warn', 'No relay server is set up for this site. Screens on the same network connect; on networks that block a direct connection (often mobile data) they can’t. See README → “Different networks”.'];
    relay.dataset.tone = rTone;
    relay.textContent = rText;
    this.renderViewers();
  }

  private renderViewers() {
    const list = $('sh-viewers');
    list.replaceChildren(
      ...this.host.watchers.map((v) => {
        const li = document.createElement('li');
        li.dataset.state = v.open ? (v.video ? 'live' : 'data') : 'connecting';
        const name = document.createElement('span');
        name.className = 'name';
        name.textContent = v.name;
        const meta = document.createElement('small');
        const via = v.route === 'relayed' ? ' · via relay' : v.route === 'direct' ? ' · direct' : '';
        meta.textContent = !v.open ? 'connecting…' : v.video ? `watching${via} · ${ago(v.since)}` : `connected${via}, starting video · ${ago(v.since)}`;
        meta.title =
          v.route === 'relayed'
            ? 'The networks block a direct connection, so a relay server forwards the (encrypted) stream.'
            : v.route === 'direct'
              ? 'Straight between the devices: on the same network, or across the internet.'
              : '';
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'linkish';
        remove.dataset.remove = v.id;
        remove.textContent = 'Remove';
        li.append(name, meta, remove);
        return li;
      }),
    );
  }
}

/** "Watch it on this screen": asks for a code and opens the watching view. */
export function setupJoinDialog() {
  const dialog = $('join') as HTMLDialogElement;
  const input = $('join-code') as HTMLInputElement;
  const error = $('join-error');
  $('btn-watch').addEventListener('click', () => {
    error.hidden = true;
    input.value = '';
    dialog.showModal();
    input.focus();
  });
  $('join-cancel').addEventListener('click', () => dialog.close());
  input.addEventListener('input', () => {
    // show it as the phone does: K7M-4QX
    const raw = input.value.toUpperCase().replace(/[^0-9A-Z]/g, '').slice(0, 6);
    input.value = raw.length > 3 ? `${raw.slice(0, 3)}-${raw.slice(3)}` : raw;
    error.hidden = true;
  });
  $('join-form').addEventListener('submit', (e) => {
    const code = parseCode(input.value);
    if (!code) {
      e.preventDefault();
      error.textContent = 'A code has 6 letters and digits, like K7M-4QX.';
      error.hidden = false;
      return;
    }
    location.href = watchUrl(code);
  });
}
