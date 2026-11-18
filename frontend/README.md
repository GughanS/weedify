# Edge Weed — Mission Console Frontend

Next.js App Router frontend designed as a field-robotics mission console for rover monitoring, camera perception overlay, dead-reckoning map display, and single-tap field adaptation.

## Design Philosophy

Styled strictly according to `docs/SPEC.md` Section B:
- **Palette**: Deep forest canvas (`#121B16`), panel surfaces (`#1C2920`), soil/sun amber accents (`#E3A23C`), signal green (`#6FBF8B`), alert clay (`#C9594A`), warm off-white (`#F1EEE3`).
- **Typography**: Space Grotesk for telemetry/instrumentation, IBM Plex Sans for UI copy.
- **Hero Split View**: Live optical camera feed side-by-side with dead-reckoned odometry map.
- **Accessibility**: Keyboard navigation, high contrast, and `prefers-reduced-motion` compliance.

## Development

```bash
cd frontend
npm install
npm run dev
```

Console is available at `http://localhost:3000`.

