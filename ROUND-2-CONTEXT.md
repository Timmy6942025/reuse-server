# ROUND-2-CONTEXT - RE-USE Enhancement Console

The console's visual language predates this round and is treated as the locked
direction (no A-J exploration: the system is already committed). This file is
the governing constitution for any further artifact made from it.

## Premise

A speech-enhancement console that should read like a piece of studio hardware
on warm paper, not like a SaaS dashboard: dense, quiet, precise, with one amber
signal color. The subject is audio restoration - signal in, signal out - so the
interface borrows from instruments (scopes, meters, receipts, mono readouts)
without imitating a physical device.

## Compositional law

- Two panels side by side on wide screens: the session rack (input, parameters,
  run dock) at ~382 px and the monitor (scope, stats, activity, receipt) taking
  the rest. Panels stack below 900 px.
- The rack is a scrollable instrument column; the run dock (button, chain line,
  estimate) is pinned to its bottom. The monitor is a fixed vertical flow:
  scope (flexible) -> stats -> activity console (fixed height) -> receipt
  (reserved height). Nothing in the monitor may reflow when a job streams.
- One border per surface, hairline weights only; no shadows except the drawer.
- Corners are modest: 6 px panels, 4 px controls, 3 px micro-chips.

## Typography

- Display and UI text: Instrument Sans (400/500/600). Readouts, labels, values,
  telemetry: IBM Plex Mono (400/500).
- Micro-labels are uppercase mono at 9-10 px with .06-.08 em tracking; values
  are mono with tabular numerals. Headings are sans, 21-24 px, tight tracking.
- Case carries meaning: uppercase = label/status; sentence case = prose;
  lowercase mono = machine data.

## Color-generating logic

- Warm paper ground (#faf9f6 light, #0b0b0c dark), ink in four steps
  (text, text-2, muted, faint) and exactly one signal color: amber (light
  #b26b00, dark #d2a45c) with a highlight (#f2a93e) for the primary action and
  live signal. Red exists only for errors.
- Color is used for role, never decoration: amber marks the primary action,
  the active run, the armed scope LED and the signal trace.

## Spatial rhythm and density

- 4 px base: 4/6/8/10/12/14/16 gaps and paddings; section padding 14-16 px.
- Density is the point: controls are 34-44 px tall, labels 9-10 px, rows 2 px
  apart, so a full job fits in one screen at 1280x800.

## Shape and boundaries

- 1 px solid lines at --line / --line-soft; dashed only for the drop zone.
- No filled cards on cards, no pills except the A/B segmented control and the
  transport roundel.

## Motion

- 120-200 ms, one cubic-bezier(.2,0,0,1); transitions on color, border and
  transform only. Anything decorative must stop under prefers-reduced-motion.
  The scope sweep is the one ambient animation.

## Locked invariants

- Warm paper + amber + mono/sans pairing; the two-panel rack/monitor split;
  the pinned run dock; the fixed-height activity console; the receipt as a
  3-column key/value grid; uppercase micro-labels; tabular numerals.
- Real instrument language: scope grid, LED, chain line, dBFS.

## Permitted variation

- Panel widths above the 330 px floor, breakpoint-dependent stacking,
  receipt columns at narrow widths, dark/light theme, the number of fields in
  the rack, the drawer width up to 320 px.

## Prohibited mutations

- Glassmorphism, gradient buttons, purple/indigo accents, rounded-2xl cards,
  drop shadows on panels, emoji as iconography, centered hero text, card grids,
  spinner-only loading, hover-only critical actions.
- A second accent color; color used without a role; decorative motion.

## Accessibility boundary

- WCAG 2.2 AA is the floor: keyboard operation for every control, visible
  focus, 4.5:1 text contrast where text is meant to be read, non-color cues for
  status, aria-live for async status, reduced-motion support, no keyboard traps.

## Proof status

- The console exists and runs; this round's verification is recorded in
  docs/engineering-log.md and the final summary.
