# blood-yt

A native YouTube downloader prototype written in [Blood](https://github.com/anomalyco/blood)
(0.0.23). It takes a YouTube video, playlist, or channel URL and downloads audio or video
into an output directory. Video mode downloads best video + best audio and muxes them with
`ffmpeg -c copy`.

This is an exploratory prototype, not the default backend. `yt-dlp` remains the default
because YouTube's defenses change often and Blood is pre-alpha (its TLS and crypto are
unaudited).

## Requirements

- Blood 0.0.23 toolchain (`curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh && sh install.sh`,
  then `export PATH="$HOME/.blood/bin:$PATH"`; or use an installed toolchain directly with
  `export PATH="$HOME/.blood/toolchains/v0.0.23:$PATH"` without changing `~/.blood/default`).
  macOS 15+ arm64 or Linux x86-64-v3.
- `ffmpeg` on `PATH` for video mode.

## Build and test

```sh
blood pkg lock
blood pkg fetch
blood check
blood test
blood build -o blood-yt
```

After upgrading the toolchain, run `blood pkg fetch` once to refresh the locked git
dependencies (0.0.23 bumps the receipt domains and disables Git `replace` refs).
The workspace cache now lives outside the checkout under `<cache>/v1/ws/<key>/f36/`
and locked packages under `<cache>/v1/pkgs/`; `.blood/` is no longer used.

## Usage

```sh
blood-yt <url> [--mode audio|video] [--out DIR] [--items 1,3,5-7] [--max-height N] [--json] [--keep-parts]
```

- `<url>`: `watch?v=...`, `youtu.be/...`, `/shorts/...`, `/embed/...`, `/live/...`, a bare
  11-character video id, `playlist?list=...`, or a channel (`/@handle`, `/channel/UC...`,
  `/c/...`, `/user/...`).
- `--mode audio` (default): saves the best audio stream, preferring m4a/AAC (`<title> [<id>].m4a`).
- `--mode video`: saves best video at or below `--max-height` (default 1080) plus best audio,
  muxed into `.mp4` (H.264 + AAC), `.webm` (VP9 + Opus), or `.mkv` for mixed codecs.
- `--items`: 1-based selection for playlists/channels (default: all entries on the first page).
- `--json`: prints `{"ok":bool,"mode":"audio|video","out_dir":"...","downloaded":[{id,title,path,kind,itag,audio_itag,bytes,duration_s}],"failed":[{id,error}]}`.
- Exit code: `0` all downloaded, `1` one or more failed, `2` usage error.

Examples:

```sh
blood-yt "https://www.youtube.com/watch?v=jNQXAC9IVRw" --mode audio --out ./out
blood-yt "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --mode video --max-height 720 --out ./out
blood-yt "https://www.youtube.com/playlist?list=PLIgpwT-VVWvs" --mode audio --items 1,3 --out ./out
blood-yt "https://www.youtube.com/@jawed" --mode audio --out ./out --json
```

## How it works

1. Fetches `https://www.youtube.com/` once to read `visitorData` from the page.
2. For each video, POSTs `youtubei/v1/player` with the `VISIONOS` InnerTube client
   (`clientName: VISIONOS`, `clientVersion: 1.02`, `X-Youtube-Client-Name: 101`,
   `X-Goog-Visitor-Id`). That client returns direct `googlevideo.com` URLs with no
   signature cipher and no `n` throttling parameter.
3. Parses `playabilityStatus`, `videoDetails`, and `streamingData.formats` /
   `adaptiveFormats` with `std.json.Cursor`.
4. Downloads in 10 MiB `Range` requests with `Accept-Encoding: identity` (googlevideo
   throttles non-range requests) and follows redirects.
5. Video mode muxes the two streams with `ffmpeg -c copy` and removes the parts.

Playlist and channel entries are read from `ytInitialData` on the page HTML (first page only:
up to 100 playlist entries or ~30 channel videos).

## What works and what does not

Verified against live YouTube (December 2026):

- Works: regular videos and Shorts; audio (m4a/AAC) and video (H.264/AAC mp4, up to 4K
  formats listed); playlists and channels with `--items` selection; 144p–1080p caps.
- Does not work: "made for kids" videos (`UNPLAYABLE: This video is not available`), live
  streams (`UNPLAYABLE: This live stream recording is not available`), members-only or
  age-restricted videos, and entries past the first playlist/channel page. `yt-dlp` fails on
  the same kids/live videos from this network, so the prototype is at parity there.
- No PO token generation, no signature/`nsig` deciphering, no JS player execution. If YouTube
  starts requiring those for the `VISIONOS` client, extraction breaks until the client
  constants or flow are updated. Treat this as a moving target.

## Integration

Behind `web/youtube.py`'s adapter, select the backend with `REUSE_YT_BACKEND=blood|yt-dlp`
(default `yt-dlp`). The Blood backend shells out to `blood-yt <url> --mode audio --out DIR --json`
and reads the JSON summary; fall back to `yt-dlp` when `blood-yt` is missing or exits non-zero.
