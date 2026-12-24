# crispen-io

Reads and writes picture and video files.

## Responsibility

- Stills, numbered sequences, and video through `ffmpeg` and `ffprobe` (paths can be set with `CRISPEN_FFMPEG` and `CRISPEN_FFPROBE`)
- Color space tags: ICC, EXR chromaticities, DPX and video metadata

## Invariants

- Pixels keep the precision of their file, and code values are not interpreted here.
- Blackmagic RAW comes through `crispen-braw` when Blackmagic's library is installed.
- Other camera raw (feature `oiio`) becomes linear ACES2065-1 with the camera's white balance and no tone curve.
- FFmpeg may only open the file it was given.
- Output appears under its name only when complete.

## Entry points

`Media::open`, `save`, `VideoWriter`
