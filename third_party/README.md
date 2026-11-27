# Third-party code (vendored, single headers)

| Library | File(s) | Version | License | Source |
|---|---|---|---|---|
| nlohmann/json | `nlohmann/json.hpp`, `nlohmann/json_fwd.hpp` | 3.11.3 (release assets) | MIT | https://github.com/nlohmann/json |
| gif-h | `gif-h/gif.h` | master @ `05dd656` | Public domain (Unlicense) | https://github.com/charlietangora/gif-h |
| stb_image_write | `stb/stb_image_write.h` | v1.19, stb master @ `6b5799b` | MIT or public domain | https://github.com/nothings/stb |

Used from the CUDA toolkit (not vendored): NVTX3 (header-only, `nvtx3/nvToolsExt.h`), cuFFT, CUDA runtime.

SHA-256 at vendoring time:

```
9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6  nlohmann/json.hpp
5cefbba751baf5243033fd894c70be9b37103d64b3d3a959e4173197d71137b9  nlohmann/json_fwd.hpp
4c60307f90f69884378584bb701ffd33d63d519811241cce07894d2d5bfa9906  gif-h/gif.h
5d89edc8bffd848f3e138b2a1dbec67aadbed591894bde16ade7c83dc233af9b  stb/stb_image_write.h
```

Preset data (`presets/aquarium.json`): parameters and RLE cells copied verbatim from
Chakazul/Lenia `Python/found/233.json` (MIT License), creatures `**M limus`, `**M gyrans`,
`**M lithos` (code `5N7KKM`). Credit: Bert Wang-Chak Chan, *Lenia and Expanded Universe*
(ALIFE 2020, arXiv:2005.03742).
