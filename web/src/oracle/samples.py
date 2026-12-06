"""Real-data sample files for the website's figures, with where every byte came from.

The figures offer these as "try a real file" inputs. Each is a small .npy file that the engine
reads with fnp-io (`npy_load`, and the `pca`, `stft` and `svd_image` ops):

- penguins.npy, penguins-species.npy: the Palmer penguins table (CC0). Its four numeric
  columns, with the two rows that have no measurements dropped, as an n x 4 float64 array,
  and each row's species as a uint8 code (0 Adelie, 1 Chinstrap, 2 Gentoo).
- apollo11-eagle.npy: "The Eagle has landed", from NASA's Apollo 11 landing clip (public
  domain), mono int16 at 8 kHz.
- apollo11-bootprint-128.npy: a 128 x 128 grayscale crop of NASA photograph AS11-40-5878, the
  Apollo 11 bootprint (public domain), as uint8.

Run it where there is network access, NumPy and ffmpeg (which decodes the AIFF and the JPEG):

    python3 -I web/src/oracle/samples.py <out-dir>

It fetches only the three URLs in SOURCES, sending the User-Agent below and nothing else, and
writes only inside <out-dir>: the fetched bytes under download/<name>/, the .npy files,
manifest.json (machine-readable provenance) and SOURCES.md (the licences and credit lines).
Each source's SHA-256 is checked against the one recorded here, so a source that changes
stops the run instead of silently changing a sample.
"""

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import urllib.request

import numpy as np

USER_AGENT = "franken_numpy-agent (+https://github.com/Dicklesworthstone/franken_numpy)"

PENGUINS = {
    "url": "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv",
    "licence": "CC0 1.0 Universal (public domain dedication)",
    "licence_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "about": "https://allisonhorst.github.io/palmerpenguins/",
    "credit": "Palmer penguins: Gorman, Williams & Fraser (2014), Palmer Station LTER, via the palmerpenguins package by Horst, Hill & Gorman. CC0.",
}
APOLLO_AUDIO = {
    "url": "https://nssdc.gsfc.nasa.gov/planetary/lunar/a11landing.aiff",
    "licence": "Public domain (a work of NASA, a US government agency)",
    "licence_url": "https://www.nasa.gov/nasa-brand-center/images-and-media/",
    "about": "https://nssdc.gsfc.nasa.gov/planetary/sound/index.html",
    "credit": "Audio: NASA, Apollo 11 air-to-ground, 20 July 1969 (public domain), from NASA's NSSDCA.",
}
APOLLO_PHOTO = {
    "url": "https://images-assets.nasa.gov/image/as11-40-5878/as11-40-5878~medium.jpg",
    "licence": "Public domain (a work of NASA, a US government agency)",
    "licence_url": "https://www.nasa.gov/nasa-brand-center/images-and-media/",
    "about": "https://images.nasa.gov/details/as11-40-5878",
    "credit": "Photo: NASA, Apollo 11, AS11-40-5878, a bootprint in the lunar soil, 20 July 1969 (public domain).",
}

# The SHA-256 of each source's bytes when these samples were made. A mismatch stops the run.
EXPECTED = {
    "penguins": "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93",
    "apollo11-audio": "04732da62b5404a3402ad6bf7dc714f12540054df7495dd4369c733f240e4a0d",
    "apollo11-photo": "f85a6d5e77b18badaa04bd2971722022d34da31d7bdc0bd65417c8c80a7bf3af",
}

COLUMNS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
SPECIES = ["Adelie", "Chinstrap", "Gentoo"]

# The 8 kHz decode of NASA's clip holds "Houston, Tranquility Base here" (0.27 to 1.70 s), a
# pause, then "The Eagle has landed" (2.0 to 3.0 s). The sample runs from the pause (1.72 s,
# sample 13,760) to the end of NASA's clip.
AUDIO_RATE = 8000
AUDIO_START = 13_760

# The photo is 1274 x 1280. The sample is the 640 x 640 square at (520, 510) around the
# bootprint, averaged down to 128 x 128 (ffmpeg's area scaling) and converted to gray.
PHOTO_FILTER = "crop=640:640:520:510,scale=128:128:flags=area,format=gray"
PHOTO_SIDE = 128


def fetch(name, url, out):
    """The bytes at `url`, saved as download/<name>/<file>, with their SHA-256 checked."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    expected = EXPECTED.get(name)
    if expected is not None and digest != expected:
        sys.exit(f"{name}: {url} now has SHA-256 {digest}, not {expected}; check the source before using it")
    folder = os.path.join(out, "download", name)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, url.rsplit("/", 1)[-1])
    with open(path, "wb") as f:
        f.write(data)
    return path, data, digest


def ffmpeg(*args):
    """ffmpeg's stdout for these arguments; it reads only the file named in them."""
    return subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *args, "pipe:1"],
                          check=True, capture_output=True).stdout


def ffmpeg_version():
    first = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    return first.split(" Copyright")[0]


def npy_bytes(array):
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def write_npy(out, name, array):
    data = npy_bytes(array)
    with open(os.path.join(out, name), "wb") as f:
        f.write(data)
    return {"file": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "shape": list(array.shape), "dtype": array.dtype.str}


def source_record(meta, url, digest, size):
    return {"url": url, "bytes": size, "sha256": digest, "licence": meta["licence"],
            "licence_url": meta["licence_url"], "about": meta["about"]}


def penguins(out):
    path, data, digest = fetch("penguins", PENGUINS["url"], out)
    rows, species = [], []
    for row in csv.DictReader(io.StringIO(data.decode("utf-8"))):
        cells = [row[c] for c in COLUMNS]
        if "NA" in cells:
            continue
        rows.append([float(c) for c in cells])
        species.append(SPECIES.index(row["species"]))
    table = np.array(rows, dtype="<f8")
    labels = np.array(species, dtype="u1")
    source = source_record(PENGUINS, PENGUINS["url"], digest, len(data))
    note = (f"The CSV's four numeric columns ({', '.join(COLUMNS)}), each cell parsed with Python's float(); "
            f"the {sum(1 for _ in csv.DictReader(io.StringIO(data.decode('utf-8')))) - len(rows)} rows with NA "
            f"measurements dropped; rows in the CSV's order.")
    return [
        {**write_npy(out, "penguins.npy", table), "columns": COLUMNS, "source": source,
         "credit": PENGUINS["credit"], "processing": note},
        {**write_npy(out, "penguins-species.npy", labels), "codes": SPECIES, "source": source,
         "credit": PENGUINS["credit"], "processing": "Each kept row's species as a code: " +
         ", ".join(f"{i} {s}" for i, s in enumerate(SPECIES)) + "."},
    ]


def apollo_audio(out, version):
    path, data, digest = fetch("apollo11-audio", APOLLO_AUDIO["url"], out)
    pcm = ffmpeg("-i", path, "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "s16le", "-acodec", "pcm_s16le")
    decoded = np.frombuffer(pcm, dtype="<i2")
    clip = np.ascontiguousarray(decoded[AUDIO_START:])
    note = (f"NASA's clip is 8-bit PCM at 22,255 Hz, {len(decoded) / AUDIO_RATE:.2f} s. Decoded to mono int16 at "
            f"{AUDIO_RATE} Hz by {version} (ffmpeg -i a11landing.aiff -ac 1 -ar {AUDIO_RATE} -f s16le "
            f"-acodec pcm_s16le), then samples {AUDIO_START} to the end ({AUDIO_START / AUDIO_RATE:.2f} s to "
            f"{len(decoded) / AUDIO_RATE:.2f} s): the pause, then \"The Eagle has landed\".")
    return [{**write_npy(out, "apollo11-eagle.npy", clip), "rate_hz": AUDIO_RATE,
             "seconds": round(len(clip) / AUDIO_RATE, 3),
             "source": source_record(APOLLO_AUDIO, APOLLO_AUDIO["url"], digest, len(data)),
             "credit": APOLLO_AUDIO["credit"], "processing": note}]


def apollo_photo(out, version):
    path, data, digest = fetch("apollo11-photo", APOLLO_PHOTO["url"], out)
    raw = ffmpeg("-i", path, "-vf", PHOTO_FILTER, "-f", "rawvideo", "-pix_fmt", "gray")
    if len(raw) != PHOTO_SIDE * PHOTO_SIDE:
        sys.exit(f"apollo11-photo: ffmpeg gave {len(raw)} bytes, not {PHOTO_SIDE * PHOTO_SIDE}")
    picture = np.frombuffer(raw, dtype="u1").reshape(PHOTO_SIDE, PHOTO_SIDE).copy()
    note = (f"NASA's 1274 x 1280 JPEG, decoded by {version} with the filter \"{PHOTO_FILTER}\": the 640 x 640 "
            f"square around the bootprint, averaged down to {PHOTO_SIDE} x {PHOTO_SIDE}, in gray.")
    return [{**write_npy(out, "apollo11-bootprint-128.npy", picture),
             "source": source_record(APOLLO_PHOTO, APOLLO_PHOTO["url"], digest, len(data)),
             "credit": APOLLO_PHOTO["credit"], "processing": note}]


def sources_md(samples, version):
    lines = ["# Sample files: sources and licences", "",
             "Written by `web/src/oracle/samples.py`. Each file below is derived from one public source; "
             "the SHA-256 values identify the exact bytes fetched and written.", "",
             f"Decoding used {version}.", ""]
    for s in samples:
        src = s["source"]
        lines += [f"## {s['file']}", "",
                  f"- Shape {tuple(s['shape'])}, dtype `{s['dtype']}`, {s['bytes']:,} bytes, SHA-256 `{s['sha256']}`",
                  f"- Source: <{src['url']}> ({src['bytes']:,} bytes, SHA-256 `{src['sha256']}`); about it: <{src['about']}>",
                  f"- Licence: {src['licence']} (<{src['licence_url']}>)",
                  f"- Made by: {s['processing']}",
                  f"- Credit line: {s['credit']}", ""]
    return "\n".join(lines)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -I web/src/oracle/samples.py <out-dir>")
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    version = ffmpeg_version()
    samples = penguins(out) + apollo_audio(out, version) + apollo_photo(out, version)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({"numpy": np.__version__, "decoder": version, "user_agent": USER_AGENT, "samples": samples}, f, indent=1)
        f.write("\n")
    with open(os.path.join(out, "SOURCES.md"), "w") as f:
        f.write(sources_md(samples, version))
    for s in samples:
        print(f"{s['file']:28} {s['bytes']:7,d} bytes  {s['sha256']}")


if __name__ == "__main__":
    main()
