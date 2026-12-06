# Sample files: sources and licences

Written by `web/src/oracle/samples.py`. Each file below is derived from one public source; the SHA-256 values identify the exact bytes fetched and written.

Decoding used ffmpeg version 8.1.2.

## penguins.npy

- Shape (342, 4), dtype `<f8`, 11,072 bytes, SHA-256 `44ef905408a3b4299c2ff10dd167843fc218da04d7ec5a76719aaefd420ab4b7`
- Source: <https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv> (15,241 bytes, SHA-256 `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93`); about it: <https://allisonhorst.github.io/palmerpenguins/>
- Licence: CC0 1.0 Universal (public domain dedication) (<https://creativecommons.org/publicdomain/zero/1.0/>)
- Made by: The CSV's four numeric columns (bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g), each cell parsed with Python's float(); the 2 rows with NA measurements dropped; rows in the CSV's order.
- Credit line: Palmer penguins: Gorman, Williams & Fraser (2014), Palmer Station LTER, via the palmerpenguins package by Horst, Hill & Gorman. CC0.

## penguins-species.npy

- Shape (342,), dtype `|u1`, 470 bytes, SHA-256 `555b971d5db36df5d53cd3e9d1a48c780b9cf22c1ba486ec690d909bd93f4ce5`
- Source: <https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv> (15,241 bytes, SHA-256 `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93`); about it: <https://allisonhorst.github.io/palmerpenguins/>
- Licence: CC0 1.0 Universal (public domain dedication) (<https://creativecommons.org/publicdomain/zero/1.0/>)
- Made by: Each kept row's species as a code: 0 Adelie, 1 Chinstrap, 2 Gentoo.
- Credit line: Palmer penguins: Gorman, Williams & Fraser (2014), Palmer Station LTER, via the palmerpenguins package by Horst, Hill & Gorman. CC0.

## apollo11-eagle.npy

- Shape (14952,), dtype `<i2`, 30,032 bytes, SHA-256 `ec05f6fedfbbbf513068b3b95c9289f9c9100317f2e8e3a4f72cebdae6c65299`
- Source: <https://nssdc.gsfc.nasa.gov/planetary/lunar/a11landing.aiff> (79,926 bytes, SHA-256 `04732da62b5404a3402ad6bf7dc714f12540054df7495dd4369c733f240e4a0d`); about it: <https://nssdc.gsfc.nasa.gov/planetary/sound/index.html>
- Licence: Public domain (a work of NASA, a US government agency) (<https://www.nasa.gov/nasa-brand-center/images-and-media/>)
- Made by: NASA's clip is 8-bit PCM at 22,255 Hz, 3.59 s. Decoded to mono int16 at 8000 Hz by ffmpeg version 8.1.2 (ffmpeg -i a11landing.aiff -ac 1 -ar 8000 -f s16le -acodec pcm_s16le), then samples 13760 to the end (1.72 s to 3.59 s): the pause, then "The Eagle has landed".
- Credit line: Audio: NASA, Apollo 11 air-to-ground, 20 July 1969 (public domain), from NASA's NSSDCA.

## apollo11-bootprint-128.npy

- Shape (128, 128), dtype `|u1`, 16,512 bytes, SHA-256 `1bdbe33e5bb2bcdd6572b418615e956f9f2e8d961d880363212ba1f50312fcda`
- Source: <https://images-assets.nasa.gov/image/as11-40-5878/as11-40-5878~medium.jpg> (275,174 bytes, SHA-256 `f85a6d5e77b18badaa04bd2971722022d34da31d7bdc0bd65417c8c80a7bf3af`); about it: <https://images.nasa.gov/details/as11-40-5878>
- Licence: Public domain (a work of NASA, a US government agency) (<https://www.nasa.gov/nasa-brand-center/images-and-media/>)
- Made by: NASA's 1274 x 1280 JPEG, decoded by ffmpeg version 8.1.2 with the filter "crop=640:640:520:510,scale=128:128:flags=area,format=gray": the 640 x 640 square around the bootprint, averaged down to 128 x 128, in gray.
- Credit line: Photo: NASA, Apollo 11, AS11-40-5878, a bootprint in the lunar soil, 20 July 1969 (public domain).
