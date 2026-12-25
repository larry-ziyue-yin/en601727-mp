# Data

`tasks/` has the tasks, one JSON object per line: the hidden program, the three example and ten hidden clips, the seed, the versions of the language and the judge, and a checksum.

`clips/` lists the clips of four pools: `speech` and `nonspeech` for the tasks, `detector_speech` and `detector_nonspeech` for training the detectors. Each row has the speaker (or singer, player, uploader), the split, the file inside the corpora folder and the offset. No speaker of a test split is in a detector's pool or in development clips of the same kind. 23 uploaders of FSD50K have clips in the non-speech test and other clips, of another kind, in the development part of `nonspeech`; no detector was trained on the latter, and no result in the report uses them.

## Recordings

`scripts/prepare_clips.py` cuts the clips (4 s, 44.1 kHz, mono, -23 LUFS, followed by 0.5 s of silence) from the original collections. Download the ones you need and unpack them into one folder with these names:

| folder | collection | licence | expected inside |
|---|---|---|---|
| `vctk` | [VCTK 0.92](https://doi.org/10.7488/ds/2645) | CC BY 4.0 | `wav48_silence_trimmed/` |
| `daps` | [DAPS](https://doi.org/10.5281/zenodo.4660670) | CC BY-NC 4.0 | `clean/` |
| `fsd50k` | [FSD50K](https://doi.org/10.5281/zenodo.4060432), only clips under CC0 or CC BY | per clip | `FSD50K.dev_audio/`, `FSD50K.eval_audio/` |
| `vocalset` | [VocalSet 1.0](https://doi.org/10.5281/zenodo.1193957) | CC BY 4.0 | `FULL/` |
| `jacrc` | [Jingju a Cappella Recordings Collection 2.0](https://doi.org/10.5281/zenodo.6536490) | CC BY 4.0 | `JaCRC-recordings/` |
| `gtsinger` | [GTSinger](https://huggingface.co/datasets/AaronZ345/GTSinger) | CC BY-NC-SA 4.0 | `Chinese/`, `English/`, ... |
| `tinysol` | [TinySOL 6.0](https://doi.org/10.5281/zenodo.3685367) | CC BY 4.0 | `Brass/`, `Strings/`, ... |
| `good_sounds` | [Good-sounds](https://doi.org/10.5281/zenodo.4588740) | CC BY-NC 4.0 | `good-sounds/sound_files/` |
| `guitarset` | [GuitarSet 1.1.0](https://doi.org/10.5281/zenodo.3371780), microphone recordings | CC BY 4.0 | `*_mic.wav` |
| `cbf` | [CBFdataset 1.2](https://doi.org/10.5281/zenodo.5744336) | CC BY 4.0 | `Player1/`, `Player2/`, ... |

The speech tests need `vctk` and `daps`, the non-speech test the other eight. The remaining clips of `nonspeech` and the detectors' pools also use:

| folder | collection | licence | expected inside |
|---|---|---|---|
| `ears` | [EARS](https://github.com/facebookresearch/ears_dataset) | CC BY-NC 4.0 | `p002/`, `p004/`, ... |
| `adovoc_pro` | [AdoVoc Pro](https://doi.org/10.5281/zenodo.3383118) | CC BY 4.0 | `AdoVoc Pro/` |
| `brid` | [BRID](https://doi.org/10.5281/zenodo.14051323) | CC BY 4.0 | `Data/` |
| `danbau_notes` | [DanBau-Notes 1.0.0](https://doi.org/10.5281/zenodo.24722656) | CC BY 4.0 | `DanBau_Dataset_v1/` |
| `dynamic_percussion` | [Dynamic Percussion Dataset 1.1.0](https://doi.org/10.5281/zenodo.3780109) | CC BY 4.0 | `DynamicPercussionDataset/` |

`clips/nonspeech_sources.csv` gives the source, author and licence of every clip of the `nonspeech` pool; for the Freesound clips of FSD50K these are the terms of the single recordings.
