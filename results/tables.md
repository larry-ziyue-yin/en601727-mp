# Results on the two tests

Written by `scripts/tables.py` from the per-task files next to it. Searches: mean of three seeds at 54,000 evaluations; language models: one run.

## Speech test, 500 tasks (100 per length)

| tasks passed | 1 step | 2 | 3 | 4 | 5 | all | 95% interval |
|---|---|---|---|---|---|---|---|
| Search, no list | 100 | 100 | 90.3 | 61 | 39.3 | **390.7** | 374–407 |
| + detector trained on speech | 100 | 100 | 95 | 71.7 | 43.3 | **410** | 395–425 |
| + detector trained on both | 100 | 100 | 94.3 | 74 | 45.3 | **413.7** | 399–428 |
| + exact list | 100 | 100 | 95.3 | 80.3 | 50.7 | **426.3** | 412–440 |
| LLM, Qwen3.5-27B | 91 | 55 | 22 | 4 | 1 | **173** | 152–194 |
| LLM, Sonnet 4.6 | 93 | 76 | 36 | 9 | 1 | **215** | 194–236 |
| LLM, Qwen3.5-27B + detector's list | 93 | 80 | 37 | 11 | 2 | **223** | 201–245 |
| True structure | 100 | 100 | 98 | 92 | 78 | **468** | 457–478 |

| comparison | passes | tasks ahead | p (sign test) |
|---|---|---|---|
| exact_list vs no_list | 426.3 : 390.7 | 82 : 22 | 2.6e-09 |
| detector_speech vs no_list | 410 : 390.7 | 64 : 29 | 0.00037 |
| exact_list vs detector_speech | 426.3 : 410 | 50 : 25 | 0.0052 |
| detector_both vs no_list | 413.7 : 390.7 | 71 : 31 | 9.3e-05 |
| llm_qwen35_list vs llm_qwen35 | 223 : 173 | 64 : 14 | 8.6e-09 |
| llm_sonnet46 vs llm_qwen35 | 215 : 173 | 59 : 17 | 1.4e-06 |
| detector_speech vs llm_sonnet46 | 410 : 215 | 229 : 7 | 1.4e-58 |
| no_list vs llm_sonnet46 | 390.7 : 215 | 223 : 11 | 1.7e-52 |
| detector_speech vs no_list at 27,000 | 378 : 349 | 79 : 23 | 2.3e-08 |
| exact_list vs no_list at 27,000 | 403.7 : 349 | 105 : 17 | 1.1e-16 |

| detector trained on | list size | recall | precision | tasks missing an effect | gap to the exact list closed |
|---|---|---|---|---|---|
| speech | 3.8 | 0.97 | 0.75 | 36 | 54% (30 to 76) |
| both | 3.7 | 0.98 | 0.77 | 34 | 64% (41 to 89) |

## Non-speech test, 300 tasks (60 per length)

| tasks passed | 1 step | 2 | 3 | 4 | 5 | all | 95% interval |
|---|---|---|---|---|---|---|---|
| Search, no list | 60 | 58 | 53.3 | 37.7 | 18.7 | **227.7** | 215–240 |
| + detector trained on speech | 60 | 57.7 | 49.7 | 33 | 16 | **216.3** | 203–230 |
| + detector trained on non-speech | 60 | 57.3 | 51.7 | 44.3 | 23.3 | **236.7** | 225–249 |
| + detector trained on both | 60 | 57.7 | 51.7 | 42.3 | 22.3 | **234** | 221–246 |
| + exact list | 60 | 60 | 56 | 45 | 23.3 | **244.3** | 233–255 |
| True structure | 60 | 60 | 57 | 54 | 48 | **279** | 270–287 |

| tasks passed (of 100) | singing | instruments | sound effects |
|---|---|---|---|
| Search, no list | 80.7 | 79 | 68 |
| + detector trained on speech | 77.7 | 70.7 | 68 |
| + detector trained on non-speech | 82 | 79.7 | 75 |
| + detector trained on both | 81.7 | 78.7 | 73.7 |
| + exact list | 83.7 | 80.3 | 80.3 |
| True structure | 89 | 97 | 93 |

| comparison | passes | tasks ahead | p (sign test) |
|---|---|---|---|
| exact_list vs no_list | 244.3 : 227.7 | 51 : 23 | 0.0015 |
| detector_speech vs no_list | 216.3 : 227.7 | 33 : 51 | 0.063 |
| detector_nonspeech vs no_list | 236.7 : 227.7 | 45 : 26 | 0.032 |
| detector_both vs no_list | 234 : 227.7 | 46 : 31 | 0.11 |
| exact_list vs detector_nonspeech | 244.3 : 236.7 | 44 : 34 | 0.31 |
| detector_speech vs no_list at 27,000 | 198.7 : 206.3 | 36 : 46 | 0.32 |
| exact_list vs no_list at 27,000 | 231.7 : 206.3 | 63 : 19 | 1.1e-06 |

| detector trained on | list size | recall | precision | tasks missing an effect | gap to the exact list closed |
|---|---|---|---|---|---|
| speech | 4.4 | 0.91 | 0.61 | 73 | -68% (-212 to -9) |
| nonspeech | 4.3 | 0.97 | 0.66 | 25 | 54% (8 to 104) |
| both | 4.1 | 0.97 | 0.70 | 23 | 38% (-13 to 79) |

## Other thresholds of the judge, speech test

| MR-STFT at most / SI-SDR at least (dB) | 0.05 / 35 | 0.08 / 30 | 0.13 / 25.7 | 0.25 / 20 | 0.5 / 15 | 1 / 10 | 1.2 / 9 |
|---|---|---|---|---|---|---|---|
| Search, no list | 278 | 330 | 391 | 469 | 497 | 500 | 500 |
| + detector trained on speech | 289 | 343 | 410 | 474 | 497 | 500 | 500 |
| + exact list | 303 | 357 | 426 | 479 | 497 | 500 | 500 |
| LLM, Qwen3.5-27B | 129 | 149 | 173 | 254 | 367 | 460 | 472 |
| LLM, Sonnet 4.6 | 155 | 181 | 215 | 284 | 392 | 469 | 475 |
| LLM, Qwen3.5-27B + detector's list | 169 | 192 | 223 | 289 | 408 | 477 | 481 |

## What the generator rejects

| set | steps | drawn | kept | a step does nothing | a step is absorbed after refitting |
|---|---|---|---|---|---|
| speech test | 1 | 120 | 105 | 15 | 0 |
| speech test | 2 | 160 | 114 | 26 | 20 |
| speech test | 3 | 200 | 111 | 52 | 37 |
| speech test | 4 | 340 | 105 | 133 | 102 |
| speech test | 5 | 480 | 104 | 201 | 175 |
| speech dev | 1 | 72 | 64 | 8 | 0 |
| speech dev | 2 | 144 | 99 | 33 | 12 |
| speech dev | 3 | 144 | 69 | 39 | 36 |
| speech dev | 4 | 216 | 73 | 79 | 64 |
| speech dev | 5 | 312 | 67 | 132 | 113 |
| nonspeech test | 1 | 120 | 102 | 18 | 0 |
| nonspeech test | 2 | 120 | 72 | 31 | 17 |
| nonspeech test | 3 | 180 | 63 | 55 | 62 |
| nonspeech test | 4 | 320 | 68 | 179 | 73 |
| nonspeech test | 5 | 408 | 64 | 220 | 124 |
