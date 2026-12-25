"""Audio language models, step 2 of 3: ask one model every question of items.jsonl (one GPU with 80 GB).

    python scripts/audio_lm/ask.py qwen-instruct --dir runs/audio_lm

Models: afnext, qwen-instruct and qwen-thinking (transformers 5.22, qwen-omni-utils), and moss, which needs its
authors' code (--moss-src, a checkout of the MOSS-Audio repository). AF-Next takes one audio per turn, so it gets the
"concat" questions only. The instruct models decode greedily. Qwen3-Omni Thinking samples with its authors' settings,
seeded per question, since greedy decoding makes thinking models repeat themselves. Replies are appended to
<dir>/replies/<model>.jsonl; questions already answered are skipped, so an interrupted run can be started again.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

REPOS = {"afnext": "nvidia/audio-flamingo-next-hf", "qwen-instruct": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
         "qwen-thinking": "Qwen/Qwen3-Omni-30B-A3B-Thinking", "moss": "OpenMOSS-Team/MOSS-Audio-8B-Instruct"}
MAX_NEW = {"effects": 256, "program": 1024}  # new tokens, instruct models
MAX_NEW_THINKING = 16384
SAMPLING_THINKING = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)


class AFNext:
    formats = {"concat"}

    def __init__(self):
        from transformers import AutoProcessor, MusicFlamingoForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(REPOS["afnext"])
        self.model = MusicFlamingoForConditionalGeneration.from_pretrained(
            REPOS["afnext"], dtype=torch.bfloat16, device_map="cuda:0").eval()

    def generate(self, parts, max_new_tokens, seed):
        audio = [p["audio"] for p in parts if "audio" in p]
        assert len(audio) == 1, "AF-Next's chat template keeps one audio per turn"
        text = "\n".join(p["text"] for p in parts if "text" in p)
        conv = [[{"role": "user", "content": [{"type": "text", "text": text}, {"type": "audio", "path": audio[0]}]}]]
        batch = self.processor.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True).to(self.model.device)
        if "input_features" in batch:
            batch["input_features"] = batch["input_features"].to(self.model.dtype)
        out = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, batch["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0], int(new.shape[1])


class Qwen:
    formats = {"concat", "pair"}

    def __init__(self, name):
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        self.thinking = name == "qwen-thinking"
        self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(REPOS[name], dtype=torch.bfloat16,
                                                                          device_map="cuda:0").eval()
        if hasattr(self.model, "disable_talker"):
            self.model.disable_talker()  # text answers only
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(REPOS[name])

    def generate(self, parts, max_new_tokens, seed):
        from qwen_omni_utils import process_mm_info
        conv = [{"role": "user", "content": [{"type": "audio", "audio": p["audio"]} if "audio" in p else
                                             {"type": "text", "text": p["text"]} for p in parts]}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conv, use_audio_in_video=False)
        inputs = self.processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt",
                                padding=True, use_audio_in_video=False).to(self.model.device).to(self.model.dtype)
        if self.thinking:
            torch.manual_seed(seed)
        # Qwen3-Omni takes the cap as thinker_max_new_tokens and silently ignores a plain max_new_tokens.
        out = self.model.generate(**inputs, thinker_max_new_tokens=max_new_tokens, return_audio=False,
                                  thinker_return_dict_in_generate=True, use_audio_in_video=False,
                                  **(SAMPLING_THINKING if self.thinking else dict(do_sample=False)))
        seq = out.sequences if hasattr(out, "sequences") else (out[0].sequences if isinstance(out, tuple) else out)
        new = seq[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0], int(new.shape[1])


class Moss:
    formats = {"concat", "pair"}
    SPAN = "<|audio_bos|><|AUDIO|><|audio_eos|>"

    def __init__(self, src):
        from huggingface_hub import snapshot_download
        sys.path.insert(0, str(src))
        from src.modeling_moss_audio import MossAudioModel
        from src.processing_moss_audio import MossAudioProcessor
        path = snapshot_download(REPOS["moss"])
        self.model = MossAudioModel.from_pretrained(path, trust_remote_code=True, dtype="auto",
                                                    device_map="cuda:0").eval()
        self.processor = MossAudioProcessor.from_pretrained(path, trust_remote_code=True, enable_time_marker=True)

    @staticmethod
    def load_audio(path, sample_rate):
        """MOSS's own loader with soundfile in place of torchaudio.load, which needs more libraries."""
        import soundfile as sf
        import torchaudio
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        w = torch.from_numpy(x.mean(axis=1))
        return (w if sr == sample_rate else torchaudio.functional.resample(w, sr, sample_rate)).numpy()

    def generate(self, parts, max_new_tokens, seed):
        # the processor's own default prompt, with one audio span per audio part, in order
        body = "\n".join(self.SPAN if "audio" in p else p["text"] for p in parts)
        prompt = (f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{body}<|im_end|>\n"
                  "<|im_start|>assistant\n")
        audios = [self.load_audio(p["audio"], self.processor.config.mel_sr) for p in parts if "audio" in p]
        inputs = self.processor(text=prompt, audios=audios, return_tensors="pt").to(self.model.device)
        if inputs.get("audio_data") is not None:
            inputs["audio_data"] = inputs["audio_data"].to(self.model.dtype)
        inputs["audio_input_mask"] = inputs["input_ids"] == self.processor.audio_token_id
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, use_cache=True)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new, skip_special_tokens=True), int(new.shape[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=sorted(REPOS))
    ap.add_argument("--dir", type=Path, required=True, help="the folder prepare.py wrote")
    ap.add_argument("--moss-src", type=Path, help="checkout of the MOSS-Audio repository (moss only)")
    a = ap.parse_args()
    if a.model == "moss" and not a.moss_src:
        ap.error("moss needs --moss-src")

    out = a.dir / "replies" / f"{a.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["item_id"] for line in out.open()} if out.exists() else set()
    model = AFNext() if a.model == "afnext" else Moss(a.moss_src) if a.model == "moss" else Qwen(a.model)
    items = [it for it in map(json.loads, (a.dir / "items.jsonl").open())
             if it["fmt"] in model.formats and it["item_id"] not in done]
    print(f"{len(items)} questions to ask, {len(done)} answered before", flush=True)
    failed = 0
    with out.open("a") as fh, torch.inference_mode():
        for i, it in enumerate(items):
            seed = int(hashlib.sha256(it["item_id"].encode()).hexdigest()[:8], 16)
            max_new = MAX_NEW_THINKING if a.model == "qwen-thinking" else MAX_NEW[it["probe"]]
            t0 = time.time()
            try:
                reply, tokens, error = *model.generate(it["content"], max_new, seed), None
            except Exception as e:  # keep going; the scores count errors
                reply, tokens, error = "", 0, f"{type(e).__name__}: {e}"
                torch.cuda.empty_cache()
                failed += 1
            fh.write(json.dumps({"item_id": it["item_id"], "model": REPOS[a.model], "reply": reply,
                                 "new_tokens": tokens, "hit_max": tokens >= max_new,
                                 "seconds": round(time.time() - t0, 2), "error": error}, ensure_ascii=False) + "\n")
            fh.flush()
            if failed == i + 1 == 3:
                sys.exit(f"the first three questions failed: {error}")
    print(f"{len(items) - failed} answers, {failed} errors -> {out}")


if __name__ == "__main__":
    main()
