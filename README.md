# VelvetVoice
<p align="center">
  <a href="https://huggingface.co/YatharthS/VelvetVoice">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E" alt="Hugging Face Model">
  </a>
  &nbsp;
  <a href="https://huggingface.co/spaces/YatharthS/VelvetVoice">
    <img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg" alt="Hugging Face Space">
  </a>
  &nbsp;
  <a href="https://colab.research.google.com/drive/1NpWVqZz1OkqQqregF9VystcBgrwHlVJy">
    <img src="https://img.shields.io/badge/Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white" alt="Colab Notebook">
  </a>

</p>

VelvetVoice is a lightweight, high-speed Text-to-Speech model built on a 1-step flow-matching architecture. It supports voice cloning, low-latency streaming along with unique features such as text-prompted voice generation and complex text normalization.




https://github.com/user-attachments/assets/d59fb89f-ee74-4eb5-9347-d67fc9ef99d0





## Main Features

- Fast & Lightweight: Runs at 60x–600x realtime on GPU (2x–20x on CPU) in ~250 MB to <2.5 GB RAM.
- Flexible Voice Control: Supports voice cloning, preset characters, and text-prompted voices (emotion, pitch, timbre, speed).
- Neural Text Normalization: Converts complex symbols and formatting into natural speech.
  
## Installation

Install VelvetVoice directly from GitHub:

```bash
pip install git+https://github.com/ysharma3501/VelvetVoice.git
```

Optionally, if you plan to use text-normalizer on GPU, you should also install the appropriate llama-cpp-python wheel according to your cuda version.

```
pip install llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/<cuda-version>
```


## Simple Usage

You can try it locally, colab, or spaces.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1NpWVqZz1OkqQqregF9VystcBgrwHlVJy?usp=sharing)
[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/YatharthS/VelvetVoice)

#### 1. Load the Model

```python
from velvet_tts import VelvetVoice

velvet = VelvetVoice(
    bundle="small",  # "small" or "mini"
    device="cpu",    # "cpu" or "cuda"
    flow_gain=1.0,
)
```

#### 2. Preset Character Generation

Check [information/characters.txt](https://github.com/ysharma3501/VelvetVoice/blob/main/information/characters.txt) for the full list of built-in voices.

```python
text = "Hey, this is VelvetVoice!"
voice_name = "anna"

## Saves to output_path
audio = velvet.gen(text, voice=voice_name, output_path="output.wav")

# audio_array = audio.waveforms[0]
# audio_sr = audio.sampling_rate
```

#### 3. Text-Prompted Voice Generation

Check [information/character_creation.txt](https://github.com/ysharma3501/VelvetVoice/blob/main/information/character_creation.md) for details on crafting voice prompts.

```python
text = "Hey, this is a scary zombie."
description = "A scary dangerous zombie voice."

control_voice = velvet.generate_voice(
    description=description,
    #speed=1.0 ## Should be around 0.5-1.5, higher is more speed.
    #pitch=0.0, ## Should be around -4 to 4, higher is higher pitch.
    #emotion='', ## Should be one of these: calm, happy, sad, angry, fearful, surprise, disgust.
    #gender='', ## Should be male or female.
)
audio = velvet.gen(text, voice=control_voice, output_path="output_zombie.wav")
```

#### 4. Voice Cloning

```python
text = "Hey, this is a cool character!"
voice_path = "clone.wav"

audio = velvet.gen(text, voice=voice_path, output_path="output_cloned.wav")
```

#### 5. Complex Text Normalization

Works with any of the voice modes above.

```python
text = "For x ∈ [-3, 5), |2x - 1/2| ≤ 10.5 when x ≠ 0."
voice_name = "anna"

normalized_text = velvet.normalize(text)
audio = velvet.gen(normalized_text, voice=voice_name, output_path="output_complex.wav")
```

Check out [advanced_usage.md](https://github.com/ysharma3501/VelvetVoice/blob/main/information/advanced_usage.md) for fast streaming generation, batch generation, and more.

## Tips
- Please use at minimum a 3 second audio file for voice cloning.
- Check out [information](https://github.com/ysharma3501/VelvetVoice/tree/main/information) folder. There is lots of information about control, advanced usage, and more.
- To improve speed and quality if you are using GPU, try utilizing batch feature. Significantly increases speed. 


## Other Info

Q: When should I use ```velvet.normalize()```?

A: For standard sentences, you don't need to. However complex sentences with symbols, different notations, etc., normalize will significantly increase accuracy and quality.

Q: Does it require an internet connection after installation?

A: No. Once the model weights are downloaded on the first run, everything runs 100% locally and offline on your machine.

Q: Can it use less memory?

A: Although VelvetVoice is already very efficient, there are several parts to optimize that can reduce memory usage significantly. Should come later.

## Community
- [UI app](https://github.com/bertyhell/velvet-voice-ui): Easy to use UI app for VelvetVoice
- [OpenAI API](https://github.com/rpfilomeno/VelvetVoice-openai-api.git): Simple OpenAI format API to use VelvetVoice
- [ComfyUI VelvetVoice](https://github.com/UnlimitedEditing/ComfyUI-VelvetVoiceGlue): ComfyUI node to use VelvetVoice

Thanks to all community contributions!

## Roadmap

- [x] Release model and code
- [x] Colab Notebook for simple usage
- [ ] Huggingface spaces demo
- [ ] Optimize code further
- [ ] Stronger and more controls
      
## Acknowledgements
- [Pocket-TTS](https://github.com/kyutai-labs/pocket-tts.git) for their excellent code and model.
- [MioCodec](https://github.com/Aratako/MioCodec.git) for their great codec.
- [Granite-R2-small](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) for their fantastic retrieval model.
- [MNN-Pocket](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) for their wonderful small LM.
  
## Final Notes

The model and code are licensed under the CC-BY-4.0 and Apache 2.0 license respectively, they permit research, personal, and commercial uses given attribution. See LICENSE for details.

Stars/Likes would be appreciated, thank you.

Email: yatharthsharma3501@gmail.com
