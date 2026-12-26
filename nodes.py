from pathlib import Path

import folder_paths

from .checkpoint import FOLDER, discover, weight_files

folder_paths.add_model_folder_path(FOLDER, str(Path(folder_paths.models_dir) / FOLDER))


def models():
    return discover(folder_paths.get_folder_paths(FOLDER))


class MossAudioModelLoader:
    CATEGORY = "audio/MOSS-Audio"
    RETURN_TYPES = ("MOSS_AUDIO_PIPE",)
    RETURN_NAMES = ("moss_pipe",)
    FUNCTION = "load_model"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": (list(models()),)}}

    @classmethod
    def IS_CHANGED(cls, model):
        folder = models().get(model)
        if folder is None:
            return float("nan")
        paths = [folder / "config.json", *weight_files(folder)]
        return tuple((str(p), p.stat().st_mtime_ns) for p in paths)

    def load_model(self, model):
        folder = models().get(model)
        if folder is None:
            raise ValueError(f"Install {model} in ComfyUI/models/{FOLDER}/ with all safetensors shards.")
        from .runtime import AudioPipeline
        return (AudioPipeline(folder),)


class MossAudioCaption:
    CATEGORY = "audio/MOSS-Audio"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("caption",)
    FUNCTION = "caption"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "moss_pipe": ("MOSS_AUDIO_PIPE",),
            "audio": ("AUDIO",),
            "prompt": ("STRING", {"default": "Describe the sounds in this audio.", "multiline": True}),
            "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 4096, "step": 1}),
            "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01}),
            "max_audio_secs": ("INT", {"default": 60, "min": 1, "max": 300, "step": 1,
                                       "tooltip": "Analyze only the first N seconds."}),
        }}

    def caption(self, moss_pipe, audio, prompt, max_tokens, temperature, max_audio_secs):
        return (moss_pipe.caption(audio, prompt, max_tokens, temperature, max_audio_secs),)
