from .nodes import MossAudioCaption, MossAudioModelLoader

NODE_CLASS_MAPPINGS = {
    "MossAudioModelLoader": MossAudioModelLoader,
    "MossAudioCaption": MossAudioCaption,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MossAudioModelLoader": "MOSS-Audio Model Loader",
    "MossAudioCaption": "MOSS-Audio Caption",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
