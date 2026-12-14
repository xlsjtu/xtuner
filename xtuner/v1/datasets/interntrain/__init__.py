"""Opt-in H InternTrain loader; importing this package loads no native code."""


def __getattr__(name):
    if name == "HNativeDataloaderConfig":
        from .h_native import HNativeDataloaderConfig

        return HNativeDataloaderConfig
    raise AttributeError(name)


__all__ = ["HNativeDataloaderConfig"]
