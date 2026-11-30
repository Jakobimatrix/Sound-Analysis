"""Tk control construction helpers."""

import tkinter as tk
from tkinter import ttk
from typing import Callable


def add_slider(parent: tk.Widget, label: str, variable: tk.Variable,
               low: float, high: float,
               command: Callable[[str], None],
               readout: tk.Variable | None = None,
               step: float | None = None) -> ttk.Scale:
    """Create a labeled Tk slider and report value changes by callback.
    @param parent: Parent widget.
    @param label: Slider label.
    @param variable: Tk variable.
    @param low: Lower limit.
    @param high: Upper limit.
    @param command: Optional changed callback.
    @param readout: Optional label variable.
    @param step: Optional quantization step.
    @return Constructed ttk.Scale.
    @throws tk.TclError If widgets cannot be created.
    """
    frame = ttk.Frame(parent)
    frame.pack(side="left", fill="x", expand=True, padx=5)
    ttk.Label(frame, text=label).pack()

    def changed(value: str) -> None:
        """Quantize the slider value and dispatch the control callback.
        @param value: Scale string value.
        @return None
        @throws tk.TclError If the variable cannot be updated.
        """
        if step is not None:
            value = str(round(float(value) / step) * step)
            variable.set(float(value))
        command(value)

    scale = ttk.Scale(frame, from_=low, to=high, variable=variable,
                      command=changed)
    scale.pack(fill="x")
    ttk.Label(frame, textvariable=readout or variable).pack()
    return scale
