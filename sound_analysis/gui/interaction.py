"""Averaging-region state and linked Matplotlib mouse interaction."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from matplotlib.backend_bases import cursors


def nearest_stft_index(stft_times: np.ndarray, time_value: float) -> int:
    """Find the nearest STFT frame, preferring the earlier tie.
    @param stft_times: Sorted STFT frame times.
    @param time_value: Requested time.
    @return Nearest frame index, preferring the earlier frame on a tie.
    @throws None
    """
    if len(stft_times) == 0:
        return 0
    index = int(np.searchsorted(stft_times, time_value))
    if index <= 0:
        return 0
    if index >= len(stft_times):
        return len(stft_times) - 1
    if time_value - stft_times[index - 1] <= stft_times[index] - time_value:
        return index - 1
    return index


def enforce_gap(start: int, end: int, gap: int, last: int) -> tuple[int, int]:
    """Expand an interval to meet its minimum gap and recording bounds.
    @param start: Initial start frame index.
    @param end: Initial end frame index.
    @param gap: Minimum interval width in frames.
    @param last: Last valid frame index.
    @return Start/end indices satisfying the gap and bounds.
    @throws None
    """
    if end - start >= gap:
        return start, end
    start = int(np.floor((start + end) / 2 - gap / 2))
    end = start + gap
    if start < 0:
        start, end = 0, gap
    if end > last:
        end, start = last, last - gap
    return start, end


@dataclass
class RegionSelection:
    """Maintain averaging interval frame indices and snapping rules."""

    stft_times: np.ndarray
    minimum_gap: int = 1
    indices: tuple[int, int] = (0, 0)
    average: tuple[float, float] | None = None

    def configure(self, nperseg: int, hop_samples: int,
                  duration: float) -> bool:
        """Snap the averaging region and set its minimum frame gap.
        @param nperseg: STFT segment length.
        @param hop_samples: STFT frame stride.
        @param duration: Recording duration.
        @return True when the average interval was reconfigured.
        @throws None
        """
        last = len(self.stft_times) - 1
        if last < 0:
            self.average = None
            return True
        if last == 0:
            self.minimum_gap, self.indices = 0, (0, 0)
            self.average = (0.0, float(duration))
            return True
        self._configure_multiple_frames(nperseg, hop_samples, last)
        return True

    def _configure_multiple_frames(self, nperseg: int, hop: int,
                                   last: int) -> None:
        """Configure a bounded interval when multiple STFT frames exist.
        @param nperseg: STFT segment length.
        @param hop: STFT frame stride.
        @param last: Last valid frame index.
        @return None
        @throws None
        """
        self.minimum_gap = min(max(1, (nperseg + hop - 1) // hop), last)
        start, end = self._initial_indices(last)
        start, end = enforce_gap(start, end, self.minimum_gap, last)
        self.indices = start, end
        self.average = (float(self.stft_times[start]), float(self.stft_times[end]))

    def _initial_indices(self, last: int) -> tuple[int, int]:
        """Return the full region or snap the previous region to frames.
        @param last: Last valid frame index.
        @return Full interval or the old interval snapped to frame times.
        @throws None
        """
        if self.average is None:
            return 0, last
        start = nearest_stft_index(self.stft_times, self.average[0])
        end = nearest_stft_index(self.stft_times, self.average[1])
        return (end, start) if start > end else (start, end)

    def move_boundary(self, boundary: str, time_value: float) -> bool:
        """Move one averaging boundary while preserving its minimum gap.
        @param boundary: Left or right interval boundary.
        @param time_value: Requested boundary time.
        @return True when frame indices changed.
        @throws ValueError If boundary is not left or right.
        """
        if len(self.stft_times) < 2:
            return False
        start, end = self.indices
        last = len(self.stft_times) - 1
        target = nearest_stft_index(self.stft_times, time_value)
        updated = self._move_left(start, end, target, last) if boundary == "left" else self._move_right(start, end, target, last)
        if boundary not in ("left", "right"):
            raise ValueError(f"Unknown averaging boundary: {boundary}")
        return self.set_indices(*updated)

    def _move_left(self, start: int, end: int, target: int,
                   last: int) -> tuple[int, int]:
        """Move the left boundary without crossing the right boundary.
        @param start: Current start index.
        @param end: Current end index.
        @param target: Requested start index.
        @param last: Last valid frame index.
        @return New bounded start/end indices.
        @throws None
        """
        start = target
        if end - start < self.minimum_gap:
            end = min(last, start + self.minimum_gap)
            start = end - self.minimum_gap if end - start < self.minimum_gap else start
        return start, end

    def _move_right(self, start: int, end: int, target: int,
                    last: int) -> tuple[int, int]:
        """Move the right boundary without crossing the left boundary.
        @param start: Current start index.
        @param end: Current end index.
        @param target: Requested end index.
        @param last: Last valid frame index.
        @return New bounded start/end indices.
        @throws None
        """
        end = target
        if end - start < self.minimum_gap:
            start = max(0, end - self.minimum_gap)
            end = start + self.minimum_gap if end - start < self.minimum_gap else end
        return start, end

    def set_indices(self, start: int, end: int) -> bool:
        """Set frame indices and update the interval time values.
        @param start: Start frame index.
        @param end: End frame index.
        @return True when frame indices changed.
        @throws None
        """
        if (start, end) == self.indices:
            return False
        self.indices = start, end
        self.average = float(self.stft_times[start]), float(self.stft_times[end])
        return True

    def translate(self, frame_offset: int,
                  original: tuple[int, int] | None = None) -> bool:
        """Move an interval by frames while preserving its width.
        @param frame_offset: Requested frame offset.
        @param original: Optional interval to translate from.
        @return True when frame indices changed.
        @throws None
        """
        start, end = original or self.indices
        last = len(self.stft_times) - 1
        offset = max(-start, min(frame_offset, last - end))
        return self.set_indices(start + offset, end + offset)


class InteractionController:
    """Manage cursor, crosshair, blitting, and averaging-region gestures."""

    def __init__(self, plots, cursor_var, schedule_update: Callable[[], None]):
        """Initialize region interaction state and connect plot events.
        @param plots: PlotManager owning the three views.
        @param cursor_var: Tk string variable displaying pointer coordinates.
        @param schedule_update: Debounced analysis callback.
        @return None
        @throws None
        """
        self.plots, self.cursor_var = plots, cursor_var
        self.schedule_update = schedule_update
        self.region = RegionSelection(np.empty(0))
        self.crosshairs, self.region_lines, self.backgrounds = {}, {}, {}
        self.active_axis, self.dragging = None, None
        self.translation_anchor, self.translation_start = None, None
        self.canvases = plots.canvases
        self.canvas_cursors = {canvas: cursors.SELECT_REGION for canvas in self.canvases.values()}
        self._connect_events()

    @property
    def average_region(self) -> tuple[float, float] | None:
        """Return the current averaging interval in seconds.
        @return Current averaging interval in seconds.
        @throws None
        """
        return self.region.average

    def _connect_events(self) -> None:
        """Bind Matplotlib mouse and draw events on each canvas.
        @return None
        @throws tk.TclError If Matplotlib cannot register canvas callbacks.
        """
        for canvas in self.canvases.values():
            canvas.set_cursor(cursors.SELECT_REGION)
            for name, callback in self._event_bindings():
                canvas.mpl_connect(name, callback)

    def _event_bindings(self) -> tuple[tuple[str, Callable], ...]:
        """Return the event names and corresponding interaction handlers.
        @return Matplotlib event names and handlers.
        @throws None
        """
        return (("motion_notify_event", self.on_mouse_move),
                ("button_press_event", self.on_mouse_press),
                ("button_release_event", self.on_mouse_release),
                ("figure_leave_event", self.on_figure_leave),
                ("draw_event", self.cache_backgrounds))

    def configure_region(self, times: np.ndarray, nperseg: int,
                         hop: int, duration: float) -> None:
        """Configure frame snapping and the initial averaging region.
        @param times: STFT frame times.
        @param nperseg: STFT segment length.
        @param hop: STFT frame stride.
        @param duration: Recording duration.
        @return None
        @throws None
        """
        self.region.stft_times = times
        self.region.configure(nperseg, hop, duration)
        self.update_region_lines()

    def add_artists(self, axes: set) -> None:
        """Create crosshair and averaging-boundary artists on rebuilt axes.
        @param axes: Rebuilt axes receiving interaction artists.
        @return None
        @throws None
        """
        for axis in axes:
            self.add_crosshair(axis)
            if axis in (self.plots.spectrogram.axis, self.plots.cwt.axis):
                self.add_region_lines(axis)

    def remove_artists(self, axes: set) -> None:
        """Forget artists removed when plot axes are rebuilt.
        @param axes: Axes whose old interaction artists were cleared.
        @return None
        @throws None
        """
        for mapping in (self.crosshairs, self.region_lines, self.backgrounds):
            for axis in axes:
                mapping.pop(axis, None)

    def add_crosshair(self, axis) -> None:
        """Create hidden animated crosshair lines on one axis.
        @param axis: Plot axis receiving crosshair lines.
        @return None
        @throws None
        """
        xmid, ymid = self._axis_midpoint(axis)
        animated = self.canvases[axis].supports_blit
        vertical = axis.axvline(xmid, color="magenta", linestyle="--",
                                linewidth=0.8, visible=False, zorder=10,
                                animated=animated)
        horizontal = axis.axhline(ymid, color="magenta", linestyle="--",
                                  linewidth=0.8, visible=False, zorder=10,
                                  animated=animated)
        self.crosshairs[axis] = vertical, horizontal

    def _axis_midpoint(self, axis) -> tuple[float, float]:
        """Calculate the center of the axis data limits.
        @param axis: Axis whose data limits are read.
        @return Midpoint of the x and y limits.
        @throws None
        """
        return sum(axis.get_xlim()) / 2, sum(axis.get_ylim()) / 2

    def add_region_lines(self, axis) -> None:
        """Create linked vertical lines for the averaging interval.
        @param axis: Time-frequency axis receiving boundary lines.
        @return None
        @throws None
        """
        if self.average_region is None:
            return
        start, end = self.average_region
        animated = self.canvases[axis].supports_blit
        self.region_lines[axis] = tuple(
            axis.axvline(value, color="white", linestyle=":", linewidth=1.5,
                         zorder=11, animated=animated)
            for value in (start, end)
        )

    def update_region_lines(self) -> None:
        """Move existing boundary artists to the current interval.
        @return None
        @throws None
        """
        if self.average_region is None:
            return
        for axis, lines in self.region_lines.items():
            for line, value in zip(lines, self.average_region):
                line.set_xdata([value, value])

    def set_indices(self, start: int, end: int) -> bool:
        """Set frame indices and update the interval time values.
        @param start: New interval start frame.
        @param end: New interval end frame.
        @return True when interval changed.
        @throws None
        """
        changed = self.region.set_indices(start, end)
        if changed:
            self.update_region_lines()
            self.schedule_update()
        return changed

    def move_region(self, boundary: str, time_value: float) -> bool:
        """Move an interval boundary and schedule recalculation.
        @param boundary: Left or right averaging boundary.
        @param time_value: Requested boundary time.
        @return True when interval changed.
        @throws ValueError If boundary is invalid.
        """
        changed = self.region.move_boundary(boundary, time_value)
        if changed:
            self.update_region_lines()
            self.schedule_update()
        return changed

    def boundary_near_mouse(self, event):
        """Find the closest interval line within eight display pixels.
        @param event: Matplotlib mouse event.
        @return Nearest boundary name within eight display pixels, else None.
        @throws None
        """
        axis = event.inaxes
        if axis not in self.region_lines or event.x is None:
            return None
        yvalue = self._mid_y(axis)
        distances = self._boundary_distances(axis, event.x, yvalue)
        distance, boundary = min(distances)
        return boundary if distance <= 8 else None

    def _mid_y(self, axis) -> float:
        """Choose a valid vertical coordinate for pixel-distance calculations.
        @param axis: Axis whose y scale determines the midpoint.
        @return Geometric midpoint for log scale, arithmetic otherwise.
        @throws None
        """
        low, high = axis.get_ylim()
        return np.sqrt(low * high) if axis.get_yscale() == "log" else (low + high) / 2

    def _boundary_distances(self, axis, mouse_x: float,
                            yvalue: float) -> list[tuple[float, str]]:
        """Measure pixel distance from the pointer to each boundary.
        @param axis: Axis containing region lines.
        @param mouse_x: Mouse x coordinate in display pixels.
        @param yvalue: Data y coordinate for transforming line position.
        @return Pixel distance and boundary name pairs.
        @throws None
        """
        distances = []
        for name, line in zip(("left", "right"), self.region_lines[axis]):
            xpixel = axis.transData.transform((line.get_xdata()[0], yvalue))[0]
            distances.append((abs(mouse_x - xpixel), name))
        return distances

    def set_cursor(self, canvas, cursor) -> None:
        """Avoid redundant cursor updates on a Tk Matplotlib canvas.
        @param canvas: Tk Matplotlib canvas.
        @param cursor: Matplotlib cursor constant.
        @return None
        @throws tk.TclError If Tk cannot update the cursor.
        """
        if self.canvas_cursors[canvas] != cursor:
            canvas.set_cursor(cursor)
            self.canvas_cursors[canvas] = cursor

    def on_mouse_press(self, event) -> None:
        """Start left-boundary dragging or right-button translation.
        @param event: Matplotlib mouse-press event.
        @return None
        @throws None
        """
        if event.button not in (1, 3) or event.xdata is None:
            return
        boundary = self.boundary_near_mouse(event)
        if boundary is not None and len(self.region.stft_times) >= 2:
            self._begin_drag(boundary, event)

    def _begin_drag(self, boundary: str, event) -> None:
        """Save drag state and set the pointer to the move cursor.
        @param boundary: Region boundary selected by the user.
        @param event: Matplotlib mouse-press event.
        @return None
        @throws None
        """
        self.dragging = boundary
        if event.button == 3:
            self.translation_anchor = nearest_stft_index(self.region.stft_times, event.xdata)
            self.translation_start = self.region.indices
        self.set_cursor(event.canvas, cursors.MOVE)

    def on_mouse_release(self, event) -> None:
        """Clear drag state and restore the appropriate cursor.
        @param event: Matplotlib mouse-release event.
        @return None
        @throws None
        """
        if self.dragging is None:
            return
        self.dragging = self.translation_anchor = self.translation_start = None
        self._reset_canvas_cursors(event)

    def _reset_canvas_cursors(self, event) -> None:
        """Update cursor state after a drag ends.
        @param event: Matplotlib mouse-release event.
        @return None
        @throws tk.TclError If Tk cannot update a canvas cursor.
        """
        boundary = self.boundary_near_mouse(event)
        for canvas in self.canvases.values():
            cursor = cursors.MOVE if canvas is event.canvas and boundary else cursors.SELECT_REGION
            self.set_cursor(canvas, cursor)

    def on_figure_leave(self, event) -> None:
        """Restore the selection cursor when the pointer leaves a figure.
        @param event: Matplotlib figure-leave event.
        @return None
        @throws tk.TclError If Tk cannot update the canvas cursor.
        """
        if self.dragging is None:
            self.set_cursor(event.canvas, cursors.SELECT_REGION)

    def on_mouse_move(self, event) -> None:
        """Update dragging, crosshairs, hover text, and redraws.
        @param event: Matplotlib mouse-motion event.
        @return None
        @throws tk.TclError If Tk status or canvas updates fail.
        """
        axis = self._valid_axis(event)
        changed = self._move_drag(event)
        self._update_cursor(event)
        self._update_crosshairs(axis, event)
        self._update_hover_text(axis, event)
        self._redraw_motion(axis, changed)

    def _valid_axis(self, event):
        """Accept only axes with valid hover coordinates.
        @param event: Matplotlib mouse-motion event.
        @return Hovered axis when data coordinates are valid, else None.
        @throws None
        """
        axis = event.inaxes
        if axis not in self.crosshairs or event.xdata is None or event.ydata is None:
            return None
        return axis

    def _move_drag(self, event) -> bool:
        """Apply the current pointer position to a region drag.
        @param event: Matplotlib mouse-motion event.
        @return True when a drag changed the region.
        @throws None
        """
        if self.dragging is None or event.inaxes not in self.region_lines or event.xdata is None:
            return False
        if self.translation_start is not None:
            return self._translate_drag(event.xdata)
        return self.move_region(self.dragging, event.xdata)

    def _translate_drag(self, time_value: float) -> bool:
        """Translate the original interval by the pointer frame offset.
        @param time_value: Current pointer time.
        @return True when translated interval changed.
        @throws None
        """
        target = nearest_stft_index(self.region.stft_times, time_value)
        offset = target - self.translation_anchor
        changed = self.region.translate(offset, self.translation_start)
        if changed:
            self.update_region_lines()
            self.schedule_update()
        return changed

    def _update_cursor(self, event) -> None:
        """Choose move or selection cursor from boundary proximity.
        @param event: Matplotlib mouse-motion event.
        @return None
        @throws tk.TclError If Tk cannot update the canvas cursor.
        """
        boundary = self.dragging or self.boundary_near_mouse(event)
        cursor = cursors.MOVE if boundary else cursors.SELECT_REGION
        self.set_cursor(event.canvas, cursor)

    def _update_crosshairs(self, axis, event) -> None:
        """Show crosshairs on the active axis only.
        @param axis: Valid hovered axis or None.
        @param event: Matplotlib mouse-motion event.
        @return None
        @throws None
        """
        for current, artists in self.crosshairs.items():
            self._set_crosshair(artists, current is axis, event)

    def _set_crosshair(self, artists, visible: bool, event) -> None:
        """Set crosshair visibility and data coordinates.
        @param artists: Vertical and horizontal crosshair artists.
        @param visible: Whether this axis is active.
        @param event: Matplotlib mouse-motion event.
        @return None
        @throws None
        """
        vertical, horizontal = artists
        vertical.set_visible(visible)
        horizontal.set_visible(visible)
        if visible:
            vertical.set_xdata([event.xdata, event.xdata])
            horizontal.set_ydata([event.ydata, event.ydata])

    def _update_hover_text(self, axis, event) -> None:
        """Update the coordinate label only when its text changes.
        @param axis: Valid hovered axis or None.
        @param event: Matplotlib mouse-motion event.
        @return None
        @throws tk.TclError If the Tk string variable cannot be updated.
        """
        text = self._hover_text(axis, event)
        if self.cursor_var.get() != text:
            self.cursor_var.set(text)

    def _hover_text(self, axis, event) -> str:
        """Format coordinates for the active graph.
        @param axis: Valid hovered axis or None.
        @param event: Matplotlib mouse-motion event.
        @return Existing coordinate label text.
        @throws None
        """
        if axis is None:
            return "Hover over a graph for coordinates."
        if axis is self.plots.spectrum.axis:
            return f"Spectrum: {event.xdata:.2f} Hz, {event.ydata:.2f} dB/Hz"
        name = "CWT" if axis is self.plots.cwt.axis else "Spectrogram"
        return f"{name}: {event.xdata:.3f} s, {event.ydata:.2f} Hz"

    def _redraw_motion(self, axis, changed: bool) -> None:
        """Redraw axes affected by pointer or region movement.
        @param axis: Current hovered axis.
        @param changed: Whether the averaging region moved.
        @return None
        @throws tk.TclError If a canvas redraw fails.
        """
        redraw = {value for value in (self.active_axis, axis) if value is not None}
        if changed:
            redraw.update(self.region_lines)
        self.active_axis = axis
        self.redraw_axes(redraw)

    def redraw_axes(self, axes) -> None:
        """Redraw animated artists, using blitting when supported.
        @param axes: Axes whose animated artists need redrawing.
        @return None
        @throws tk.TclError If a canvas redraw fails.
        """
        for axis in axes:
            canvas = self.canvases[axis]
            self._redraw_one(axis, canvas)

    def _redraw_one(self, axis, canvas) -> None:
        """Restore an axis background and redraw its animated artists.
        @param axis: Axis to redraw.
        @param canvas: Canvas owning the axis.
        @return None
        @throws tk.TclError If a canvas redraw fails.
        """
        background = self.backgrounds.get(axis)
        if not canvas.supports_blit or background is None:
            canvas.draw_idle()
            return
        canvas.restore_region(background)
        self._draw_animated_artists(axis)
        canvas.blit(axis.bbox)

    def _draw_animated_artists(self, axis) -> None:
        """Draw region lines and active-axis crosshairs.
        @param axis: Axis whose animated artists are drawn.
        @return None
        @throws None
        """
        for artist in self.region_lines.get(axis, ()):
            axis.draw_artist(artist)
        if axis is self.active_axis:
            for artist in self.crosshairs.get(axis, ()):
                axis.draw_artist(artist)

    def cache_backgrounds(self, event) -> None:
        """Cache blit backgrounds after a Matplotlib draw event.
        @param event: Matplotlib draw event.
        @return None
        @throws None
        """
        canvas = event.canvas
        if not canvas.supports_blit:
            return
        if any(axis in self.crosshairs for axis in canvas.figure.axes):
            self._disable_layout_engine(canvas)
        for axis in canvas.figure.axes:
            if axis in self.crosshairs:
                self.backgrounds[axis] = canvas.copy_from_bbox(axis.bbox)
                self.redraw_axes((axis,))

    def _disable_layout_engine(self, canvas) -> None:
        """Disable constrained layout after backgrounds are cached.
        @param canvas: Drawn Matplotlib canvas.
        @return None
        @throws None
        """
        figure = canvas.figure
        if figure.get_layout_engine() is not None:
            figure.set_layout_engine(None)
