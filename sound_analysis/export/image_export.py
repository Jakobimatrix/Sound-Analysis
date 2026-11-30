"""Compose rendered Matplotlib graphs and settings into results.png."""

from io import BytesIO
from pathlib import Path
from typing import Iterable

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont


def render_figures(figures: Iterable[object]) -> list[Image.Image]:
    """Render Matplotlib figures as RGB images.
    @param figures: Matplotlib figures.
    @return RGB graph images.
    @throws OSError If an image cannot be encoded.
    """
    images = []
    for figure in figures:
        buffer = BytesIO()
        figure.savefig(buffer, format="png", dpi=figure.dpi)
        buffer.seek(0)
        with Image.open(buffer) as image:
            images.append(image.convert("RGB"))
    return images


def wrap_details(draw: ImageDraw.ImageDraw, width: int, details: Iterable[str],
                 font: ImageFont.FreeTypeFont) -> list[str]:
    """Wrap settings text to the available panel width.
    @param draw: PIL drawing context.
    @param width: Maximum text width.
    @param details: Settings detail strings.
    @param font: Detail font.
    @return Wrapped detail lines.
    @throws None
    """
    wrapped = []
    for detail in details:
        words = detail.split()
        line = ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if line and draw.textlength(candidate, font=font) > width:
                wrapped.append(line)
                line = word
            else:
                line = candidate
        if line:
            wrapped.append(line)
    return wrapped


def write_results_image(path: Path, figures: Iterable[object],
                        title: str, details: Iterable[str]) -> None:
    """Compose rendered graphs and settings into results.png.
    @param path: Output PNG path.
    @param figures: Graph figures in display order.
    @param title: Image title.
    @param details: Settings text lines.
    @return None
    @throws OSError If rendering or saving fails.
    """
    graph_images = render_figures(figures)
    panel = render_text_panel(max(image.width for image in graph_images),
                              title, details)
    compose_export_image(path, panel, graph_images)


def render_text_panel(width: int, title: str,
                      details: Iterable[str]) -> Image.Image:
    """Render the title and wrapped settings into a white panel.
    @param width: Width shared with the rendered graphs.
    @param title: Image title.
    @param details: Settings text lines.
    @return White title and settings panel.
    @throws OSError If the configured font cannot be loaded.
    """
    padding = 16
    title_font, detail_font = load_export_fonts()
    measuring = ImageDraw.Draw(Image.new("RGB", (width, 1), "white"))
    wrapped = wrap_details(measuring, width - 2 * padding, details, detail_font)
    height = 2 * padding + 30 + 22 * len(wrapped)
    panel = Image.new("RGB", (width, height), "white")
    draw_text_panel(panel, title, wrapped, title_font, detail_font, padding)
    return panel


def load_export_fonts() -> tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    """Load the title and settings fonts for export images.
    @return Title and details fonts used in results.png.
    @throws OSError If DejaVu Sans cannot be loaded.
    """
    font_path = font_manager.findfont("DejaVu Sans")
    return ImageFont.truetype(font_path, 20), ImageFont.truetype(font_path, 15)


def draw_text_panel(panel: Image.Image, title: str, details: list[str],
                    title_font: ImageFont.FreeTypeFont,
                    detail_font: ImageFont.FreeTypeFont,
                    padding: int) -> None:
    """Draw title and settings text on the image panel.
    @param panel: Blank white settings panel.
    @param title: Image title.
    @param details: Wrapped detail lines.
    @param title_font: Title font.
    @param detail_font: Details font.
    @param padding: Left and top panel padding.
    @return None
    @throws None
    """
    draw = ImageDraw.Draw(panel)
    draw.text((padding, padding), title, fill="#202020", font=title_font)
    for row, detail in enumerate(details):
        draw.text((padding, padding + 30 + 22 * row),
                  detail, fill="#404040", font=detail_font)


def compose_export_image(path: Path, panel: Image.Image,
                         graph_images: list[Image.Image]) -> None:
    """Stack the settings panel and graph images and save the PNG.
    @param path: Output PNG path.
    @param panel: Rendered title and settings panel.
    @param graph_images: Graph images in display order.
    @return None
    @throws OSError If the output image cannot be saved.
    """
    height = panel.height + sum(image.height for image in graph_images)
    output = Image.new("RGB", (panel.width, height), "white")
    output.paste(panel, (0, 0))
    y = panel.height
    for image in graph_images:
        output.paste(image, (0, y))
        y += image.height
    output.save(path)
