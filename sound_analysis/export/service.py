"""Export folder selection and write orchestration."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .csv_export import write_parameters_csv, write_result_csvs
from .image_export import write_results_image
from ..models import AnalysisResult


@dataclass(frozen=True)
class ExportOutcome:
    """Report export success or the first error."""

    success: bool
    folder: Path
    message: str
    error: Exception | None = None


def choose_export_folder(source: Path, now: datetime) -> Path:
    """Choose a timestamped export folder with a collision suffix.
    @param source: Source WAV path.
    @param now: Timestamp used in the folder name.
    @return Existing or collision-free export folder path.
    @throws None
    """
    base = f"{source.stem}_{now.strftime('%Y_%m_%d_%H_%M')}"
    folder = source.parent / base
    suffix = 2
    while folder.exists():
        folder = source.parent / f"{base}_{suffix:02d}"
        suffix += 1
    return folder


def export_results(source: Path, results: AnalysisResult, parameters: tuple,
                   figures: tuple, title: str, details: tuple,
                   now: datetime | None = None) -> ExportOutcome:
    """Write all export files and report explicit success or failure.
    @param source: Source WAV path.
    @param results: Complete result dictionary.
    @param parameters: Complete parameter table.
    @param figures: Three rendered graph figures.
    @param title: PNG title.
    @param details: PNG settings text.
    @param now: Optional timestamp for deterministic tests.
    @return Clear success/failure outcome.
    @throws None
    """
    timestamp = now or datetime.now()
    folder = choose_export_folder(source, timestamp)
    try:
        folder.mkdir()
        write_result_csvs(folder, results)
        write_parameters_csv(folder / "parameters.csv", parameters)
        write_results_image(folder / "results.png", figures, title, details)
    except (OSError, ValueError, RuntimeError) as error:
        return ExportOutcome(False, folder,
                             f"Could not complete the export in:\n{folder}\n"
                             "Partial files may remain there.\n\n"
                             f"{error}",
                             error)
    return ExportOutcome(True, folder,
                         f"Exported results to {folder} "
                         "(results.png contains rendered graphs and settings)")
