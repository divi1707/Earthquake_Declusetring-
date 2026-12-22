"""Run the project from a menu, or all steps with ``python main.py --all``."""

from __future__ import annotations

import importlib
import sys
import time
import traceback

from src import config
from src.utils import MissingPrerequisite, format_seconds

# (number, title, module, function)
STAGES = [
    (1, "Load and preprocess earthquake data", "src.data_preprocessing", "run_preprocessing"),
    (2, "Exploratory data analysis", "src.exploratory_analysis", "run_eda"),
    (3, "Magnitude completeness and b-value", "src.magnitude_analysis", "run_magnitude_analysis"),
    (4, "Fit ETAS model", "src.etas_model", "run_etas_fit"),
    (5, "Generate synthetic earthquake catalogues", "src.synthetic_catalogue", "run_synthetic_generation"),
    (6, "Extract NND features", "src.nnd_features", "run_feature_extraction"),
    (7, "Train Random Forest classifier", "src.random_forest_model", "run_training"),
    (8, "Classify real earthquake catalogue", "src.declustering", "run_classification"),
    (9, "Compare declustering methods", "src.comparison", "run_comparison"),
    (10, "Validate model", "src.validation", "run_validation"),
    (11, "Generate final results and graphs", "src.visualization", "run_final_visualisation_and_report"),
]

LINE = "=" * 40


def print_banner() -> None:
    region = config.STUDY_REGION
    print(LINE)
    print("EARTHQUAKE DECLUSTERING SYSTEM")
    print(LINE)
    print(f"Region : {region['name']}")
    print(
        f"Window : {region['year_start']}-{region['year_end']}, "
        f"M >= {region['min_magnitude']}, "
        f"{region['lat_min']}-{region['lat_max']}N {region['lon_min']}-{region['lon_max']}E"
    )
    print(f"Project: {config.PROJECT_ROOT}")
    print(LINE)


def print_menu() -> None:
    print()
    for number, title, _, _ in STAGES:
        print(f"{number}. {title}")
    print("12. Run complete project")
    print("13. Report figures")
    print("0. Exit")


def run_final_visualisation_and_report() -> dict:
    """Menu option 11 - figures plus the final text/CSV report."""
    from src.report import generate_final_report
    from src.visualization import run_final_visualization

    figures = run_final_visualization()
    report = generate_final_report()
    return {"figures": figures, "report": report}


def execute_stage(number: int) -> None:
    """Run one menu option."""
    if number == 11:
        run_final_visualisation_and_report()
        return
    if number == 13:
        from src.Himalayan_seismicity_and_declustring_analysis_figures.run_all import run_paper_figures

        run_paper_figures()
        return

    for stage_number, title, module_name, function_name in STAGES:
        if stage_number != number:
            continue
        module = importlib.import_module(module_name)
        function = getattr(module, function_name)
        function()
        return

    raise ValueError(f"Unknown menu option: {number}")


def run_all() -> bool:
    """Run stages 1 to 11 in the correct order (menu option 12)."""
    started = time.time()
    print()
    print("#" * 62)
    print("# COMPLETE WORKFLOW")
    print("#" * 62)

    for number, title, _, _ in STAGES:
        print()
        print("#" * 62)
        print(f"# STAGE {number}/{len(STAGES)}: {title}")
        print("#" * 62)
        try:
            execute_stage(number)
        except MissingPrerequisite as exc:
            print("\nThe workflow was stopped because a prerequisite is missing:")
            print(f"  {exc}")
            return False
        except KeyboardInterrupt:
            print("\nInterrupted by the user.")
            return False
        except Exception:  # noqa: BLE001
            print("\nStopped by an error in this stage:")
            traceback.print_exc()
            return False

    execute_stage(13)  # report figures

    print()
    print("=" * 62)
    print(f"COMPLETE WORKFLOW FINISHED in {format_seconds(time.time() - started)}")
    print(f"Figures : {config.FIGURES_DIR}")
    print(f"Results : {config.RESULTS_DIR}")
    print(f"Models  : {config.MODELS_DIR}")
    print("=" * 62)
    return True


def interactive_menu() -> None:
    """Read a menu choice repeatedly until the user exits."""
    print_banner()

    if config.find_catalogue_file() is None:
        print()
        print(f"Catalogue not found: {config.DATA_DIR / config.CATALOGUE_FILENAME}")

    while True:
        print_menu()
        try:
            choice = input("\nEnter your choice: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return

        if choice in ("0", "q", "quit", "exit"):
            print("Goodbye.")
            return
        if choice == "12":
            run_all()
            continue
        if not choice.isdigit() or not (1 <= int(choice) <= len(STAGES) or int(choice) == 13):
            print("Invalid choice.  Please enter a number between 0 and 13.")
            continue

        try:
            execute_stage(int(choice))
            print("\nDone.  Choose another option or press 0 to exit.")
        except MissingPrerequisite as exc:
            print()
            print("This step cannot run yet:")
            print(f"  {exc}")
            print("Option 12 runs all steps in order.")
        except KeyboardInterrupt:
            print("\nInterrupted by the user.")
        except Exception:  # noqa: BLE001
            print()
            print("An unexpected error occurred in this step:")
            traceback.print_exc()


def main() -> int:
    config.ensure_directories()

    if "--all" in sys.argv[1:]:
        print_banner()
        return 0 if run_all() else 1

    interactive_menu()
    return 0


if __name__ == "__main__":
    sys.exit(main())
