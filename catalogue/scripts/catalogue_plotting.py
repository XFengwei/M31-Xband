"""F2 inputs and paper colours used by the v3 catalogue figures."""
from pathlib import Path
import matplotlib as mpl
from m31_pipeline.config import load_pipeline_config

root = Path(__file__).resolve().parents[1]
config = load_pipeline_config(root/'config/stage_01_detection.json', project_root=root)
if config.image_version != 'v3':
    raise ValueError('The published catalogue requires the v3 delivery')
F2 = config.data_dir / config.full_measurement_filename
PB = config.data_dir / config.full_primary_beam_filename

NAVY, BLUE, ACCENT = "#08264d", "#1c5cab", "#c0571d"
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
    "image.origin": "lower",
})

def image_cmap(name="image"):
    cm = mpl.colors.LinearSegmentedColormap.from_list(name, ["white", "0.82", "0.55", BLUE, NAVY])
    cm.set_bad("white")
    return cm
